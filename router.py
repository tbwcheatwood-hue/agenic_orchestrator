"""Compute Router with VRAM protection, prewarming, load balancing, and failover."""
from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import get_config, GPUConfig, NodeConfig
from telemetry import GPUMetrics, NodeMetrics, TelemetryAggregator, get_telemetry, close_telemetry

try:
    from command_deck import get_dashboard
except ImportError:
    get_dashboard = None

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global router
    router = Router()
    await router.start()
    yield
    await router.stop()


class ModelStatus(str, Enum):
    LOADED = "loaded"
    LOADING = "loading"
    UNLOADED = "unloaded"
    ERROR = "error"


@dataclass
class ModelInstance:
    model: str
    node: NodeConfig
    gpu: GPUConfig
    gpu_metrics: GPUMetrics
    status: ModelStatus = ModelStatus.LOADED
    last_used: float = field(default_factory=time.time)
    request_count: int = 0
    total_tokens: int = 0
    mutex: asyncio.Lock = field(default_factory=asyncio.Lock)
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)


@dataclass
class RoutingDecision:
    model: str
    node_id: str
    gpu_id: str
    reason: str
    fallback: bool = False
    prewarmed: bool = False


class Router:
    def __init__(self):
        self.config = get_config()
        self._model_instances: dict[str, list[ModelInstance]] = defaultdict(list)
        self._node_clients: dict[str, httpx.AsyncClient] = {}
        self._telemetry: TelemetryAggregator | None = None
        self._running = False
        self._health_task: asyncio.Task | None = None
        self._prewarm_task: asyncio.Task | None = None
        self._dashboard = get_dashboard() if get_dashboard else None
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "fallbacks": 0,
            "prewarms": 0,
            "by_model": defaultdict(lambda: {"requests": 0, "tokens": 0, "latency_ms": 0}),
            "by_node": defaultdict(lambda: {"requests": 0, "tokens": 0, "errors": 0}),
        }
        self._lock = asyncio.Lock()

    async def start(self):
        self._telemetry = await get_telemetry()
        # Wait for first telemetry collection
        await asyncio.sleep(2)
        await self._discover_models()
        self._running = True
        self._health_task = asyncio.create_task(self._health_check_loop())
        self._prewarm_task = asyncio.create_task(self._prewarm_loop())
        logger.info("Router started")

    async def stop(self):
        self._running = False
        for task in [self._health_task, self._prewarm_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        for client in self._node_clients.values():
            await client.aclose()
        self._node_clients.clear()
        await close_telemetry()
        logger.info("Router stopped")

    def _get_client(self, node: NodeConfig) -> httpx.AsyncClient:
        if node.id not in self._node_clients:
            self._node_clients[node.id] = httpx.AsyncClient(
                base_url=node.base_url,
                timeout=self.config.router.request_timeout_sec,
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            )
        return self._node_clients[node.id]

    async def _discover_models(self):
        """Query all nodes for loaded models and create ModelInstance entries."""
        async with self._lock:
            self._model_instances.clear()
            for node in self.config.nodes:
                try:
                    client = self._get_client(node)
                    resp = await client.get("/models")
                    if resp.status_code != 200:
                        continue
                    models_data = resp.json()
                    loaded_models = {m["id"] for m in models_data.get("data", [])}

                    for gpu in node.gpus:
                        gpu_metrics = None
                        if self._telemetry:
                            node_metrics = self._telemetry.get_metrics(node.id)
                            if node_metrics:
                                gpu_metrics = node_metrics.gpus.get(gpu.id)
                        if not gpu_metrics:
                            from telemetry import GPUMetrics
                            gpu_metrics = GPUMetrics(gpu_id=gpu.id, node_id=node.id)

                        for model in node.models:
                            if model in loaded_models:
                                inst = ModelInstance(
                                    model=model,
                                    node=node,
                                    gpu=gpu,
                                    gpu_metrics=gpu_metrics,
                                    status=ModelStatus.LOADED,
                                )
                                self._model_instances[model].append(inst)
                                logger.info(f"Discovered {model} on {node.id}:{gpu.id}")

                except Exception as e:
                    logger.warning(f"Model discovery failed for {node.id}: {e}")

    async def _health_check_loop(self):
        while self._running:
            try:
                await self._discover_models()
                await self._update_gpu_metrics()
            except Exception as e:
                logger.error(f"Health check error: {e}")
            await asyncio.sleep(self.config.router.health_check_interval_sec)

    async def _update_gpu_metrics(self):
        if not self._telemetry:
            return
        for instances in self._model_instances.values():
            for inst in instances:
                metrics = self._telemetry.get_metrics(inst.node.id)
                if metrics:
                    inst.gpu_metrics = metrics.gpus.get(inst.gpu.id, inst.gpu_metrics)

    async def _prewarm_loop(self):
        if not self.config.router.prewarm_enabled:
            return
        while self._running:
            try:
                await self._prewarm_next_in_dag()
            except Exception as e:
                logger.debug(f"Prewarm error: {e}")
            await asyncio.sleep(30)  # Check every 30s

    async def _prewarm_next_in_dag(self):
        """Prewarm models that are likely next in active DAGs.
        This is a simplified version - in production, integrate with swarm engine's DAG state.
        """
        # For now, prewarm all loaded models lightly
        for model, instances in self._model_instances.items():
            for inst in instances:
                if inst.status == ModelStatus.LOADED and inst.request_count == 0:
                    await self._prewarm_model(inst)

    async def _prewarm_model(self, inst: ModelInstance):
        """Fire a minimal 1-token request to keep model warm."""
        try:
            client = self._get_client(inst.node)
            await client.post(
                "/chat/completions",
                json={
                    "model": inst.model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": self.config.router.prewarm_tokens,
                    "temperature": 0,
                },
            )
            inst.status = ModelStatus.LOADED
            self._stats["prewarms"] += 1
            logger.debug(f"Prewarmed {inst.model} on {inst.node.id}:{inst.gpu.id}")
        except Exception as e:
            logger.warning(f"Prewarm failed for {inst.model}: {e}")
            inst.status = ModelStatus.ERROR

    async def route_request(
        self,
        model: str,
        prefer_node: str | None = None,
        exclude_nodes: set[str] | None = None,
    ) -> RoutingDecision:
        """Select the best GPU for a request, with serialization per physical GPU."""
        exclude = exclude_nodes or set()
        await self._update_gpu_metrics()

        instances = self._model_instances.get(model, [])
        if not instances:
            # Try failover
            if self.config.failover.enabled:
                return await self._failover_route(model, exclude, _failover_depth=1)
            raise HTTPException(404, f"Model {model} not available on any node")

        # Filter by preferences
        candidates = [
            inst for inst in instances
            if inst.node.id not in exclude
            and (prefer_node is None or inst.node.id == prefer_node)
            and inst.status == ModelStatus.LOADED
            and inst.gpu_metrics.is_healthy
        ]

        if not candidates:
            # All preferred nodes busy/unhealthy - try failover
            if self.config.failover.enabled:
                return await self._failover_route(model, exclude, _failover_depth=1)
            raise HTTPException(503, f"No healthy instances for {model}")

        # Sort by: free VRAM (desc), temperature (asc), queue depth (asc)
        candidates.sort(
            key=lambda i: (
                -i.gpu_metrics.memory_free_gb,
                i.gpu_metrics.temperature_c,
                i.queue.qsize(),
            )
        )

        selected = candidates[0]
        return RoutingDecision(
            model=model,
            node_id=selected.node.id,
            gpu_id=selected.gpu.id,
            reason=f"Best fit: {selected.gpu_metrics.memory_free_gb:.1f}GB free, {selected.gpu_metrics.temperature_c:.0f}°C",
        )

    async def _failover_route(
        self,
        model: str,
        exclude_nodes: set[str],
        _failover_depth: int = 0,
    ) -> RoutingDecision:
        """Attempt to route to fallback model or smaller quant."""
        if _failover_depth > 2:
            raise HTTPException(503, f"Max failover depth exceeded for {model}")

        logger.warning(f"Primary model {model} unavailable, attempting failover (depth={_failover_depth})")

        # Try fallback models
        for fallback in self.config.failover.fallback_models:
            decision = await self.route_request(fallback, exclude_nodes=exclude_nodes)
            if decision:
                decision.fallback = True
                decision.reason = f"Failover from {model}: {decision.reason}"
                self._stats["fallbacks"] += 1
                # Record failover event
                if self._dashboard:
                    self._dashboard.add_raw_log("warn", f"Failover: {model} -> {fallback} on {decision.node_id}:{decision.gpu_id}")
                return decision

        # Try smaller quant of same model family
        if self.config.failover.oom_retry_smaller_quant:
            smaller = self._find_smaller_quant(model)
            if smaller:
                decision = await self.route_request(smaller, exclude_nodes=exclude_nodes)
                if decision:
                    decision.fallback = True
                    decision.reason = f"Smaller quant fallback from {model}"
                    self._stats["fallbacks"] += 1
                    return decision

        raise HTTPException(503, f"No fallback available for {model}")

    def _find_smaller_quant(self, model: str) -> str | None:
        """Heuristic to find smaller quantization of same model."""
        model_lower = model.lower()
        # q8 -> q6 -> q5 -> q4 -> q3 -> q2
        quant_order = ["q8", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
        for i, q in enumerate(quant_order):
            if q in model_lower and i + 1 < len(quant_order):
                smaller = model_lower.replace(q, quant_order[i + 1])
                # Check if this model exists in our config
                for node in self.config.nodes:
                    if smaller in node.models:
                        return smaller
        return None

    @asynccontextmanager
    async def acquire_gpu(self, decision: RoutingDecision):
        """Acquire GPU mutex for serialized access."""
        instances = self._model_instances.get(decision.model, [])
        inst = next(
            (i for i in instances if i.node.id == decision.node_id and i.gpu.id == decision.gpu_id),
            None,
        )
        if not inst:
            raise HTTPException(500, "Model instance not found after routing")

        # Update metrics before acquire
        await self._update_gpu_metrics()

        async with inst.mutex:
            inst.last_used = time.time()
            inst.request_count += 1
            self._stats["total_requests"] += 1
            self._stats["by_model"][decision.model]["requests"] += 1
            self._stats["by_node"][decision.node_id]["requests"] += 1
            yield inst

    async def execute_chat_completion(
        self,
        model: str,
        messages: list[dict],
        **kwargs,
    ) -> dict:
        """Execute chat completion with routing, retry, and failover."""
        exclude_nodes: set[str] = set()
        last_error = None

        for attempt in range(self.config.router.max_retries + 1):
            try:
                decision = await self.route_request(model, exclude_nodes=exclude_nodes)
                async with self.acquire_gpu(decision) as inst:
                    client = self._get_client(inst.node)
                    start = time.time()

                    payload = {
                        "model": inst.model,
                        "messages": messages,
                        **kwargs,
                    }

                    resp = await client.post("/chat/completions", json=payload)
                    latency_ms = (time.time() - start) * 1000

                    if resp.status_code == 200:
                        data = resp.json()
                        tokens = data.get("usage", {}).get("total_tokens", 0)
                        inst.total_tokens += tokens
                        self._stats["successful_requests"] += 1
                        self._stats["by_model"][model]["tokens"] += tokens
                        self._stats["by_model"][model]["latency_ms"] = (
                            self._stats["by_model"][model]["latency_ms"] * 0.9 + latency_ms * 0.1
                        )
                        self._stats["by_node"][inst.node.id]["tokens"] += tokens
                        # Record event for dashboard
                        if self._dashboard:
                            self._dashboard.record_routing_event(decision, latency_ms, tokens)
                        return data

                    # Handle specific error codes
                    if resp.status_code == 429:  # Rate limited / busy
                        exclude_nodes.add(inst.node.id)
                        last_error = f"Node {inst.node.id} busy (429)"
                        continue
                    elif resp.status_code == 500:
                        error_text = resp.text.lower()
                        if "out of memory" in error_text or "oom" in error_text:
                            exclude_nodes.add(inst.node.id)
                            last_error = f"OOM on {inst.node.id}"
                            continue
                    raise HTTPException(resp.status_code, f"Upstream error: {resp.text}")

            except httpx.TimeoutException:
                last_error = f"Timeout on attempt {attempt + 1}"
                logger.warning(last_error)
            except HTTPException:
                raise
            except Exception as e:
                last_error = f"Attempt {attempt + 1} failed: {e}"
                logger.warning(last_error)

            if attempt < self.config.router.max_retries:
                backoff = self.config.router.retry_backoff_base ** attempt
                await asyncio.sleep(backoff + random.uniform(0, 0.5))

        self._stats["failed_requests"] += 1
        raise HTTPException(503, f"All retries exhausted: {last_error}")

    async def execute_streaming_chat(
        self,
        model: str,
        messages: list[dict],
        **kwargs,
    ):
        """Execute streaming chat completion."""
        exclude_nodes: set[str] = set()
        last_error = None

        for attempt in range(self.config.router.max_retries + 1):
            try:
                decision = await self.route_request(model, exclude_nodes=exclude_nodes)
                async with self.acquire_gpu(decision) as inst:
                    client = self._get_client(inst.node)

                    payload = {
                        "model": inst.model,
                        "messages": messages,
                        "stream": True,
                        **kwargs,
                    }

                    async with client.stream("POST", "/chat/completions", json=payload) as resp:
                        if resp.status_code != 200:
                            raise HTTPException(resp.status_code, await resp.aread())

                        start = time.time()
                        # Record streaming start event
                        if self._dashboard:
                            self._dashboard.record_routing_event(decision, 0, 0)
                        
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                        return

            except httpx.TimeoutException:
                last_error = f"Timeout on attempt {attempt + 1}"
            except HTTPException:
                raise
            except Exception as e:
                last_error = f"Attempt {attempt + 1} failed: {e}"

            if attempt < self.config.router.max_retries:
                backoff = self.config.router.retry_backoff_base ** attempt
                await asyncio.sleep(backoff + random.uniform(0, 0.5))

        self._stats["failed_requests"] += 1
        raise HTTPException(503, f"All retries exhausted: {last_error}")

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "by_model": dict(self._stats["by_model"]),
            "by_node": dict(self._stats["by_node"]),
            "loaded_models": {
                model: [
                    {
                        "node": inst.node.id,
                        "gpu": inst.gpu.id,
                        "status": inst.status.value,
                        "requests": inst.request_count,
                        "tokens": inst.total_tokens,
                        "free_vram_gb": inst.gpu_metrics.memory_free_gb,
                        "temp_c": inst.gpu_metrics.temperature_c,
                    }
                    for inst in instances
                ]
                for model, instances in self._model_instances.items()
            },
        }


# FastAPI App
app = FastAPI(title="AI Swarm Router", version="1.0.0", lifespan=lifespan)
router: Router | None = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[dict[str, str]]
    temperature: float | None = 0.7
    max_tokens: int | None = None
    stream: bool | None = False
    top_p: float | None = 1.0
    frequency_penalty: float | None = 0.0
    presence_penalty: float | None = 0.0
    stop: list[str] | str | None = None


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now(UTC).isoformat()}


@app.get("/v1/models")
async def list_models():
    if not router:
        raise HTTPException(503, "Router not initialized")
    models = []
    for model, instances in router._model_instances.items():
        for inst in instances:
            if inst.status == ModelStatus.LOADED:
                models.append({
                    "id": model,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": f"{inst.node.id}:{inst.gpu.id}",
                })
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, raw_request: Request):
    if not router:
        raise HTTPException(503, "Router not initialized")

    if request.stream:
        return StreamingResponse(
            router.execute_streaming_chat(
                request.model,
                request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
            ),
            media_type="text/event-stream",
        )

    return await router.execute_chat_completion(
        request.model,
        request.messages,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        top_p=request.top_p,
        frequency_penalty=request.frequency_penalty,
        presence_penalty=request.presence_penalty,
        stop=request.stop,
    )


@app.get("/router/stats")
async def router_stats():
    if not router:
        raise HTTPException(503, "Router not initialized")
    return router.get_stats()


@app.post("/router/prewarm/{model}")
async def manual_prewarm(model: str, node_id: str | None = None):
    if not router:
        raise HTTPException(503, "Router not initialized")
    instances = router._model_instances.get(model, [])
    if node_id:
        instances = [i for i in instances if i.node.id == node_id]
    for inst in instances:
        await router._prewarm_model(inst)
    return {"prewarmed": len(instances)}


def create_app() -> FastAPI:
    return app


# CLI entry point
def main():
    import uvicorn
    config = get_config()
    uvicorn.run(
        app,
        host=config.controller.host,
        port=config.controller.port,
        log_level=config.controller.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()