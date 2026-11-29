"""Compute Router with VRAM protection, prewarming, load balancing, and failover."""
from __future__ import annotations

import asyncio
import logging
import os
import random
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response, Depends
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from config import get_config, GPUConfig, NodeConfig
from telemetry import GPUMetrics, NodeMetrics, TelemetryAggregator, get_telemetry, close_telemetry

# API Key header for LAN authentication
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

try:
    from command_deck import get_dashboard
except ImportError:
    get_dashboard = None

logger = logging.getLogger(__name__)


def is_loopback_request(request: Request) -> bool:
    """Check if request is from loopback address."""
    client_host = request.client.host if request.client else ""
    return client_host in ("127.0.0.1", "::1", "localhost")


async def verify_api_token(request: Request, api_key: str | None = Depends(api_key_header)):
    """Verify API token for non-loopback requests when LAN mode is enabled."""
    config = get_config()
    lan_config = config.lan
    
    # If LAN mode is disabled, allow all (router only binds to 127.0.0.1 anyway)
    if not lan_config.enabled:
        return True
    
    # Loopback requests don't need token
    if is_loopback_request(request):
        return True
    
    # Non-loopback requests require valid token
    if not lan_config.api_token:
        raise HTTPException(
            status_code=401,
            detail={"error": "API token required", "message": "LAN mode enabled but no API token configured"}
        )
    
    if not api_key or api_key != lan_config.api_token:
        raise HTTPException(
            status_code=401,
            detail={"error": "Invalid API token", "message": "Valid X-API-Key header required for non-loopback access"}
        )
    
    return True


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
async def health(verified: bool = Depends(verify_api_token)):
    return {"status": "healthy", "timestamp": datetime.now(UTC).isoformat()}


@app.get("/v1/models")
async def list_models(verified: bool = Depends(verify_api_token)):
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
async def chat_completions(request: ChatCompletionRequest, raw_request: Request, verified: bool = Depends(verify_api_token)):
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
async def router_stats(verified: bool = Depends(verify_api_token)):
    if not router:
        raise HTTPException(503, "Router not initialized")
    return router.get_stats()


@app.post("/router/prewarm/{model}")
async def manual_prewarm(model: str, node_id: str | None = None, verified: bool = Depends(verify_api_token)):
    if not router:
        raise HTTPException(503, "Router not initialized")
    instances = router._model_instances.get(model, [])
    if node_id:
        instances = [i for i in instances if i.node.id == node_id]
    for inst in instances:
        await router._prewarm_model(inst)
    return {"prewarmed": len(instances)}


@app.post("/router/prewarm/{model}")
async def manual_prewarm(model: str, node_id: str | None = None, verified: bool = Depends(verify_api_token)):
    if not router:
        raise HTTPException(503, "Router not initialized")
    instances = router._model_instances.get(model, [])
    if node_id:
        instances = [i for i in instances if i.node.id == node_id]
    for inst in instances:
        await router._prewarm_model(inst)
    return {"prewarmed": len(instances)}


# ===== LAN Networking Endpoints =====

class LANConfigRequest(BaseModel):
    enabled: bool
    port: int | None = None
    bind_address: str | None = None
    mdns_enabled: bool | None = None


class APITokenRequest(BaseModel):
    name: str
    expires_days: int | None = None


class APITokenResponse(BaseModel):
    id: str
    token: str
    name: str
    created_at: str
    last_used: str | None = None
    expires_at: str | None = None
    active: bool


class RemoteNodeRequest(BaseModel):
    name: str
    url: str
    node_type: str = "custom"  # "ollama", "lmstudio", "llamacpp", "aibench", "custom"
    auth_token: str | None = None
    hardware_profile: dict | None = None


class RemoteNodeResponse(BaseModel):
    id: str
    name: str
    url: str
    node_type: str
    auth_token: str | None = None
    hardware_profile: dict | None = None
    enabled: bool
    added_at: str
    last_seen: str | None = None
    status: str
    metadata: dict = {}


@app.get("/lan/status")
async def lan_status(verified: bool = Depends(verify_api_token)):
    """Get LAN networking status."""
    config = get_config()
    lan = config.lan
    
    # Get local IPs
    import socket
    import netifaces
    local_ips = []
    try:
        for iface in netifaces.interfaces():
            addrs = netifaces.ifaddresses(iface)
            if netifaces.AF_INET in addrs:
                for addr in addrs[netifaces.AF_INET]:
                    ip = addr['addr']
                    if not ip.startswith('127.'):
                        local_ips.append({"interface": iface, "ip": ip})
    except Exception:
        # Fallback: try socket
        try:
            hostname = socket.gethostname()
            local_ips.append({"interface": hostname, "ip": socket.gethostbyname(hostname)})
        except Exception:
            pass
    
    # Generate access URL
    access_url = None
    if lan.enabled and local_ips:
        access_url = f"http://{local_ips[0]['ip']}:{lan.port}"
    
    return {
        "lan_enabled": lan.enabled,
        "port": lan.port,
        "bind_address": lan.bind_address if lan.enabled else "127.0.0.1",
        "mdns_enabled": lan.mdns_enabled,
        "local_ips": local_ips,
        "access_url": access_url,
        "has_api_token": bool(lan.api_token),
        "mode": "LAN Enabled" if lan.enabled else "Local Only",
    }


@app.post("/lan/config")
async def update_lan_config(request: LANConfigRequest, verified: bool = Depends(verify_api_token)):
    """Update LAN configuration."""
    config = get_config()
    lan = config.lan
    
    lan.enabled = request.enabled
    if request.port is not None:
        lan.port = request.port
    if request.bind_address is not None:
        lan.bind_address = request.bind_address
    if request.mdns_enabled is not None:
        lan.mdns_enabled = request.mdns_enabled
    
    # Save config
    import yaml
    config_path = Path(os.environ.get("AI_SWARM_CONFIG", "config.yaml"))
    with config_path.open() as f:
        data = yaml.safe_load(f)
    data["lan"] = lan.model_dump()
    with config_path.open("w") as f:
        yaml.dump(data, f, default_flow_style=False)
    
    set_config(config)
    
    return {"ok": True, "config": lan.model_dump()}


@app.post("/lan/token", response_model=APITokenResponse)
async def create_api_token(request: APITokenRequest, verified: bool = Depends(verify_api_token)):
    """Create a new API access token."""
    from shared_state import get_shared_state
    shared_state = await get_shared_state()
    token = await shared_state.create_api_token(request.name, request.expires_days)
    
    # Update config with new token if none exists
    config = get_config()
    if not config.lan.api_token:
        config.lan.api_token = token.token
        # Save config
        import yaml
        config_path = Path(os.environ.get("AI_SWARM_CONFIG", "config.yaml"))
        with config_path.open() as f:
            data = yaml.safe_load(f)
        data["lan"]["api_token"] = token.token
        with config_path.open("w") as f:
            yaml.dump(data, f, default_flow_style=False)
        set_config(config)
    
    return APITokenResponse(
        id=token.id,
        token=token.token,
        name=token.name,
        created_at=token.created_at.isoformat(),
        last_used=token.last_used.isoformat() if token.last_used else None,
        expires_at=token.expires_at.isoformat() if token.expires_at else None,
        active=token.active,
    )


@app.get("/lan/tokens", response_model=list[APITokenResponse])
async def list_api_tokens(verified: bool = Depends(verify_api_token)):
    """List all API tokens."""
    from shared_state import get_shared_state
    shared_state = await get_shared_state()
    tokens = await shared_state.list_api_tokens()
    
    return [
        APITokenResponse(
            id=t.id,
            token=t.token,
            name=t.name,
            created_at=t.created_at.isoformat(),
            last_used=t.last_used.isoformat() if t.last_used else None,
            expires_at=t.expires_at.isoformat() if t.expires_at else None,
            active=t.active,
        )
        for t in tokens
    ]


@app.delete("/lan/tokens/{token_id}")
async def revoke_api_token(token_id: str, verified: bool = Depends(verify_api_token)):
    """Revoke an API token."""
    from shared_state import get_shared_state
    shared_state = await get_shared_state()
    success = await shared_state.revoke_api_token(token_id)
    
    if success:
        return {"ok": True, "message": "Token revoked"}
    else:
        raise HTTPException(404, "Token not found")


@app.post("/lan/remote-nodes", response_model=RemoteNodeResponse)
async def add_remote_node(request: RemoteNodeRequest, verified: bool = Depends(verify_api_token)):
    """Add a remote inference node."""
    from shared_state import get_shared_state, RemoteNode
    import uuid
    from datetime import datetime, UTC
    
    shared_state = await get_shared_state()
    
    node = RemoteNode(
        id=str(uuid.uuid4()),
        name=request.name,
        url=request.url,
        node_type=request.node_type,
        auth_token=request.auth_token,
        hardware_profile=request.hardware_profile,
        enabled=True,
        added_at=datetime.now(UTC),
        status="unknown",
        metadata={},
    )
    
    await shared_state.add_remote_node(node)
    
    # Update config
    config = get_config()
    config.remote_nodes.append(node)
    
    import yaml
    config_path = Path(os.environ.get("AI_SWARM_CONFIG", "config.yaml"))
    with config_path.open() as f:
        data = yaml.safe_load(f)
    data["remote_nodes"] = [n.model_dump() for n in config.remote_nodes]
    with config_path.open("w") as f:
        yaml.dump(data, f, default_flow_style=False)
    set_config(config)
    
    return RemoteNodeResponse(**node.__dict__)


@app.get("/lan/remote-nodes", response_model=list[RemoteNodeResponse])
async def list_remote_nodes(enabled_only: bool = False, verified: bool = Depends(verify_api_token)):
    """List remote inference nodes."""
    from shared_state import get_shared_state
    shared_state = await get_shared_state()
    nodes = await shared_state.list_remote_nodes(enabled_only=enabled_only)
    
    return [
        RemoteNodeResponse(**n.__dict__)
        for n in nodes
    ]


@app.get("/lan/remote-nodes/{node_id}", response_model=RemoteNodeResponse)
async def get_remote_node(node_id: str, verified: bool = Depends(verify_api_token)):
    """Get a specific remote node."""
    from shared_state import get_shared_state
    shared_state = await get_shared_state()
    node = await shared_state.get_remote_node(node_id)
    
    if not node:
        raise HTTPException(404, "Remote node not found")
    
    return RemoteNodeResponse(**node.__dict__)


@app.delete("/lan/remote-nodes/{node_id}")
async def delete_remote_node(node_id: str, verified: bool = Depends(verify_api_token)):
    """Delete a remote node."""
    from shared_state import get_shared_state
    shared_state = await get_shared_state()
    success = await shared_state.delete_remote_node(node_id)
    
    if success:
        # Update config
        config = get_config()
        config.remote_nodes = [n for n in config.remote_nodes if n.id != node_id]
        
        import yaml
        config_path = Path(os.environ.get("AI_SWARM_CONFIG", "config.yaml"))
        with config_path.open() as f:
            data = yaml.safe_load(f)
        data["remote_nodes"] = [n.model_dump() for n in config.remote_nodes]
        with config_path.open("w") as f:
            yaml.dump(data, f, default_flow_style=False)
        set_config(config)
        
        return {"ok": True, "message": "Remote node deleted"}
    else:
        raise HTTPException(404, "Remote node not found")


@app.post("/lan/remote-nodes/{node_id}/health-check")
async def health_check_remote_node(node_id: str, verified: bool = Depends(verify_api_token)):
    """Trigger health check for a remote node."""
    from shared_state import get_shared_state
    import httpx
    from datetime import datetime, UTC
    
    shared_state = await get_shared_state()
    node = await shared_state.get_remote_node(node_id)
    
    if not node:
        raise HTTPException(404, "Remote node not found")
    
    config = get_config()
    timeout = config.lan.remote_node_timeout_sec
    
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            headers = {}
            if node.auth_token:
                headers["Authorization"] = f"Bearer {node.auth_token}"
            
            # Try common health endpoints
            health_url = f"{node.url.rstrip('/')}/health"
            resp = await client.get(health_url, headers=headers)
            
            if resp.status_code == 200:
                data = resp.json()
                hardware_profile = data.get("hardware", data.get("gpus", None))
                await shared_state.update_remote_node_status(node_id, "online", hardware_profile)
                return {"ok": True, "status": "online", "data": data}
            else:
                await shared_state.update_remote_node_status(node_id, "offline")
                return {"ok": False, "status": "offline", "error": f"HTTP {resp.status_code}"}
                
    except Exception as e:
        await shared_state.update_remote_node_status(node_id, "offline")
        return {"ok": False, "status": "offline", "error": str(e)}


@app.get("/lan/discovered")
async def get_discovered_nodes(verified: bool = Depends(verify_api_token)):
    """Get discovered nodes from mDNS."""
    # This will be populated by the mDNS module
    from command_deck import get_dashboard
    dashboard = get_dashboard()
    
    if dashboard and hasattr(dashboard, 'discovered_nodes'):
        return {"discovered": dashboard.discovered_nodes}
    return {"discovered": []}


@app.get("/lan/firewall-command")
async def get_firewall_command(verified: bool = Depends(verify_api_token)):
    """Get firewall command for current LAN configuration."""
    config = get_config()
    lan = config.lan
    port = lan.port
    
    # Detect OS and suggest appropriate firewall command
    import platform
    import netifaces
    
    system = platform.system().lower()
    subnet = None
    
    try:
        for iface in netifaces.interfaces():
            addrs = netifaces.ifaddresses(iface)
            if netifaces.AF_INET in addrs:
                for addr in addrs[netifaces.AF_INET]:
                    ip = addr['addr']
                    netmask = addr.get('netmask', '255.255.255.0')
                    if not ip.startswith('127.'):
                        # Calculate CIDR
                        import ipaddress
                        network = ipaddress.IPv4Network(f"{ip}/{netmask}", strict=False)
                        subnet = str(network)
                        break
                if subnet:
                    break
    except Exception:
        pass
    
    commands = {
        "linux": f"sudo ufw allow from {subnet or '<your-subnet>'} to any port {port} proto tcp",
        "darwin": f"sudo pfctl -f /etc/pf.conf && echo 'pass in proto tcp from {subnet or '<your-subnet>'} to any port {port}' | sudo pfctl -a 'com.apple/ai-bench' -f -",
        "windows": f'netsh advfirewall firewall add rule name="AI Bench LAN" dir=in action=allow protocol=TCP localport={port} remoteip={subnet or "<your-subnet>"}',
    }
    
    return {
        "os": system,
        "port": port,
        "subnet": subnet,
        "command": commands.get(system, f"# Configure firewall to allow port {port} from {subnet or 'your subnet'}"),
        "note": "Replace <your-subnet> with your actual subnet (e.g., 192.168.1.0/24)"
    }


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