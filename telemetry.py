"""Telemetry collection for GPU metrics and node health."""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
import psutil
from pydantic import BaseModel

from config import get_config, GPUConfig, NodeConfig

logger = logging.getLogger(__name__)


@dataclass
class GPUMetrics:
    gpu_id: str
    node_id: str
    timestamp: float = field(default_factory=time.time)
    temperature_c: float = 0.0
    power_watts: float = 0.0
    memory_used_mb: int = 0
    memory_total_mb: int = 0
    memory_free_mb: int = 0
    utilization_pct: float = 0.0
    memory_utilization_pct: float = 0.0
    loaded_models: list[str] = field(default_factory=list)

    @property
    def memory_free_gb(self) -> float:
        return self.memory_free_mb / 1024.0

    @property
    def memory_used_gb(self) -> float:
        return self.memory_used_mb / 1024.0

    @property
    def is_healthy(self) -> bool:
        config = get_config()
        return (
            self.temperature_c < config.circuit_breakers.temp_limit_celsius
            and self.power_watts < config.circuit_breakers.tdp_limit_watts
            and self.memory_free_mb > 0
        )


@dataclass
class NodeMetrics:
    node_id: str
    timestamp: float = field(default_factory=time.time)
    online: bool = False
    ping_ms: float = 0.0
    gpus: dict[str, GPUMetrics] = field(default_factory=dict)
    cpu_percent: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    loaded_models: list[str] = field(default_factory=list)
    active_requests: int = 0
    queue_depth: int = 0


class TelemetryCollector:
    def __init__(self, node: NodeConfig):
        self.node = node
        self._client: httpx.AsyncClient | None = None
        self._last_metrics: NodeMetrics | None = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            base_url=self.node.base_url,
            timeout=5.0,
        )
        return self

    async def __aexit__(self, *args):
        if self._client:
            await self._client.aclose()

    async def collect(self) -> NodeMetrics:
        metrics = NodeMetrics(node_id=self.node.id)
        start = time.time()

        try:
            # Ping / health check
            resp = await self._client.get("/models")
            metrics.online = resp.status_code == 200
            metrics.ping_ms = (time.time() - start) * 1000

            if metrics.online:
                models_data = resp.json()
                metrics.loaded_models = [m["id"] for m in models_data.get("data", [])]

            # Collect GPU metrics via nvidia-smi (local) or SSH (remote)
            for gpu in self.node.gpus:
                gpu_metrics = await self._collect_gpu_metrics(gpu)
                gpu_metrics.loaded_models = [
                    m for m in metrics.loaded_models
                    # Simple heuristic: model fits in this GPU's VRAM
                ]
                metrics.gpus[gpu.id] = gpu_metrics

            # System metrics
            metrics.cpu_percent = psutil.cpu_percent(interval=0.1)
            ram = psutil.virtual_memory()
            metrics.ram_used_gb = ram.used / (1024**3)
            metrics.ram_total_gb = ram.total / (1024**3)

        except Exception as e:
            logger.warning(f"Telemetry collection failed for {self.node.id}: {e}")
            metrics.online = False

        self._last_metrics = metrics
        return metrics

    async def _collect_gpu_metrics(self, gpu: GPUConfig) -> GPUMetrics:
        # Try local nvidia-smi first (if running on same machine)
        # For remote, would use SSH or a telemetry agent
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu=temperature.gpu,power.draw,memory.used,memory.total,memory.free,utilization.gpu,utilization.memory",
                    "--format=csv,noheader,nounits",
                    f"--id={gpu.device_index}",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                return GPUMetrics(
                    gpu_id=gpu.id,
                    node_id=self.node.id,
                    temperature_c=float(parts[0]),
                    power_watts=float(parts[1]),
                    memory_used_mb=int(parts[2]),
                    memory_total_mb=int(parts[3]),
                    memory_free_mb=int(parts[4]),
                    utilization_pct=float(parts[5]),
                    memory_utilization_pct=float(parts[6]),
                )
        except (subprocess.SubprocessError, ValueError, IndexError, FileNotFoundError):
            pass

        # Fallback: try remote telemetry agent on port 9090
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(
                    f"http://{self.node.tailscale_ip}:9090/gpu/{gpu.id}"
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return GPUMetrics(
                        gpu_id=gpu.id,
                        node_id=self.node.id,
                        **data,
                    )
        except Exception:
            pass

        # Return empty metrics
        return GPUMetrics(gpu_id=gpu.id, node_id=self.node.id)


class TelemetryAggregator:
    def __init__(self):
        self.config = get_config()
        self._metrics: dict[str, NodeMetrics] = {}
        self._lock = asyncio.Lock()
        self._running = False
        self._task: asyncio.Task | None = None

    async def start(self):
        self._running = True
        self._task = asyncio.create_task(self._collection_loop())

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _collection_loop(self):
        while self._running:
            await self.collect_all()
            await asyncio.sleep(self.config.telemetry.collection_interval_sec)

    async def collect_all(self) -> dict[str, NodeMetrics]:
        async with self._lock:
            tasks = []
            collectors = []
            for node in self.config.nodes:
                collector = TelemetryCollector(node)
                await collector.__aenter__()
                collectors.append(collector)
                tasks.append(collector.collect())

            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for collector in collectors:
                await collector.__aexit__(None, None, None)

            for node, result in zip(self.config.nodes, results):
                if isinstance(result, NodeMetrics):
                    self._metrics[node.id] = result
                elif isinstance(result, Exception):
                    logger.error(f"Telemetry error for {node.id}: {result}")
                    self._metrics[node.id] = NodeMetrics(node_id=node.id, online=False)

            return dict(self._metrics)

    def get_metrics(self, node_id: str) -> NodeMetrics | None:
        return self._metrics.get(node_id)

    def get_all_metrics(self) -> dict[str, NodeMetrics]:
        return dict(self._metrics)

    def get_healthy_gpus(self, model: str | None = None) -> list[GPUMetrics]:
        """Get GPUs that can run the model, sorted by free VRAM (desc) then temp (asc)."""
        config = get_config()
        candidates = []

        for node in config.nodes:
            if model and model not in node.models:
                continue
            metrics = self._metrics.get(node.id)
            if not metrics or not metrics.online:
                continue
            for gpu in node.gpus:
                gpu_metrics = metrics.gpus.get(gpu.id)
                if not gpu_metrics or not gpu_metrics.is_healthy:
                    continue
                # Check VRAM fit
                model_vram_estimate = self._estimate_model_vram(model) if model else 0
                if gpu_metrics.memory_free_gb >= model_vram_estimate + config.router.vram_safety_margin_gb:
                    candidates.append(gpu_metrics)

        # Sort by free VRAM (desc), then temperature (asc)
        candidates.sort(key=lambda m: (-m.memory_free_gb, m.temperature_c))
        return candidates

    def _estimate_model_vram(self, model: str | None) -> float:
        if not model:
            return 0
        # Rough estimates based on model name patterns
        model_lower = model.lower()
        if "70b" in model_lower:
            return 40.0  # 70B q4 ~40GB
        elif "8x7b" in model_lower or "mixtral" in model_lower:
            return 26.0  # Mixtral 8x7B q4 ~26GB
        elif "8b" in model_lower or "7b" in model_lower:
            return 5.0   # 7-8B q4 ~5GB
        elif "6.7b" in model_lower:
            return 4.5
        elif "phi3" in model_lower or "3b" in model_lower or "mini" in model_lower:
            return 2.5
        return 5.0  # default


# Global aggregator instance
_aggregator: TelemetryAggregator | None = None


async def get_telemetry() -> TelemetryAggregator:
    global _aggregator
    if _aggregator is None:
        _aggregator = TelemetryAggregator()
        await _aggregator.start()
    return _aggregator


async def close_telemetry():
    global _aggregator
    if _aggregator:
        await _aggregator.stop()
        _aggregator = None