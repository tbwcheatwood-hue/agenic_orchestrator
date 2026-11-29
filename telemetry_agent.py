"""Telemetry Agent - runs on each worker node to expose GPU metrics via HTTP."""
from __future__ import annotations

import asyncio
import logging
import subprocess
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GPUMetric:
    index: int
    name: str
    temperature_c: float
    power_watts: float
    memory_used_mb: int
    memory_total_mb: int
    memory_free_mb: int
    utilization_pct: float
    memory_utilization_pct: float


class GPUResponse(BaseModel):
    gpu_id: str
    node_id: str
    temperature_c: float
    power_watts: float
    memory_used_mb: int
    memory_total_mb: int
    memory_free_mb: int
    utilization_pct: float
    memory_utilization_pct: float


class TelemetryAgent:
    def __init__(self, node_id: str, gpu_count: int = 1):
        self.node_id = node_id
        self.gpu_count = gpu_count
        self._cache: dict[int, GPUMetric] = {}
        self._running = False

    async def collect_all(self) -> dict[int, GPUMetric]:
        """Collect metrics from all GPUs."""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,temperature.gpu,power.draw,memory.used,memory.total,memory.free,utilization.gpu,utilization.memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if result.returncode != 0:
                logger.warning(f"nvidia-smi failed: {result.stderr}")
                return self._cache

            for line in result.stdout.strip().split("\n"):
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 9:
                    idx = int(parts[0])
                    self._cache[idx] = GPUMetric(
                        index=idx,
                        name=parts[1],
                        temperature_c=float(parts[2]),
                        power_watts=float(parts[3]),
                        memory_used_mb=int(parts[4]),
                        memory_total_mb=int(parts[5]),
                        memory_free_mb=int(parts[6]),
                        utilization_pct=float(parts[7]),
                        memory_utilization_pct=float(parts[8]),
                    )
        except (subprocess.SubprocessError, ValueError, IndexError, FileNotFoundError) as e:
            logger.warning(f"GPU metric collection error: {e}")

        return self._cache

    async def collect_one(self, gpu_index: int) -> GPUMetric | None:
        await self.collect_all()
        return self._cache.get(gpu_index)


agent: TelemetryAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    # Node ID and GPU count would come from config/env
    import os
    node_id = os.environ.get("NODE_ID", "unknown")
    gpu_count = int(os.environ.get("GPU_COUNT", "1"))
    agent = TelemetryAgent(node_id, gpu_count)
    yield
    agent = None


app = FastAPI(title="AI Swarm Telemetry Agent", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "healthy", "node_id": agent.node_id if agent else "unknown"}


@app.get("/gpus")
async def list_gpus():
    if not agent:
        return {"gpus": []}
    metrics = await agent.collect_all()
    return {
        "gpus": [
            {
                "index": m.index,
                "name": m.name,
                "temperature_c": m.temperature_c,
                "power_watts": m.power_watts,
                "memory_used_mb": m.memory_used_mb,
                "memory_total_mb": m.memory_total_mb,
                "memory_free_mb": m.memory_free_mb,
                "utilization_pct": m.utilization_pct,
                "memory_utilization_pct": m.memory_utilization_pct,
            }
            for m in metrics.values()
        ]
    }


@app.get("/gpu/{gpu_id}")
async def get_gpu(gpu_id: str):
    if not agent:
        return {"error": "Agent not initialized"}

    # gpu_id format: "gpu0", "gpu1", etc.
    try:
        idx = int(gpu_id.replace("gpu", ""))
    except ValueError:
        return {"error": "Invalid GPU ID format"}

    metric = await agent.collect_one(idx)
    if not metric:
        return {"error": "GPU not found"}

    return {
        "gpu_id": gpu_id,
        "node_id": agent.node_id,
        "temperature_c": metric.temperature_c,
        "power_watts": metric.power_watts,
        "memory_used_mb": metric.memory_used_mb,
        "memory_total_mb": metric.memory_total_mb,
        "memory_free_mb": metric.memory_free_mb,
        "utilization_pct": metric.utilization_pct,
        "memory_utilization_pct": metric.memory_utilization_pct,
    }


def main():
    import os
    port = int(os.environ.get("TELEMETRY_PORT", "9090"))
    host = os.environ.get("TELEMETRY_HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()