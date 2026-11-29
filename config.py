"""Configuration management for AI Swarm Engine."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GPUConfig(BaseModel):
    id: str
    name: str
    vram_gb: float
    device_index: int = 0


class NodeConfig(BaseModel):
    id: str
    name: str
    tailscale_ip: str
    lm_link_port: int = 1234
    mcp_port: int = 8080
    gpus: list[GPUConfig] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://{self.tailscale_ip}:{self.lm_link_port}/v1"

    @property
    def mcp_url(self) -> str:
        return f"http://{self.tailscale_ip}:{self.mcp_port}"

    @property
    def total_vram_gb(self) -> float:
        return sum(g.vram_gb for g in self.gpus)

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)


class RouterConfig(BaseModel):
    prewarm_enabled: bool = True
    prewarm_tokens: int = 1
    health_check_interval_sec: int = 10
    request_timeout_sec: int = 120
    max_retries: int = 3
    retry_backoff_base: float = 1.5
    thermal_throttle_celsius: int = 80
    vram_safety_margin_gb: float = 1.0


class FailoverConfig(BaseModel):
    enabled: bool = True
    fallback_models: list[str] = Field(default_factory=list)
    oom_retry_smaller_quant: bool = True


class TelemetryConfig(BaseModel):
    port: int = 9090
    bind: str = "0.0.0.0"
    collection_interval_sec: int = 5


class SharedStateConfig(BaseModel):
    type: Literal["sqlite", "redis"] = "sqlite"
    path: str = "./data/swarm_state.db"
    url: str | None = None


class CircuitBreakerConfig(BaseModel):
    max_tokens_per_agent: int = 8192
    max_turns_per_agent: int = 20
    repetition_ngram: int = 4
    repetition_threshold: float = 0.15
    tdp_limit_watts: int = 350
    temp_limit_celsius: int = 83


class ControllerConfig(BaseModel):
    bind: str = "127.0.0.1:1234"
    log_level: str = "INFO"

    @property
    def host(self) -> str:
        return self.bind.split(":")[0]

    @property
    def port(self) -> int:
        return int(self.bind.split(":")[1])


class Config(BaseModel):
    controller: ControllerConfig = Field(default_factory=ControllerConfig)
    nodes: list[NodeConfig] = Field(default_factory=list)
    router: RouterConfig = Field(default_factory=RouterConfig)
    failover: FailoverConfig = Field(default_factory=FailoverConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    shared_state: SharedStateConfig = Field(default_factory=SharedStateConfig)
    circuit_breakers: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        if path is None:
            path = os.environ.get("AI_SWARM_CONFIG", "config.yaml")
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        import yaml
        with path.open() as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def get_node(self, node_id: str) -> NodeConfig | None:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def get_gpu(self, node_id: str, gpu_id: str) -> GPUConfig | None:
        node = self.get_node(node_id)
        if not node:
            return None
        for gpu in node.gpus:
            if gpu.id == gpu_id:
                return gpu
        return None

    def find_nodes_with_model(self, model: str) -> list[NodeConfig]:
        return [n for n in self.nodes if model in n.models]

    def find_best_node_for_model(self, model: str, exclude_nodes: set[str] | None = None) -> NodeConfig | None:
        exclude = exclude_nodes or set()
        candidates = [n for n in self.nodes if model in n.models and n.id not in exclude]
        if not candidates:
            return None
        # Prefer node with most free VRAM, coolest temp (telemetry will update)
        return min(candidates, key=lambda n: n.id)  # placeholder - telemetry enhances this


# Global config instance
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config.load()
    return _config


def set_config(config: Config) -> None:
    global _config
    _config = config