"""Configuration management for AI Swarm Engine."""
from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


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
    # Paired worker nodes (discovery.py): tailscale_ip and lan_ip are the two
    # routes to the same machine; `transport` selects the one traffic uses.
    lan_ip: str | None = None
    transport: Literal["lan", "tailscale"] = "tailscale"
    paired: bool = False
    machine_id: str | None = None
    worker_port: int | None = None

    @property
    def address(self) -> str:
        """Address inference traffic is sent to, per the preferred transport."""
        if self.transport == "lan" and self.lan_ip:
            return self.lan_ip
        return self.tailscale_ip

    @property
    def base_url(self) -> str:
        return f"http://{self.address}:{self.lm_link_port}/v1"

    @property
    def mcp_url(self) -> str:
        return f"http://{self.address}:{self.mcp_port}"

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
    gpu_grace_period_sec: int = 60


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
    max_wall_time_sec: int = 300


class ControllerConfig(BaseModel):
    bind: str = "127.0.0.1:1234"
    log_level: str = "INFO"

    @property
    def host(self) -> str:
        return self.bind.split(":")[0]

    @property
    def port(self) -> int:
        return int(self.bind.split(":")[1])


class LANConfig(BaseModel):
    """LAN networking configuration."""
    enabled: bool = False
    port: int = 1234
    bind_address: str = "0.0.0.0"  # Only used when enabled=True
    api_token: str | None = None
    mdns_enabled: bool = True
    mdns_service_name: str = "_aibench._tcp.local."
    discovery_interval_sec: int = 30
    remote_node_timeout_sec: int = 10
    health_check_interval_sec: int = 60
    controller_host: str = "auto"
    allowed_networks: list[str] = []


class RemoteNodeConfig(BaseModel):
    """Remote inference node configuration."""
    id: str
    name: str
    url: str
    node_type: Literal["ollama", "lmstudio", "llamacpp", "aibench", "custom"] = "custom"
    auth_token: str | None = None
    hardware_profile: dict | None = None
    enabled: bool = True
    added_at: str | None = None
    last_seen: str | None = None
    status: Literal["online", "offline", "unknown"] = "unknown"


class PairedGPU(BaseModel):
    id: str
    name: str
    vram_gb: float
    device_index: int = 0


class PairedNodeConfig(BaseModel):
    """A worker machine this controller has paired with.

    `secret` is the per-node HMAC key (hex) issued at pairing time; it is the
    only credential that authorises control actions on the worker.
    """

    node_id: str
    hostname: str
    secret: str
    controller_id: str
    lan_ip: str | None = None
    tailscale_ip: str | None = None
    port: int = 8765
    lm_port: int = 1234
    transport: Literal["lan", "tailscale"] = "tailscale"
    gpus: list[PairedGPU] = Field(default_factory=list)
    paired_at: str = ""

    def to_node_config(self) -> NodeConfig:
        return NodeConfig(
            id=self.node_id,
            name=self.hostname,
            tailscale_ip=self.tailscale_ip or self.lan_ip or "",
            lan_ip=self.lan_ip,
            lm_link_port=self.lm_port,
            mcp_port=0,
            gpus=[GPUConfig(**g.model_dump()) for g in self.gpus],
            labels=["paired-worker", self.transport],
            transport=self.transport,
            paired=True,
            machine_id=self.node_id,
            worker_port=self.port,
        )


class MeshConfig(BaseModel):
    """LAN + Tailscale node discovery, pairing and worker control (discovery.py)."""

    enabled: bool = True
    service_type: str = "_lmlink-swarm._tcp.local."
    worker_port: int = 8765
    controller_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    controller_lan_ip: str = "auto"  # "auto" or an explicit RFC1918 address
    bootstrap_port: int = 8081  # LAN-facing port serving /bootstrap.py (the HUD's port)
    tailscale_binary: str = "tailscale"
    tailscale_poll_interval_sec: int = 5
    probe_interval_sec: int = 5
    peer_ttl_sec: int = 90
    pairing_token_ttl_sec: int = 900
    # Shared secret for one-click pairing of LAN-only machines.
    cluster_secret: str | None = None
    ssh_timeout_sec: int = 300  # remote bootstrap installs dependencies, so this is slow
    # Optional mTLS: when tls_ca is set, worker traffic uses https with client certs.
    tls_ca: str | None = None
    tls_cert: str | None = None
    tls_key: str | None = None
    paired_nodes: list[PairedNodeConfig] = Field(default_factory=list)


class Config(BaseModel):
    controller: ControllerConfig = Field(default_factory=ControllerConfig)
    nodes: list[NodeConfig] = Field(default_factory=list)
    router: RouterConfig = Field(default_factory=RouterConfig)
    failover: FailoverConfig = Field(default_factory=FailoverConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    shared_state: SharedStateConfig = Field(default_factory=SharedStateConfig)
    circuit_breakers: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    lan: LANConfig = Field(default_factory=LANConfig)
    remote_nodes: list[RemoteNodeConfig] = Field(default_factory=list)
    mesh: MeshConfig = Field(default_factory=MeshConfig)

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
        return min(candidates, key=lambda n: n.id)

    def get_remote_node(self, node_id: str) -> RemoteNodeConfig | None:
        for node in self.remote_nodes:
            if node.id == node_id:
                return node
        return None

    def get_enabled_remote_nodes(self) -> list[RemoteNodeConfig]:
        return [n for n in self.remote_nodes if n.enabled]


# Global config instance
_config: Config | None = None
_config_lock = asyncio.Lock()


def get_config() -> Config:
    global _config
    if _config is None:
        # Fast path without lock for already-initialized
        pass
    return _config


async def aget_config() -> Config:
    """Async version with lock for hot-reload safety."""
    global _config
    async with _config_lock:
        if _config is None:
            _config = Config.load()
        return _config


def set_config(config: Config) -> None:
    global _config
    _config = config


def save_mesh_config(mesh: MeshConfig, path: str | Path | None = None) -> None:
    """Persist the `mesh` section to the config file atomically.

    Only that section is rewritten; every other key is carried over from disk
    so this never clobbers a concurrent `lan`/`remote_nodes` update.
    """
    if path is None:
        path = os.environ.get("AI_SWARM_CONFIG", "config.yaml")
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    data = dict(data or {})
    data["mesh"] = mesh.model_dump()
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(yaml.safe_dump(data, default_flow_style=False, sort_keys=False))
    os.replace(tmp, path)