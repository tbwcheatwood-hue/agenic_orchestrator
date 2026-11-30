"""Remote Node Manager for LAN-based multi-node swarm coordination.

Handles:
- Connecting to discovered remote nodes via their compute router APIs
- Benchmarking remote nodes (latency, throughput, VRAM)
- Managing remote node lifecycle and health
- Distributing swarm tasks across remote nodes
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, UTC
from typing import Any, Dict, List, Optional, Callable, Awaitable

import httpx

from config import get_config
from mdns_discovery import DiscoveredNode, get_discovery

try:
    from shared_state import get_shared_state, BenchmarkResult as SharedBenchmarkResult
except ImportError:
    get_shared_state = None
    SharedBenchmarkResult = None

logger = logging.getLogger(__name__)


@dataclass
class RemoteNode:
    """Represents a remote compute node in the LAN."""
    id: str
    name: str
    host: str
    port: int
    node_type: str
    gpu_summary: str
    backends: List[str]
    version: str
    hardware_profile: Optional[str] = None
    source: str = "mdns"
    discovered_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_seen: datetime = field(default_factory=lambda: datetime.now(UTC))
    
    # Runtime state
    online: bool = False
    last_ping_ms: float = 0.0
    vram_total_gb: float = 0.0
    vram_used_gb: float = 0.0
    vram_free_gb: float = 0.0
    loaded_models: List[str] = field(default_factory=list)
    gpu_temps: Dict[int, float] = field(default_factory=dict)
    gpu_utils: Dict[int, float] = field(default_factory=dict)
    benchmark_score: float = 0.0
    last_benchmark: Optional[datetime] = None
    
    # Auth
    api_token: Optional[str] = None
    
    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"
    
    @property
    def vram_usage_pct(self) -> float:
        if self.vram_total_gb <= 0:
            return 0.0
        return (self.vram_used_gb / self.vram_total_gb) * 100
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "host": self.host,
            "port": self.port,
            "node_type": self.node_type,
            "gpu_summary": self.gpu_summary,
            "backends": self.backends,
            "version": self.version,
            "hardware_profile": self.hardware_profile,
            "source": self.source,
            "discovered_at": self.discovered_at.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "online": self.online,
            "last_ping_ms": self.last_ping_ms,
            "vram_total_gb": self.vram_total_gb,
            "vram_used_gb": self.vram_used_gb,
            "vram_free_gb": self.vram_free_gb,
            "vram_usage_pct": self.vram_usage_pct,
            "loaded_models": self.loaded_models,
            "gpu_temps": self.gpu_temps,
            "gpu_utils": self.gpu_utils,
            "benchmark_score": self.benchmark_score,
            "last_benchmark": self.last_benchmark.isoformat() if self.last_benchmark else None,
        }


@dataclass
class BenchmarkResult:
    """Result of a remote node benchmark."""
    node_id: str
    timestamp: datetime
    latency_ms: float
    throughput_tok_s: float
    vram_total_gb: float
    vram_free_gb: float
    models_available: List[str]
    success: bool
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "timestamp": self.timestamp.isoformat(),
            "latency_ms": self.latency_ms,
            "throughput_tok_s": self.throughput_tok_s,
            "vram_total_gb": self.vram_total_gb,
            "vram_free_gb": self.vram_free_gb,
            "models_available": self.models_available,
            "success": self.success,
            "error": self.error,
        }


class RemoteNodeManager:
    """Manages remote nodes for distributed swarm execution."""
    
    def __init__(self, api_token: Optional[str] = None):
        self.api_token = api_token
        self.nodes: Dict[str, RemoteNode] = {}
        self.benchmark_results: List[BenchmarkResult] = []
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._discovery_callback_id: Optional[int] = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._on_node_update: Optional[Callable[[RemoteNode], Awaitable[None]]] = None
        self._on_benchmark_complete: Optional[Callable[[BenchmarkResult], Awaitable[None]]] = None
    
    def set_callbacks(
        self,
        on_node_update: Optional[Callable[[RemoteNode], Awaitable[None]]] = None,
        on_benchmark_complete: Optional[Callable[[BenchmarkResult], Awaitable[None]]] = None,
    ):
        self._on_node_update = on_node_update
        self._on_benchmark_complete = on_benchmark_complete
    
    async def start(self):
        """Start the remote node manager."""
        self._running = True
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
        
        # Register with mDNS discovery
        discovery = await get_discovery()
        if discovery:
            self._discovery_callback_id = discovery.add_callback(self._on_discovery_update)
            # Load existing discovered nodes
            for node in discovery.get_discovered_nodes():
                self._add_or_update_node(node)
        
        # Start monitoring loop
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info("Remote node manager started")
    
    async def stop(self):
        """Stop the remote node manager."""
        self._running = False
        
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        
        if self._http_client:
            await self._http_client.aclose()
        
        # Unregister from mDNS discovery
        discovery = get_discovery()
        if discovery and self._discovery_callback_id is not None:
            discovery.remove_callback(self._discovery_callback_id)
        
        logger.info("Remote node manager stopped")
    
    def _on_discovery_update(self, node: DiscoveredNode):
        """Callback for mDNS discovery updates."""
        self._add_or_update_node(node)
    
    def _add_or_update_node(self, discovered: DiscoveredNode):
        """Add or update a remote node from discovery data."""
        if discovered.id in self.nodes:
            node = self.nodes[discovered.id]
            node.name = discovered.name
            node.host = discovered.host
            node.port = discovered.port
            node.node_type = discovered.node_type
            node.gpu_summary = discovered.gpu_summary
            node.backends = discovered.backends
            node.version = discovered.version
            node.hardware_profile = discovered.hardware_profile
            node.source = discovered.source
            node.last_seen = discovered.last_seen or datetime.now(UTC)
        else:
            node = RemoteNode(
                id=discovered.id,
                name=discovered.name,
                host=discovered.host,
                port=discovered.port,
                node_type=discovered.node_type,
                gpu_summary=discovered.gpu_summary,
                backends=discovered.backends,
                version=discovered.version,
                hardware_profile=discovered.hardware_profile,
                source=discovered.source,
                discovered_at=discovered.discovered_at or datetime.now(UTC),
                last_seen=discovered.last_seen or datetime.now(UTC),
                api_token=self.api_token,
            )
            self.nodes[discovered.id] = node
            logger.info(f"Discovered remote node: {node.name} ({node.host}:{node.port})")
    
    async def _monitor_loop(self):
        """Periodic monitoring of remote nodes."""
        while self._running:
            try:
                await self._check_all_nodes()
                await asyncio.sleep(30)  # Check every 30 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in monitor loop: {e}")
                await asyncio.sleep(5)
    
    async def _check_all_nodes(self):
        """Check health of all known remote nodes."""
        for node in list(self.nodes.values()):
            if self._running:
                await self._check_node(node)
    
    async def _check_node(self, node: RemoteNode) -> bool:
        """Check a single remote node's health and update its state."""
        if not self._http_client:
            return False
        
        headers = {}
        if node.api_token:
            headers["X-API-Key"] = node.api_token
        
        start = time.perf_counter()
        try:
            resp = await self._http_client.get(f"{node.base_url}/health", headers=headers)
            latency_ms = (time.perf_counter() - start) * 1000
            
            if resp.status_code == 200:
                data = resp.json()
                node.online = True
                node.last_ping_ms = latency_ms
                node.last_seen = datetime.now(UTC)
                
                # Parse detailed metrics if available
                if "gpus" in data:
                    for gpu in data["gpus"]:
                        node.vram_total_gb = gpu.get("memory_total_gb", 0)
                        node.vram_used_gb = gpu.get("memory_used_gb", 0)
                        node.vram_free_gb = gpu.get("memory_free_gb", 0)
                        gpu_id = gpu.get("name", "0")
                        node.gpu_temps[gpu_id] = gpu.get("temperature_c", 0)
                        node.gpu_utils[gpu_id] = gpu.get("utilization_pct", 0)
                
                if "loaded_models" in data:
                    node.loaded_models = data["loaded_models"]
                
                logger.debug(f"Node {node.name} healthy: {latency_ms:.1f}ms")
            else:
                node.online = False
                logger.warning(f"Node {node.name} health check failed: {resp.status_code}")
        except Exception as e:
            node.online = False
            node.last_ping_ms = 0
            logger.debug(f"Node {node.name} unreachable: {e}")
        
        # Notify callback
        if self._on_node_update:
            try:
                await self._on_node_update(node)
            except Exception as e:
                logger.error(f"Error in node update callback: {e}")
        
        return node.online
    
    async def benchmark_node(self, node_id: str, model: Optional[str] = None) -> BenchmarkResult:
        """Run a benchmark on a remote node."""
        node = self.nodes.get(node_id)
        if not node:
            return BenchmarkResult(
                node_id=node_id,
                timestamp=datetime.now(UTC),
                latency_ms=0,
                throughput_tok_s=0,
                vram_total_gb=0,
                vram_free_gb=0,
                models_available=[],
                success=False,
                error="Node not found",
            )
        
        if not self._http_client:
            return BenchmarkResult(
                node_id=node_id,
                timestamp=datetime.now(UTC),
                latency_ms=0,
                throughput_tok_s=0,
                vram_total_gb=0,
                vram_free_gb=0,
                models_available=[],
                success=False,
                error="HTTP client not initialized",
            )
        
        headers = {}
        if node.api_token:
            headers["X-API-Key"] = node.api_token
        
        # First get node info
        try:
            resp = await self._http_client.get(f"{node.base_url}/v1/models", headers=headers)
            if resp.status_code != 200:
                return BenchmarkResult(
                    node_id=node_id,
                    timestamp=datetime.now(UTC),
                    latency_ms=0,
                    throughput_tok_s=0,
                    vram_total_gb=0,
                    vram_free_gb=0,
                    models_available=[],
                    success=False,
                    error=f"Models endpoint failed: {resp.status_code}",
                )
            models_data = resp.json()
            models = [m["id"] for m in models_data.get("data", [])]
        except Exception as e:
            return BenchmarkResult(
                node_id=node_id,
                timestamp=datetime.now(UTC),
                latency_ms=0,
                throughput_tok_s=0,
                vram_total_gb=0,
                vram_free_gb=0,
                models_available=[],
                success=False,
                error=f"Failed to get models: {e}",
            )
        
        # Use specified model or first available
        test_model = model or (models[0] if models else None)
        if not test_model:
            return BenchmarkResult(
                node_id=node_id,
                timestamp=datetime.now(UTC),
                latency_ms=0,
                throughput_tok_s=0,
                vram_total_gb=node.vram_total_gb,
                vram_free_gb=node.vram_free_gb,
                models_available=models,
                success=False,
                error="No models available for benchmark",
            )
        
        # Run inference benchmark
        start = time.perf_counter()
        try:
            payload = {
                "model": test_model,
                "messages": [{"role": "user", "content": "Benchmark test. Reply with 'OK'."}],
                "max_tokens": 10,
                "temperature": 0.1,
            }
            resp = await self._http_client.post(
                f"{node.base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=30.0,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            
            if resp.status_code == 200:
                data = resp.json()
                tokens = data.get("usage", {}).get("completion_tokens", 10)
                throughput = (tokens / latency_ms) * 1000 if latency_ms > 0 else 0
                
                result = BenchmarkResult(
                    node_id=node_id,
                    timestamp=datetime.now(UTC),
                    latency_ms=latency_ms,
                    throughput_tok_s=throughput,
                    vram_total_gb=node.vram_total_gb,
                    vram_free_gb=node.vram_free_gb,
                    models_available=models,
                    success=True,
                )
            else:
                result = BenchmarkResult(
                    node_id=node_id,
                    timestamp=datetime.now(UTC),
                    latency_ms=latency_ms,
                    throughput_tok_s=0,
                    vram_total_gb=node.vram_total_gb,
                    vram_free_gb=node.vram_free_gb,
                    models_available=models,
                    success=False,
                    error=f"Inference failed: {resp.status_code} - {resp.text}",
                )
        except Exception as e:
            result = BenchmarkResult(
                node_id=node_id,
                timestamp=datetime.now(UTC),
                latency_ms=0,
                throughput_tok_s=0,
                vram_total_gb=node.vram_total_gb,
                vram_free_gb=node.vram_free_gb,
                models_available=models,
                success=False,
                error=f"Benchmark exception: {e}",
            )
        
        # Store result
        node.benchmark_score = result.throughput_tok_s if result.success else 0
        node.last_benchmark = result.timestamp
        self.benchmark_results.append(result)
        
        # Keep only last 100 results
        if len(self.benchmark_results) > 100:
            self.benchmark_results = self.benchmark_results[-100:]
        
        # Store in shared_state for persistence
        if get_shared_state and SharedBenchmarkResult:
            try:
                shared_state = await get_shared_state()
                if shared_state:
                    shared_result = SharedBenchmarkResult(
                        id=str(uuid.uuid4()),
                        benchmark_name="inference_latency",
                        model=test_model,
                        execution_target="remote",
                        node_id=node.id,
                        node_name=node.name,
                        hardware_profile={
                            "gpu_summary": node.gpu_summary,
                            "vram_total_gb": node.vram_total_gb,
                            "vram_free_gb": node.vram_free_gb,
                            "backends": node.backends,
                        },
                        metrics={
                            "latency_ms": result.latency_ms,
                            "throughput_tok_s": result.throughput_tok_s,
                            "tokens": tokens,
                        },
                        raw_output=result.error if not result.success else None,
                        tags=["remote", node.node_type, node.source],
                    )
                    await shared_state.add_benchmark_result(shared_result)
            except Exception as e:
                logger.warning(f"Failed to store benchmark in shared_state: {e}")
        
        # Notify callback
        if self._on_benchmark_complete:
            try:
                await self._on_benchmark_complete(result)
            except Exception as e:
                logger.error(f"Error in benchmark callback: {e}")
        
        return result
    
    async def benchmark_all_online(self, model: Optional[str] = None) -> List[BenchmarkResult]:
        """Benchmark all online remote nodes."""
        results = []
        for node in self.nodes.values():
            if node.online:
                result = await self.benchmark_node(node.id, model)
                results.append(result)
        return results
    
    def get_online_nodes(self) -> List[RemoteNode]:
        """Get all online remote nodes."""
        return [n for n in self.nodes.values() if n.online]
    
    def get_node(self, node_id: str) -> Optional[RemoteNode]:
        """Get a remote node by ID."""
        return self.nodes.get(node_id)
    
    def get_all_nodes(self) -> List[RemoteNode]:
        """Get all known remote nodes."""
        return list(self.nodes.values())
    
    def get_best_node_for_model(self, model: str) -> Optional[RemoteNode]:
        """Get the best available node for a specific model."""
        candidates = [
            n for n in self.nodes.values()
            if n.online and model in n.loaded_models
        ]
        if not candidates:
            # Fall back to nodes that have the model available but not loaded
            candidates = [
                n for n in self.nodes.values()
                if n.online and model in n.backends
            ]
        if not candidates:
            return None
        
        # Sort by benchmark score (highest first), then by free VRAM
        candidates.sort(key=lambda n: (n.benchmark_score, n.vram_free_gb), reverse=True)
        return candidates[0]
    
    def get_benchmark_history(self, node_id: Optional[str] = None, limit: int = 50) -> List[BenchmarkResult]:
        """Get benchmark history, optionally filtered by node."""
        results = self.benchmark_results
        if node_id:
            results = [r for r in results if r.node_id == node_id]
        return results[-limit:]


# Global instance
_remote_manager: Optional[RemoteNodeManager] = None


def get_remote_manager() -> Optional[RemoteNodeManager]:
    """Get the global remote node manager instance."""
    return _remote_manager


async def start_remote_manager(api_token: Optional[str] = None) -> RemoteNodeManager:
    """Start the global remote node manager."""
    global _remote_manager
    if _remote_manager is None:
        _remote_manager = RemoteNodeManager(api_token=api_token)
        await _remote_manager.start()
    return _remote_manager


async def stop_remote_manager():
    """Stop the global remote node manager."""
    global _remote_manager
    if _remote_manager:
        await _remote_manager.stop()
        _remote_manager = None