"""AI Swarm Command Deck - Futuristic Web Dashboard (FastAPI + WebSocket).

Implements the "Tactile Cyber-Industrial" design system:
- Obsidian canvas (#0B0C0E) with micro-grid
- Brushed copper-slate panels (#161312) with copper hairline borders
- Luminous lavender accent for active inference/routing
- Tactical olive green for nominal telemetry
- Amber-copper / crimson for alerts
- JetBrains Mono with tabular numerals
- Mechanical switch toggles for Air-Gap, JIT Pre-Warm, Judge Mode
- Asymmetrical Command Deck Grid layout
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, asdict
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, APIRouter, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx

from config import get_config, NodeConfig, GPUConfig
from router import Router, verify_api_token
from discovery import create_bootstrap_router
from telemetry import TelemetryAggregator, NodeMetrics, GPUMetrics, get_telemetry
from worker_agent import local_addresses

try:
    from mdns_discovery import MDNSDiscovery, start_discovery, stop_discovery, get_discovery
except ImportError:
    MDNSDiscovery = None
    start_discovery = None
    stop_discovery = None
    get_discovery = None

try:
    from remote_manager import RemoteNodeManager, start_remote_manager, stop_remote_manager, get_remote_manager, BenchmarkResult
except ImportError:
    RemoteNodeManager = None
    start_remote_manager = None
    stop_remote_manager = None
    get_remote_manager = None
    BenchmarkResult = None

logger = logging.getLogger(__name__)


@dataclass
class RoutingEvent:
    """Structured routing event for the event feed."""
    timestamp: float
    agent_role: str
    model: str
    node_id: str
    gpu_id: str
    latency_ms: float
    tokens: int
    tokens_per_sec: float
    fallback: bool = False
    prewarm: bool = False
    failover: bool = False
    ref_id: str = ""


class CommandDeckDashboard:
    """Web dashboard with WebSocket real-time updates."""

    def __init__(self, port: int = 8081, html_path: str = "dashboard.html"):
        self.port = port
        self.html_path = html_path
        self.app = FastAPI(title="AI Swarm Command Deck")
        self.telemetry: Optional[TelemetryAggregator] = None
        self.router: Optional[Router] = None
        self._clients: Set[WebSocket] = set()
        self._running = False
        self._broadcast_task: Optional[asyncio.Task] = None
        self._routing_events: List[RoutingEvent] = []
        self._raw_logs: List[Dict[str, Any]] = []
        self._max_events = 200
        self._max_logs = 500
        # mDNS discovery
        self._discovery: Optional[MDNSDiscovery] = None
        self.discovered_nodes: List[Dict[str, Any]] = []
        # Remote node manager
        self._remote_manager: Optional[RemoteNodeManager] = None
        # Orchestrator link: pairing state and routing tables live in the router process
        self._proxy_client: Optional[httpx.AsyncClient] = None
        self._mesh_cache: Optional[tuple[float, dict]] = None
        self._last_event_id: int = 0  # 0 so the feed replays the orchestrator's recent history once
        self._setup_routes()

    @property
    def _orchestrator_url(self) -> str:
        return f"http://{get_config().controller.bind}"

    def _proxy(self) -> httpx.AsyncClient:
        if self._proxy_client is None:
            # Long timeout: an SSH bootstrap or a model load can legitimately take minutes.
            self._proxy_client = httpx.AsyncClient(base_url=self._orchestrator_url, timeout=httpx.Timeout(320.0, connect=2.0))
        return self._proxy_client

    def _setup_routes(self):
        @self.app.get("/")
        async def root():
            return FileResponse(self.html_path)

        @self.app.get("/health")
        async def health():
            return {
                "status": "healthy",
                "timestamp": datetime.now(UTC).isoformat(),
                "clients": len(self._clients),
                "router_connected": self.router is not None,
            }

        @self.app.get("/api/discovered")
        async def get_discovered():
            """Get discovered nodes from mDNS."""
            return {"discovered": self.discovered_nodes}

        # Remote node management endpoints
        @self.app.get("/api/remote/nodes")
        async def get_remote_nodes():
            """Get all remote nodes with their status."""
            if self._remote_manager:
                return {"nodes": [n.to_dict() for n in self._remote_manager.get_all_nodes()]}
            return {"nodes": []}

        @self.app.get("/api/remote/nodes/{node_id}")
        async def get_remote_node(node_id: str):
            """Get a specific remote node."""
            if self._remote_manager:
                node = self._remote_manager.get_node(node_id)
                if node:
                    return node.to_dict()
            return {"error": "Node not found"}, 404

        @self.app.post("/api/remote/nodes/{node_id}/benchmark")
        async def benchmark_remote_node(node_id: str, model: str = None):
            """Run a benchmark on a remote node."""
            if self._remote_manager:
                result = await self._remote_manager.benchmark_node(node_id, model)
                return result.to_dict()
            return {"error": "Remote manager not available"}, 503

        @self.app.post("/api/remote/benchmark-all")
        async def benchmark_all_remote(model: str = None):
            """Benchmark all online remote nodes."""
            if self._remote_manager:
                results = await self._remote_manager.benchmark_all_online(model)
                return {"results": [r.to_dict() for r in results]}
            return {"error": "Remote manager not available"}, 503

        @self.app.get("/api/remote/benchmarks")
        async def get_benchmark_history(node_id: str = None, limit: int = 50):
            """Get benchmark history."""
            if self._remote_manager:
                results = self._remote_manager.get_benchmark_history(node_id, limit)
                return {"results": [r.to_dict() for r in results]}
            return {"results": []}

        @self.app.get("/api/benchmarks/leaderboard")
        async def get_benchmark_leaderboard(benchmark_name: str = "inference_latency", execution_target: str = "remote", metric: str = "throughput_tok_s", limit: int = 10):
            try:
                from shared_state import get_shared_state
                shared_state = await get_shared_state()
                results = await shared_state.get_benchmark_leaderboard(
                    benchmark_name=benchmark_name,
                    execution_target=execution_target,
                    metric=metric,
                    limit=limit,
                )
                return {"results": [r.__dict__ for r in results]}
            except Exception as e:
                return {"results": [], "error": str(e)}

        # LAN token management endpoints (proxy to shared_state)
        @self.app.get("/lan/tokens")
        async def list_lan_tokens():
            """List all LAN API tokens."""
            from shared_state import get_shared_state
            shared_state = await get_shared_state()
            tokens = await shared_state.list_api_tokens()
            return [
                {
                    "id": t.id,
                    "token": t.token,
                    "name": t.name,
                    "created_at": t.created_at.isoformat(),
                    "last_used": t.last_used.isoformat() if t.last_used else None,
                    "expires_at": t.expires_at.isoformat() if t.expires_at else None,
                    "active": t.active,
                }
                for t in tokens
            ]

        @self.app.post("/lan/token")
        async def create_lan_token(request: dict):
            """Create a new LAN API token."""
            from shared_state import get_shared_state
            shared_state = await get_shared_state()
            name = request.get("name", "dashboard-token")
            expires_days = request.get("ttl_hours", 24) / 24
            token = await shared_state.create_api_token(name, int(expires_days))
            return {
                "id": token.id,
                "token": token.token,
                "name": token.name,
                "created_at": token.created_at.isoformat(),
                "last_used": token.last_used.isoformat() if token.last_used else None,
                "expires_at": token.expires_at.isoformat() if token.expires_at else None,
                "active": token.active,
            }

        @self.app.delete("/lan/tokens/{token_id}")
        async def revoke_lan_token(token_id: str):
            """Revoke a LAN API token."""
            from shared_state import get_shared_state
            shared_state = await get_shared_state()
            success = await shared_state.revoke_api_token(token_id)
            if success:
                return {"ok": True, "message": "Token revoked"}
            return {"error": "Token not found"}, 404
            """Get benchmark leaderboard from shared_state."""
            try:
                from shared_state import get_shared_state
                shared_state = await get_shared_state()
                if shared_state:
                    results = await shared_state.get_benchmark_leaderboard(
                        benchmark_name=benchmark_name,
                        execution_target=execution_target,
                        metric=metric,
                        limit=limit,
                    )
                    return {"results": [r.__dict__ for r in results]}
            except Exception as e:
                logger.error(f"Error getting leaderboard: {e}")
            return {"results": [], "error": str(e)}

        @self.app.websocket("/ws")
        async def websocket_endpoint(ws: WebSocket):
            await ws.accept()
            self._clients.add(ws)
            logger.info(f"Dashboard client connected. Total: {len(self._clients)}")
            try:
                # Send initial state immediately
                await ws.send_json(await self._collect_dashboard_data())
                while True:
                    msg = await ws.receive_text()
                    await self._handle_client_message(ws, msg)
            except WebSocketDisconnect:
                pass
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
            finally:
                self._clients.discard(ws)
                logger.info(f"Dashboard client disconnected. Total: {len(self._clients)}")

        @self.app.post("/api/control/{key}")
        async def control_endpoint(key: str, value: bool):
            """REST endpoint for control toggles (fallback if WS not available)."""
            await self._apply_control(key, value)
            return {"ok": True, "key": key, "value": value}

        # --- node pairing, transported to the orchestrator ---
        self.app.include_router(create_bootstrap_router())
        mesh = APIRouter(prefix="/api/nodes", dependencies=[Depends(verify_api_token)])

        @mesh.api_route("", methods=["GET", "POST", "DELETE"])
        @mesh.api_route("/{path:path}", methods=["GET", "POST", "DELETE"])
        async def proxy_nodes(request: Request, path: str = ""):
            """Forward a node-management call to the orchestrator, which owns pairing state."""
            try:
                # No trailing slash when path is empty: the orchestrator would 307 it away.
                upstream = await self._proxy().request(
                    request.method, "/api/nodes" + (f"/{path}" if path else ""), content=await request.body() or None,
                    params=request.query_params,
                    headers={"content-type": request.headers.get("content-type", "application/json")},
                )
            except httpx.ConnectError:
                return JSONResponse(status_code=503, content={
                    "error": "Orchestrator not running",
                    "detail": f"Start it first with ./launch-swarm.sh router (expected at {self._orchestrator_url})",
                })
            except httpx.HTTPError as exc:
                return JSONResponse(status_code=502, content={"error": "Orchestrator unreachable", "detail": str(exc)})
            try:
                content = upstream.json()
            except ValueError:
                content = {"error": "Invalid orchestrator response", "detail": upstream.text[:500]}
            return JSONResponse(status_code=upstream.status_code, content=content)

        self.app.include_router(mesh)

    async def mesh_snapshot(self) -> Optional[dict]:
        """Current peer/pairing view from the orchestrator, cached for one broadcast tick."""
        if self._mesh_cache and time.time() - self._mesh_cache[0] < 1.0:
            return self._mesh_cache[1]
        try:
            resp = await self._proxy().get("/api/nodes", timeout=5.0)
            if resp.status_code != 200:
                return None
            mesh = resp.json()
        except httpx.HTTPError:
            return None
        self._mesh_cache = (time.time(), mesh)
        newest = max((e.get("id", 0) for e in mesh.get("events", [])), default=0)
        for event in mesh.get("events", []):
            if self._last_event_id < event.get("id", 0) <= newest:
                self.add_raw_log("info", f"[mesh] {event.get('kind')}: {event.get('hostname') or event.get('node_id', '')[:12]} {event.get('detail', '')}")
        self._last_event_id = max(self._last_event_id, newest)
        return mesh

    def lan_link_mbps(self) -> Optional[int]:
        """Link speed of the controller's LAN interface, for the transport badge (Linux sysfs)."""
        try:
            import psutil
            ip = self._local_lan_ip()
            if not ip:
                return None
            for iface, addrs in psutil.net_if_addrs().items():
                if any(a.address == ip for a in addrs):
                    return int(Path(f"/sys/class/net/{iface}/speed").read_text().strip()) or None
        except (OSError, ValueError):
            pass
        return None

    async def _handle_client_message(self, ws: WebSocket, msg: str):
        try:
            data = json.loads(msg)
            if data.get("type") == "control":
                await self._apply_control(data["key"], data["value"])
        except json.JSONDecodeError:
            pass

    async def _apply_control(self, key: str, value: bool):
        """Apply control toggle to router/config."""
        logger.info(f"Control toggle: {key} = {value}")
        if self.router:
            if key == "prewarm":
                self.router.config.router.prewarm_enabled = value
            elif key == "judge":
                # Could enable/disable judge consensus mode
                pass
            elif key == "airgap":
                # Air-gap is enforced at firewall level; this is UI state
                pass
        # Broadcast to all clients
        await self._broadcast_control(key, value)

    async def _broadcast_control(self, key: str, value: bool):
        msg = json.dumps({"type": "control_update", "key": key, "value": value})
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:
                self._clients.discard(ws)

    def record_routing_event(self, decision, latency_ms: float, tokens: int, agent_role: str = "", ref_id: str = ""):
        """Record a routing event for the event feed."""
        tokens_per_sec = tokens / (latency_ms / 1000) if latency_ms > 0 else 0
        event = RoutingEvent(
            timestamp=time.time(),
            agent_role=agent_role or decision.model,
            model=decision.model,
            node_id=decision.node_id,
            gpu_id=decision.gpu_id,
            latency_ms=latency_ms,
            tokens=tokens,
            tokens_per_sec=tokens_per_sec,
            fallback=decision.fallback,
            prewarm=getattr(decision, 'prewarm', False),
            failover=getattr(decision, 'failover', False),
            ref_id=ref_id,
        )
        self._routing_events.append(event)
        if len(self._routing_events) > self._max_events:
            self._routing_events.pop(0)

    def add_raw_log(self, level: str, message: str):
        """Add a raw log entry."""
        self._raw_logs.append({
            "timestamp": time.time(),
            "level": level,
            "message": message,
        })
        if len(self._raw_logs) > self._max_logs:
            self._raw_logs.pop(0)

    async def start(self, router: Optional[Router] = None):
        """Start the dashboard server."""
        self.telemetry = await get_telemetry()
        self.router = router
        self._running = True

        # Wait for first telemetry collection to ensure GPU metrics are available
        if self.telemetry:
            await self.telemetry.collect_all()

        # Start mDNS discovery if LAN mode is enabled
        config = get_config()
        if config.lan.enabled and config.lan.mdns_enabled and MDNSDiscovery and start_discovery:
            try:
                # Build hardware summary
                gpu_summary = None
                backends = []
                if self.telemetry:
                    for node in config.nodes:
                        metrics = self.telemetry.get_metrics(node.id)
                        if metrics:
                            for gpu in node.gpus:
                                gm = metrics.gpus.get(gpu.id)
                                if gm and gm.memory_total_mb > 0:
                                    if gpu_summary is None:
                                        gpu_summary = f"{gpu.name}:{gm.memory_total_gb:.1f}GB"
                                    else:
                                        gpu_summary += f", {gpu.name}:{gm.memory_total_gb:.1f}GB"
                            backends = list(set(metrics.loaded_models))

                self._discovery = await start_discovery(
                    service_name=config.lan.mdns_service_name,
                    port=config.lan.port,
                    node_name=socket.gethostname(),  # Use hostname
                    node_type="aibench",
                    hardware_summary=gpu_summary,
                    backends=backends,
                    version="1.0.0",
                )
                
                # Register callback to update discovered nodes
                if self._discovery:
                    self._discovery.add_callback(self._on_node_discovered)
                    logger.info("mDNS discovery started")
            except Exception as e:
                logger.warning(f"Failed to start mDNS discovery: {e}")

        # Start remote node manager if LAN mode is enabled
        if config.lan.enabled and RemoteNodeManager and start_remote_manager:
            try:
                self._remote_manager = await start_remote_manager(api_token=config.lan.api_token)
                # Set up callbacks to update dashboard
                self._remote_manager.set_callbacks(
                    on_node_update=self._on_remote_node_update,
                    on_benchmark_complete=self._on_benchmark_complete,
                )
                # Also get existing discovered nodes from discovery
                if get_discovery:
                    discovery = await get_discovery()
                    if discovery:
                        for node in discovery.get_discovered_nodes():
                            self._on_node_discovered(node)
                logger.info("Remote node manager started")
            except Exception as e:
                logger.warning(f"Failed to start remote node manager: {e}")

        # Start broadcast loop
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())

        import uvicorn
        config = uvicorn.Config(
            self,
            host=get_config().lan.bind_address or "0.0.0.0",
            port=self.port,
            log_level="warning",
            loop="asyncio",
        )
        server = uvicorn.Server(config)
        await server.serve()

    def _on_remote_node_update(self, node):
        """Callback for remote node state updates."""
        # Update discovered nodes list with remote manager data
        if self._remote_manager:
            self.discovered_nodes = [n.to_dict() for n in self._remote_manager.get_all_nodes()]

    def _on_node_discovered(self, node):
        """Callback for mDNS node discovery."""
        # Add or update discovered node in our list
        existing = next((n for n in self.discovered_nodes if n.get('id') == node.id), None)
        if existing:
            existing.update(node.to_dict())
        else:
            self.discovered_nodes.append(node.to_dict())

    def _on_benchmark_complete(self, result):
        """Callback for benchmark completion."""
        # Could trigger a dashboard update or notification
        logger.info(f"Benchmark complete for {result.node_id}: {result.throughput_tok_s:.1f} tok/s")

    async def stop(self):
        """Stop the dashboard server."""
        self._running = False
        
        # Stop mDNS discovery
        if self._discovery and stop_discovery:
            try:
                await stop_discovery()
            except Exception as e:
                logger.warning(f"Error stopping mDNS discovery: {e}")
        
        # Stop remote node manager
        if self._remote_manager and stop_remote_manager:
            try:
                await stop_remote_manager()
            except Exception as e:
                logger.warning(f"Error stopping remote node manager: {e}")
        
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:
                pass
        self._clients.clear()
        if self._proxy_client:
            await self._proxy_client.aclose()
            self._proxy_client = None

    async def _broadcast_loop(self):
        """Periodically broadcast state to all connected clients."""
        while self._running:
            await asyncio.sleep(1.5)  # ~40fps feel for gauges, 1.5s for full state
            if not self._clients:
                continue
            data = await self._collect_dashboard_data()
            msg = json.dumps(data)
            for ws in list(self._clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    self._clients.discard(ws)

    async def _collect_dashboard_data(self) -> Dict[str, Any]:
        """Collect all telemetry data for the dashboard."""
        config = get_config()
        nodes_data = []
        gpus_data = []
        routing_data = []

        for node in config.nodes:
            if node.paired:
                continue  # paired workers are reported by the orchestrator, which holds their telemetry
            metrics = self.telemetry.get_metrics(node.id) if self.telemetry else None
            nodes_data.append({
                "id": node.id,
                "name": node.name,
                "ip": node.tailscale_ip,
                "online": metrics.online if metrics else False,
                "ping_ms": metrics.ping_ms if metrics else 0,
                "loaded_models": metrics.loaded_models if metrics else [],
                "transport": node.transport,
                "lan_ip": node.lan_ip,
                "paired": False,
            })
            if metrics:
                for gpu in node.gpus:
                    gm = metrics.gpus.get(gpu.id)
                    if gm:
                        total_gb = gm.memory_total_mb / 1024
                        used_pct = (gm.memory_used_gb / total_gb * 100) if total_gb > 0 else 0
                        free_pct = 100 - used_pct
                        gpus_data.append({
                            "name": gpu.name,
                            "node": node.name,
                            "node_id": node.id,
                            "gpu_id": gpu.id,
                            "temperature_c": gm.temperature_c,
                            "power_watts": gm.power_watts,
                            "memory_used_gb": gm.memory_used_gb,
                            "memory_total_gb": total_gb,
                            "memory_free_gb": gm.memory_free_gb,
                            "memory_used_pct": used_pct,
                            "memory_free_pct": free_pct,
                            "utilization_pct": gm.utilization_pct,
                            "loaded_models": gm.loaded_models,
                            "mutex_active": getattr(gm, 'mutex_active', False),
                        })

        mesh = await self.mesh_snapshot()
        if mesh:
            self._merge_paired(mesh, nodes_data, gpus_data)

        if self.router:
            stats = self.router.get_stats()
            for model, instances in stats.get("loaded_models", {}).items():
                for inst in instances:
                    routing_data.append({
                        "model": model,
                        "node": inst["node"],
                        "gpu": inst["gpu"],
                        "status": inst["status"],
                        "requests": inst["requests"],
                        "tokens": inst["tokens"],
                        "tokens_per_sec": inst.get("tokens_per_sec", 0),
                        "free_vram_gb": inst["free_vram_gb"],
                        "latency_ms": inst.get("latency_ms", 0),
                        "node_id": inst["node"],
                        "gpu_id": inst["gpu"],
                    })

        return {
            "nodes": nodes_data,
            "gpus": gpus_data,
            "routing": routing_data,
            "events": [asdict(e) for e in self._routing_events[-50:]],
            "logs": self._raw_logs[-100:],
            "discovered": self.discovered_nodes,
            "remote_nodes": [n.to_dict() for n in self._remote_manager.get_all_nodes()] if self._remote_manager else [],
            "lan_config": {
                "enabled": config.lan.enabled,
                "mdns_enabled": config.lan.mdns_enabled,
                "port": config.lan.port,
                "mdns_service_name": config.lan.mdns_service_name,
                "controller_host": config.lan.controller_host,
                "allowed_networks": config.lan.allowed_networks,
            },
            "mesh": mesh,
            "lan_link_mbps": self.lan_link_mbps(),
            "controller_lan_ip": (mesh or {}).get("controller_lan_ip") or self._local_lan_ip(),
            "bootstrap_port": (mesh or {}).get("bootstrap_port") or 8081,
        }

    @staticmethod
    def _local_lan_ip() -> Optional[str]:
        lan, _ = local_addresses()
        return lan[0] if lan else None

    @staticmethod
    def _merge_paired(mesh: dict, nodes_data: list, gpus_data: list) -> None:
        """Add paired workers, with the orchestrator's telemetry for them, to the HUD payload."""
        telemetry = mesh.get("telemetry") or {}
        for record in mesh.get("paired", []):
            t = telemetry.get(record["node_id"])
            route = (record.get("routes") or {}).get(record.get("transport")) or ""
            nodes_data.append({
                "id": record["node_id"],
                "name": record["hostname"],
                "ip": route,
                "lan_ip": (record.get("routes") or {}).get("lan"),
                "tailscale_ip": (record.get("routes") or {}).get("tailscale"),
                "transport": record.get("transport"),
                "online": bool(t and t.get("online")),
                "agent_online": record.get("agent_online", False),
                "ping_ms": record.get("rtt_ms") or (t or {}).get("ping_ms") or 0,
                "loaded_models": (t or {}).get("loaded_models", []),
                "lm_port": record.get("lm_port"),
                "paired": True,
                "routes": record.get("routes") or {},
                "os": record.get("os", ""),
            })
            for gpu in record.get("gpus", []):
                m = ((t or {}).get("gpus") or {}).get(gpu["id"])
                if not m:
                    continue
                total_gb = m["memory_total_gb"]
                used_pct = (m["memory_used_gb"] / total_gb * 100) if total_gb > 0 else 0
                gpus_data.append({
                    "name": gpu["name"],
                    "node": record["hostname"],
                    "node_id": record["node_id"],
                    "gpu_id": gpu["id"],
                    "temperature_c": m["temperature_c"],
                    "power_watts": m["power_watts"],
                    "memory_used_gb": m["memory_used_gb"],
                    "memory_total_gb": total_gb,
                    "memory_free_gb": m["memory_free_gb"],
                    "memory_used_pct": used_pct,
                    "memory_free_pct": 100 - used_pct,
                    "utilization_pct": m["utilization_pct"],
                    "loaded_models": (t or {}).get("loaded_models", []),
                    "mutex_active": False,
                })

    # ASGI callable interface - allows direct uvicorn usage
    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)


# Global dashboard instance for router integration
_dashboard_instance: Optional[CommandDeckDashboard] = None


def get_dashboard() -> Optional[CommandDeckDashboard]:
    """Get the global dashboard instance."""
    return _dashboard_instance


def set_dashboard(dashboard: CommandDeckDashboard):
    """Set the global dashboard instance."""
    global _dashboard_instance
    _dashboard_instance = dashboard


# Module-level app for direct uvicorn import
# Usage: uvicorn command_deck:app --port 8081
app = FastAPI(title="AI Swarm Command Deck")


async def run_web_dashboard(port: int = 8081, router: Optional[Router] = None):
    """Run the web dashboard (entry point for CLI)."""
    dashboard = CommandDeckDashboard(port)
    set_dashboard(dashboard)
    
    # Mount the dashboard's app routes onto the module-level app
    app.router.routes = dashboard.app.router.routes
    app.router.routes.extend(dashboard.app.router.routes)
    
    await dashboard.start(router)


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
    asyncio.run(run_web_dashboard(port))