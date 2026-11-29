"""Live Mesh Telemetry HUD - Terminal UI and Web Dashboard."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress import Progress, BarColumn, TextColumn
from rich.tree import Tree

from config import get_config, NodeConfig, GPUConfig
from router import Router, RoutingDecision
from telemetry import TelemetryAggregator, NodeMetrics, GPUMetrics, get_telemetry

logger = logging.getLogger(__name__)


@dataclass
class RoutingEvent:
    timestamp: float
    model: str
    node_id: str
    gpu_id: str
    reason: str
    fallback: bool
    latency_ms: float
    tokens: int


class TelemetryHUD:
    """Rich-based terminal UI for live mesh monitoring."""

    def __init__(self):
        self.config = get_config()
        self.console = Console()
        self.telemetry: TelemetryAggregator | None = None
        self.router: Router | None = None
        self._routing_events: list[RoutingEvent] = []
        self._max_events = 50
        self._running = False
        self._layout = self._create_layout()

    def _create_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=8),
        )
        layout["body"].split_row(
            Layout(name="nodes", ratio=2),
            Layout(name="gpus", ratio=2),
            Layout(name="routing", ratio=1),
        )
        layout["footer"].split_row(
            Layout(name="events"),
            Layout(name="stats"),
        )
        return layout

    async def start(self, router: Router | None = None):
        self.telemetry = await get_telemetry()
        self.router = router
        self._running = True

        with Live(self._layout, console=self.console, refresh_per_second=2, screen=True) as live:
            self._live = live
            while self._running:
                self._update_display()
                await asyncio.sleep(0.5)

    def stop(self):
        self._running = False

    def _update_display(self):
        self._layout["header"].update(self._render_header())
        self._layout["nodes"].update(self._render_nodes())
        self._layout["gpus"].update(self._render_gpus())
        self._layout["routing"].update(self._render_routing())
        self._layout["events"].update(self._render_events())
        self._layout["stats"].update(self._render_stats())

    def _render_header(self) -> Panel:
        config = self.config
        nodes_online = sum(1 for n in config.nodes if (self.telemetry.get_metrics(n.id) or type('', (), {'online': False})()).online)
        total_nodes = len(config.nodes)

        title = Text()
        title.append("🔮 AI SWARM MESH HUD ", style="bold cyan")
        title.append(f"| Nodes: {nodes_online}/{total_nodes} online ", style="green" if nodes_online == total_nodes else "yellow")
        title.append(f"| {datetime.now().strftime('%H:%M:%S')}", style="dim")

        return Panel(title, border_style="cyan")

    def _render_nodes(self) -> Panel:
        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("Node", style="cyan", width=20)
        table.add_column("IP", width=15)
        table.add_column("Status", width=10)
        table.add_column("Ping", width=8)
        table.add_column("Models", width=25)
        table.add_column("Active Req", width=10)
        table.add_column("Queue", width=8)

        for node in self.config.nodes:
            metrics = self.telemetry.get_metrics(node.id) if self.telemetry else None

            if metrics and metrics.online:
                status = "🟢 ONLINE"
                ping = f"{metrics.ping_ms:.0f}ms"
                models = ", ".join(metrics.loaded_models[:3])
                if len(metrics.loaded_models) > 3:
                    models += f" +{len(metrics.loaded_models)-3}"
                active = str(metrics.active_requests)
                queue = str(metrics.queue_depth)
            else:
                status = "🔴 OFFLINE"
                ping = "N/A"
                models = "—"
                active = "—"
                queue = "—"

            table.add_row(node.name, node.tailscale_ip, status, ping, models, active, queue)

        return Panel(table, title="📡 Mesh Nodes", border_style="blue")

    def _render_gpus(self) -> Panel:
        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("GPU", style="cyan", width=18)
        table.add_column("Node", width=14)
        table.add_column("Temp", width=8)
        table.add_column("Power", width=8)
        table.add_column("VRAM Used", width=12)
        table.add_column("VRAM Free", width=12)
        table.add_column("Util%", width=8)
        table.add_column("Models", width=20)

        for node in self.config.nodes:
            metrics = self.telemetry.get_metrics(node.id) if self.telemetry else None
            if not metrics:
                continue

            for gpu in node.gpus:
                gpu_metrics = metrics.gpus.get(gpu.id)
                if not gpu_metrics:
                    continue

                # Color coding
                temp_str = f"{gpu_metrics.temperature_c:.0f}°C"
                if gpu_metrics.temperature_c > 80:
                    temp_str = f"[red]{temp_str}[/red]"
                elif gpu_metrics.temperature_c > 70:
                    temp_str = f"[yellow]{temp_str}[/yellow]"

                vram_used = f"{gpu_metrics.memory_used_gb:.1f}GB"
                vram_free = f"{gpu_metrics.memory_free_gb:.1f}GB"
                util = f"{gpu_metrics.utilization_pct:.0f}%"
                models = ", ".join(gpu_metrics.loaded_models[:2])
                if len(gpu_metrics.loaded_models) > 2:
                    models += f" +{len(gpu_metrics.loaded_models)-2}"

                table.add_row(
                    gpu.name,
                    node.name,
                    temp_str,
                    f"{gpu_metrics.power_watts:.0f}W",
                    vram_used,
                    vram_free,
                    util,
                    models or "—",
                )

        return Panel(table, title="🎮 GPU Metrics", border_style="green")

    def _render_routing(self) -> Panel:
        if not self.router:
            return Panel("Router not connected", title="🔀 Routing", border_style="yellow")

        stats = self.router.get_stats()
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Model", style="cyan", width=22)
        table.add_column("Node", width=12)
        table.add_column("GPU", width=12)
        table.add_column("Status", width=10)
        table.add_column("Reqs", width=6)
        table.add_column("Tokens", width=8)
        table.add_column("Free VRAM", width=10)
        table.add_column("Temp", width=8)

        for model, instances in stats.get("loaded_models", {}).items():
            for inst in instances:
                status = inst["status"]
                status_style = "green" if status == "loaded" else "red"
                table.add_row(
                    model[:20],
                    inst["node"],
                    inst["gpu"],
                    f"[{status_style}]{status}[/{status_style}]",
                    str(inst["requests"]),
                    str(inst["tokens"]),
                    f"{inst['free_vram_gb']:.1f}GB",
                    f"{inst['temp_c']:.0f}°C",
                )

        return Panel(table, title="🔀 Model Routing", border_style="yellow")

    def _render_events(self) -> Panel:
        if not self._routing_events:
            return Panel("No routing events yet", title="📜 Recent Events", border_style="dim")

        table = Table(show_header=True, header_style="bold dim")
        table.add_column("Time", width=8)
        table.add_column("Model", width=18)
        table.add_column("Node→GPU", width=16)
        table.add_column("Latency", width=10)
        table.add_column("Tokens", width=8)
        table.add_column("Type", width=10)

        for event in self._routing_events[-20:]:
            time_str = datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S")
            node_gpu = f"{event.node_id}→{event.gpu_id}"
            event_type = "FALLBACK" if event.fallback else "NORMAL"
            type_style = "red" if event.fallback else "green"

            table.add_row(
                time_str,
                event.model[:16],
                node_gpu,
                f"{event.latency_ms:.0f}ms",
                str(event.tokens),
                f"[{type_style}]{event_type}[/{type_style}]",
            )

        return Panel(table, title="📜 Routing Events", border_style="dim")

    def _render_stats(self) -> Panel:
        if not self.router:
            return Panel("Router not connected", title="📊 Router Stats", border_style="dim")

        stats = self.router.get_stats()
        lines = [
            f"Total Requests: {stats['total_requests']}",
            f"Successful: {stats['successful_requests']}  Failed: {stats['failed_requests']}",
            f"Fallbacks: {stats['fallbacks']}  Prewarms: {stats['prewarms']}",
        ]

        # Per-model stats
        for model, mstats in stats.get("by_model", {}).items():
            avg_lat = mstats.get("latency_ms", 0)
            lines.append(f"  {model}: {mstats['requests']} reqs, {mstats['tokens']} tokens, {avg_lat:.0f}ms avg")

        return Panel("\n".join(lines), title="📊 Router Stats", border_style="magenta")

    def record_routing_event(self, decision: RoutingDecision, latency_ms: float, tokens: int):
        event = RoutingEvent(
            timestamp=time.time(),
            model=decision.model,
            node_id=decision.node_id,
            gpu_id=decision.gpu_id,
            reason=decision.reason,
            fallback=decision.fallback,
            latency_ms=latency_ms,
            tokens=tokens,
        )
        self._routing_events.append(event)
        if len(self._routing_events) > self._max_events:
            self._routing_events.pop(0)


# Web Dashboard (FastAPI + WebSocket)
try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn

    WEB_DASHBOARD_HTML = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Swarm Mesh Dashboard</title>
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body { font-family: 'JetBrains Mono', monospace; background: #0d1117; color: #c9d1d9; }
            .header { background: #161b22; border-bottom: 1px solid #30363d; padding: 1rem; display: flex; justify-content: space-between; }
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 1rem; padding: 1rem; }
            .card { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 1rem; }
            .card h3 { color: #58a6ff; margin-bottom: 0.5rem; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05em; }
            table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
            th { text-align: left; color: #8b949e; padding: 0.5rem; border-bottom: 1px solid #30363d; }
            td { padding: 0.5rem; border-bottom: 1px solid #21262d; }
            .online { color: #3fb950; } .offline { color: #f85149; }
            .warn { color: #d29922; } .hot { color: #f85149; }
            .bar { height: 6px; background: #21262d; border-radius: 3px; overflow: hidden; }
            .bar-fill { height: 100%; background: linear-gradient(90deg, #3fb950, #d29922, #f85149); }
            .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.5rem; }
            .status-dot.online { background: #3fb950; }
            .status-dot.offline { background: #f85149; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🔮 AI Swarm Mesh Dashboard</h1>
            <div id="status">Connecting...</div>
        </div>
        <div class="grid" id="grid"></div>
        <script>
            const ws = new WebSocket(`ws://${location.host}/ws`);
            ws.onmessage = (e) => {
                const data = JSON.parse(e.data);
                document.getElementById('status').textContent = `Last update: ${new Date().toLocaleTimeString()} | Nodes: ${data.nodes_online}/${data.nodes_total}`;
                render(data);
            };
            function render(data) {
                const grid = document.getElementById('grid');
                grid.innerHTML = `
                    <div class="card">
                        <h3>Mesh Nodes</h3>
                        <table><tr><th>Node</th><th>IP</th><th>Status</th><th>Ping</th><th>Models</th></tr>
                        ${data.nodes.map(n => `<tr>
                            <td>${n.name}</td><td>${n.ip}</td>
                            <td><span class="status-dot ${n.online ? 'online' : 'offline'}"></span>${n.online ? 'Online' : 'Offline'}</td>
                            <td>${n.ping_ms.toFixed(0)}ms</td><td>${n.models.join(', ') || '—'}</td>
                        </tr>`).join('')}
                        </table>
                    </div>
                    <div class="card">
                        <h3>GPU Metrics</h3>
                        <table><tr><th>GPU</th><th>Node</th><th>Temp</th><th>Power</th><th>VRAM</th><th>Util</th></tr>
                        ${data.gpus.map(g => `<tr>
                            <td>${g.name}</td><td>${g.node}</td>
                            <td class="${g.temp > 80 ? 'hot' : g.temp > 70 ? 'warn' : ''}">${g.temp.toFixed(0)}°C</td>
                            <td>${g.power.toFixed(0)}W</td>
                            <td><div class="bar"><div class="bar-fill" style="width:${(g.used/g.total)*100}%"></div></div> ${g.used.toFixed(1)}/${g.total.toFixed(1)}GB</td>
                            <td>${g.util.toFixed(0)}%</td>
                        </tr>`).join('')}
                        </table>
                    </div>
                    <div class="card">
                        <h3>Model Routing</h3>
                        <table><tr><th>Model</th><th>Node:GPU</th><th>Status</th><th>Reqs</th><th>Tokens</th><th>Free VRAM</th></tr>
                        ${data.routing.map(r => `<tr>
                            <td>${r.model}</td><td>${r.node}:${r.gpu}</td>
                            <td class="${r.status === 'loaded' ? 'online' : 'offline'}">${r.status}</td>
                            <td>${r.requests}</td><td>${r.tokens}</td><td>${r.free_vram.toFixed(1)}GB</td>
                        </tr>`).join('')}
                        </table>
                    </div>
                `;
            }
        </script>
    </body>
    </html>
    """

    class WebDashboard:
        def __init__(self, port: int = 8081):
            self.port = port
            self.app = FastAPI(title="AI Swarm Dashboard")
            self.telemetry: TelemetryAggregator | None = None
            self.router: Router | None = None
            self._clients: set[WebSocket] = set()
            self._setup_routes()

        def _setup_routes(self):
            @self.app.get("/")
            async def root():
                return HTMLResponse(WEB_DASHBOARD_HTML)

            @self.app.websocket("/ws")
            async def websocket_endpoint(ws: WebSocket):
                await ws.accept()
                self._clients.add(ws)
                try:
                    while True:
                        await ws.receive_text()
                except WebSocketDisconnect:
                    self._clients.discard(ws)

        async def start(self, router: Router | None = None):
            self.telemetry = await get_telemetry()
            self.router = router
            # Start broadcast task
            asyncio.create_task(self._broadcast_loop())
            config = uvicorn.Config(self.app, host="0.0.0.0", port=self.port, log_level="warning")
            server = uvicorn.Server(config)
            await server.serve()

        async def _broadcast_loop(self):
            while True:
                await asyncio.sleep(2)
                if not self._clients:
                    continue
                data = self._collect_dashboard_data()
                for ws in list(self._clients):
                    try:
                        await ws.send_json(data)
                    except Exception:
                        self._clients.discard(ws)

        def _collect_dashboard_data(self) -> dict:
            config = get_config()
            nodes_data = []
            gpus_data = []
            routing_data = []

            for node in config.nodes:
                metrics = self.telemetry.get_metrics(node.id) if self.telemetry else None
                nodes_data.append({
                    "name": node.name,
                    "ip": node.tailscale_ip,
                    "online": metrics.online if metrics else False,
                    "ping_ms": metrics.ping_ms if metrics else 0,
                    "models": metrics.loaded_models if metrics else [],
                })
                if metrics:
                    for gpu in node.gpus:
                        gm = metrics.gpus.get(gpu.id)
                        if gm:
                            gpus_data.append({
                                "name": gpu.name,
                                "node": node.name,
                                "temp": gm.temperature_c,
                                "power": gm.power_watts,
                                "used": gm.memory_used_gb,
                                "total": gm.memory_total_mb / 1024,
                                "util": gm.utilization_pct,
                            })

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
                            "free_vram": inst["free_vram_gb"],
                        })

            nodes_online = sum(1 for n in nodes_data if n["online"])
            return {
                "nodes": nodes_data,
                "gpus": gpus_data,
                "routing": routing_data,
                "nodes_online": nodes_online,
                "nodes_total": len(config.nodes),
            }

except ImportError:
    WebDashboard = None


async def run_tui(router: Router | None = None):
    """Run terminal UI."""
    hud = TelemetryHUD()
    await hud.start(router)


async def run_web(port: int = 8081, router: Router | None = None):
    """Run web dashboard."""
    if WebDashboard is None:
        raise RuntimeError("Web dashboard requires fastapi and uvicorn: pip install fastapi uvicorn")
    dashboard = WebDashboard(port)
    await dashboard.start(router)


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "tui"
    if mode == "web":
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 8081
        asyncio.run(run_web(port))
    else:
        asyncio.run(run_tui())