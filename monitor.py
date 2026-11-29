"""Live Mesh Telemetry HUD - Terminal UI and Web Dashboard (Command Deck)."""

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


# Web Dashboard - delegates to Command Deck
try:
    from command_deck import CommandDeckDashboard, run_web_dashboard as _run_web_dashboard
    WebDashboard = CommandDeckDashboard
    run_web = _run_web_dashboard
except ImportError:
    WebDashboard = None
    async def run_web(port: int = 8081, router: Router | None = None):
        raise RuntimeError("Web dashboard requires fastapi, uvicorn, and command_deck module")


async def run_tui(router: Router | None = None):
    """Run terminal UI."""
    hud = TelemetryHUD()
    await hud.start(router)


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "tui"
    if mode == "web":
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 8081
        asyncio.run(run_web(port))
    else:
        asyncio.run(run_tui())