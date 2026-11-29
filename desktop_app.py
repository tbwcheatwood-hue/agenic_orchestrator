#!/usr/bin/env python3
"""
AI Swarm Engine - Native Ubuntu Desktop Application
Wraps the backend server in a native GTK window using pywebview.
"""

import os
import sys
import json
import time
import signal
import threading
import subprocess
import socket
import webbrowser
from pathlib import Path
from typing import Optional, Dict, Any, List
from http.server import HTTPServer, SimpleHTTPRequestHandler
from contextlib import closing

# Lazy GI availability check
_GI_AVAILABLE = None
_GI_MODULES = None

def _check_gi_available() -> bool:
    """Check if GI (GTK) is available, with lazy import."""
    global _GI_AVAILABLE, _GI_MODULES
    if _GI_AVAILABLE is not None:
        return _GI_AVAILABLE
    try:
        import gi
        gi.require_version('Gtk', '3.0')
        gi.require_version('WebKit2', '4.1')
        gi.require_version('Notify', '0.7')
        from gi.repository import Gtk, GLib, Gio, Notify, WebKit2
        _GI_MODULES = (Gtk, GLib, Gio, Notify, WebKit2)
        _GI_AVAILABLE = True
    except ImportError:
        _GI_AVAILABLE = False
        _GI_MODULES = None
    return _GI_AVAILABLE

def _get_gi_modules():
    """Get GI modules, initializing if needed."""
    if _GI_MODULES is None:
        _check_gi_available()
    return _GI_MODULES

try:
    import webview
    WEBVIEW_AVAILABLE = True
except ImportError:
    WEBVIEW_AVAILABLE = False

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

# Import backend modules
from router import app as router_app
from swarm import SwarmEngine
from monitor import TelemetryHUD, run_tui, run_web
from telemetry import TelemetryAggregator
from shared_state import SharedState
from config import get_config, Config
from mcp_server import app as mcp_app
from telemetry_agent import app as telemetry_app

import uvicorn
import asyncio


class BackendServer:
    """Manages the backend FastAPI server in a background thread."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self.port = port
        self.server: Optional[uvicorn.Server] = None
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._ready = threading.Event()
        self._actual_port = None

    def find_free_port(self) -> int:
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.bind((self.host, 0))
            return s.getsockname()[1]

    def start(self):
        """Start the backend server in a background thread."""
        if self.port == 0:
            self.port = self.find_free_port()

        def run_server():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)

            config = uvicorn.Config(
                router_app,
                host=self.host,
                port=self.port,
                log_level="warning",
                loop="asyncio",
            )
            self.server = uvicorn.Server(config)
            self._actual_port = self.port
            self._ready.set()
            self.loop.run_until_complete(self.server.serve())

        self.thread = threading.Thread(target=run_server, daemon=True)
        self.thread.start()
        self._ready.wait(timeout=10)

        # Wait for health endpoint
        for _ in range(50):
            try:
                import urllib.request
                urllib.request.urlopen(f"http://{self.host}:{self.port}/health", timeout=1)
                return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("Backend server failed to start")

    def stop(self):
        """Stop the backend server."""
        if self.server:
            self.loop.call_soon_threadsafe(lambda: setattr(self.server, 'should_exit', True))
        if self.thread:
            self.thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}"


class JSAPI:
    """JavaScript API bridge for native OS actions."""

    def __init__(self, backend: BackendServer):
        self.backend = backend
        self.window = None
        self._gtk_window = None
        self._native_dialogs = None

    def set_window(self, window):
        self.window = window
        # Extract GTK window reference to avoid pywebview introspection issues
        if window and hasattr(window, 'gtk_window'):
            self._gtk_window = window.gtk_window

    def _get_native_dialogs(self):
        """Lazily import native_dialogs to avoid pywebview introspection issues."""
        if self._native_dialogs is None:
            import importlib
            self._native_dialogs = importlib.import_module('native_dialogs')
        return self._native_dialogs

    # --- File/Folder Dialogs ---
    def pick_folder(self, title: str = "Select folder") -> Optional[str]:
        """Native folder picker dialog."""
        native_dialogs = self._get_native_dialogs()
        return native_dialogs.pick_folder(title, self._gtk_window)

    def save_file(self, title: str, suggested_name: str, content: str) -> bool:
        """Native file save dialog."""
        native_dialogs = self._get_native_dialogs()
        return native_dialogs.save_file(title, suggested_name, content, self._gtk_window)

    # --- Notifications ---
    def notify(self, title: str, body: str, urgency: str = "normal") -> bool:
        """Send desktop notification via libnotify."""
        native_dialogs = self._get_native_dialogs()
        return native_dialogs.notify(title, body, urgency)

    # --- Backend API Proxies ---
    def api_get(self, path: str) -> Dict[str, Any]:
        """Proxy GET request to backend."""
        import urllib.request
        try:
            with urllib.request.urlopen(f"{self.backend.base_url}{path}", timeout=10) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            return {"error": str(e)}

    def api_post(self, path: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Proxy POST request to backend."""
        import urllib.request
        try:
            req = urllib.request.Request(
                f"{self.backend.base_url}{path}",
                data=json.dumps(data).encode(),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            return {"error": str(e)}

    # --- System Info ---
    def get_system_info(self) -> Dict[str, Any]:
        """Get hardware/system info."""
        import psutil
        import platform
        try:
            # GPU info via nvidia-smi
            gpus = []
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3
                )
                for line in result.stdout.strip().split('\n'):
                    if line:
                        parts = [p.strip() for p in line.split(',')]
                        gpus.append({
                            "index": int(parts[0]),
                            "name": parts[1],
                            "memory_total_mb": int(parts[2]),
                            "memory_free_mb": int(parts[3]),
                            "memory_used_mb": int(parts[4]),
                            "utilization_pct": float(parts[5]),
                            "temperature_c": float(parts[6]),
                            "power_watts": float(parts[7])
                        })
            except Exception:
                pass

            return {
                "platform": platform.platform(),
                "cpu_count": psutil.cpu_count(),
                "cpu_percent": psutil.cpu_percent(interval=0.1),
                "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
                "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 1),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_usage": {p.mountpoint: round(psutil.disk_usage(p.mountpoint).free / (1024**3), 1)
                               for p in psutil.disk_partitions() if p.fstype},
                "gpus": gpus,
                "backend_url": self.backend.base_url
            }
        except Exception as e:
            return {"error": str(e)}

    # --- Health Check ---
    def check_setup(self) -> Dict[str, Any]:
        """Check if LM Studio is running and models are available."""
        try:
            # Check LM Studio
            lm_studio_ok = False
            models = []
            try:
                resp = self.api_get("/v1/models")
                if "data" in resp:
                    models = [m.get("id", "") for m in resp["data"]]
                    lm_studio_ok = True
            except Exception:
                pass
            
            # Check router
            router_ok = False
            try:
                resp = self.api_get("/health")
                router_ok = resp.get("status") == "healthy"
            except Exception:
                pass
            
            return {
                "lm_studio": {"ok": lm_studio_ok, "models": models, "url": "http://127.0.0.1:1234/v1"},
                "router": {"ok": router_ok, "url": self.backend.base_url},
                "overall_ok": lm_studio_ok and router_ok and len(models) > 0,
                "errors": [] if (lm_studio_ok and router_ok and len(models) > 0) else [
                    "LM Studio not reachable on :1234" if not lm_studio_ok else None,
                    "Router not reachable" if not router_ok else None,
                    "No models loaded in LM Studio" if not models else None,
                ]
            }
        except Exception as e:
            return {"error": str(e)}

    # --- Model Management ---
    def list_models(self) -> Dict[str, Any]:
        return self.api_get("/v1/models")

    def pull_model(self, model_name: str) -> Dict[str, Any]:
        """Trigger model download via LM Studio CLI."""
        try:
            result = subprocess.run(
                ["lms", "get", model_name],
                capture_output=True, text=True, timeout=300
            )
            return {"success": result.returncode == 0, "output": result.stdout, "error": result.stderr}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def delete_model(self, model_name: str) -> Dict[str, Any]:
        try:
            result = subprocess.run(
                ["lms", "remove", model_name],
                capture_output=True, text=True, timeout=30
            )
            return {"success": result.returncode == 0, "output": result.stdout}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # --- Swarm Operations ---
    def list_swarms(self) -> Dict[str, Any]:
        engine = SwarmEngine()
        engine._load_swarms_sync()
        return {
            "swarms": [
                {"name": s.name, "type": s.type.value, "description": s.description, "nodes": len(s.nodes)}
                for s in engine._swarms.values()
            ]
        }

    def run_swarm(self, swarm_name: str, prompt: str) -> Dict[str, Any]:
        """Run a swarm asynchronously."""
        try:
            from swarm import SwarmEngine
            import asyncio
            
            async def _run():
                engine = SwarmEngine()
                result = await engine.run_swarm(swarm_name, prompt)
                return {"status": "completed", "result": result}
            
            # Run in thread pool since pywebview calls are sync
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, _run())
                return future.result()
        except Exception as e:
            return {"error": str(e), "status": "failed"}

    # --- Window Controls ---
    def minimize_window(self):
        if self.window:
            self.window.minimize()

    def maximize_window(self):
        if self.window:
            self.window.toggle_fullscreen()

    def close_window(self):
        if self.window:
            self.window.destroy()


def create_frontend_html() -> str:
    """Generate the complete frontend HTML with embedded CSS/JS."""
    return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Swarm Engine</title>
    <style>
        :root {
            --bg-deep: #0D0F12;
            --bg-panel: #16191F;
            --bg-panel-hover: #1C232B;
            --border: #2A333F;
            --border-focus: #B48EAD;
            --text-primary: #E8ECEF;
            --text-secondary: #8B949E;
            --text-muted: #5C6A7A;
            --accent-lavender: #B48EAD;
            --accent-lavender-dim: #8A6B80;
            --status-ok: #8FBC8F;
            --status-warn: #D29922;
            --status-error: #F85149;
            --status-copper: #C87533;
            --font-mono: 'JetBrains Mono', 'Fira Code', 'Monospace';
            --font-sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', Ubuntu, sans-serif;
            --radius: 6px;
            --shadow: 0 4px 12px rgba(0,0,0,0.4);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        html, body { height: 100%; overflow: hidden; }

        body {
            font-family: var(--font-sans);
            background: var(--bg-deep);
            color: var(--text-primary);
            font-size: 13px;
            line-height: 1.5;
        }

        /* Top Telemetry Bar */
        .telemetry-bar {
            display: flex;
            align-items: center;
            gap: 16px;
            height: 44px;
            padding: 0 16px;
            background: var(--bg-panel);
            border-bottom: 1px solid var(--border);
            position: relative;
            z-index: 100;
        }
        .telemetry-group {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 0 12px;
            border-right: 1px solid var(--border);
        }
        .telemetry-group:last-child { border-right: none; }
        .telemetry-label { font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }
        .telemetry-value { font-family: var(--font-mono); font-size: 13px; font-weight: 600; }
        .telemetry-value.ok { color: var(--status-ok); }
        .telemetry-value.warn { color: var(--status-warn); }
        .telemetry-value.error { color: var(--status-error); }
        .telemetry-value.copper { color: var(--status-copper); }
        .gpu-card {
            display: flex;
            flex-direction: column;
            min-width: 140px;
            padding: 4px 8px;
            background: rgba(180, 142, 173, 0.08);
            border-radius: var(--radius);
            border: 1px solid rgba(180, 142, 173, 0.2);
        }
        .gpu-header { display: flex; justify-content: space-between; font-size: 10px; color: var(--text-muted); }
        .gpu-name { font-weight: 600; color: var(--accent-lavender); }
        .gpu-bars { display: flex; flex-direction: column; gap: 3px; margin-top: 4px; }
        .gpu-bar-row { display: flex; align-items: center; gap: 6px; font-size: 10px; }
        .gpu-bar-label { width: 50px; color: var(--text-muted); }
        .gpu-bar-track { flex: 1; height: 6px; background: var(--bg-deep); border-radius: 3px; overflow: hidden; }
        .gpu-bar-fill { height: 100%; border-radius: 3px; transition: width 0.3s ease; }
        .gpu-bar-fill.vram { background: linear-gradient(90deg, var(--status-ok), var(--status-warn), var(--status-error)); }
        .gpu-bar-fill.util { background: var(--accent-lavender); }
        .gpu-bar-fill.temp { background: linear-gradient(90deg, var(--status-ok), var(--status-warn), var(--status-error)); }
        .gpu-bar-fill.power { background: var(--status-copper); }
        .gpu-bar-value { width: 45px; text-align: right; font-family: var(--font-mono); font-size: 10px; }

        /* Main Layout */
        .app-container { display: flex; height: calc(100vh - 44px); }
        .nav-rail {
            width: 64px;
            background: var(--bg-panel);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 12px 0;
            gap: 8px;
        }
        .nav-btn {
            width: 44px; height: 44px;
            border: none; background: transparent;
            border-radius: var(--radius);
            display: flex; align-items: center; justify-content: center;
            cursor: pointer; color: var(--text-secondary);
            transition: all 0.15s ease;
        }
        .nav-btn:hover { background: var(--bg-panel-hover); color: var(--text-primary); }
        .nav-btn.active { background: rgba(180, 142, 173, 0.15); color: var(--accent-lavender); border: 1px solid var(--accent-lavender); }
        .nav-btn svg { width: 22px; height: 22px; }

        .content-area { flex: 1; overflow: auto; padding: 24px; }
        .view { display: none; animation: fadeIn 0.15s ease; }
        .view.active { display: block; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }

        /* Panels & Cards */
        .panel { background: var(--bg-panel); border: 1px solid var(--border); border-radius: var(--radius); margin-bottom: 16px; overflow: hidden; }
        .panel-header { padding: 16px 20px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; }
        .panel-title { font-size: 14px; font-weight: 600; }
        .panel-body { padding: 20px; }

        /* Tables */
        table { width: 100%; border-collapse: collapse; font-size: 12px; }
        th { text-align: left; padding: 10px 12px; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; font-size: 10px; border-bottom: 1px solid var(--border); background: var(--bg-deep); }
        td { padding: 10px 12px; border-bottom: 1px solid var(--border); }
        tr:last-child td { border-bottom: none; }
        tr:hover td { background: var(--bg-panel-hover); }
        .badge { display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; border-radius: 999px; font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.3px; }
        .badge.ok { background: rgba(143, 188, 143, 0.15); color: var(--status-ok); border: 1px solid rgba(143, 188, 143, 0.3); }
        .badge.warn { background: rgba(210, 153, 34, 0.15); color: var(--status-warn); border: 1px solid rgba(210, 153, 34, 0.3); }
        .badge.error { background: rgba(248, 81, 73, 0.15); color: var(--status-error); border: 1px solid rgba(248, 81, 73, 0.3); }
        .badge.copper { background: rgba(200, 117, 51, 0.15); color: var(--status-copper); border: 1px solid rgba(200, 117, 51, 0.3); }
        .badge.info { background: rgba(180, 142, 173, 0.15); color: var(--accent-lavender); border: 1px solid rgba(180, 142, 173, 0.3); }

        /* Buttons */
        .btn { display: inline-flex; align-items: center; gap: 6px; padding: 8px 16px; border: 1px solid var(--border); background: var(--bg-deep); color: var(--text-primary); border-radius: var(--radius); font-size: 12px; font-weight: 500; cursor: pointer; transition: all 0.1s; }
        .btn:hover { border-color: var(--accent-lavender); background: var(--bg-panel-hover); }
        .btn:active { transform: scale(0.98); }
        .btn.primary { background: var(--accent-lavender); border-color: var(--accent-lavender); color: var(--bg-deep); }
        .btn.primary:hover { background: var(--accent-lavender-dim); }
        .btn.danger { border-color: var(--status-error); color: var(--status-error); }
        .btn.danger:hover { background: rgba(248, 81, 73, 0.1); }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }

        /* Forms */
        .form-group { margin-bottom: 16px; }
        .form-label { display: block; margin-bottom: 6px; font-size: 12px; font-weight: 500; color: var(--text-secondary); }
        .form-input { width: 100%; padding: 10px 12px; border: 1px solid var(--border); background: var(--bg-deep); color: var(--text-primary); border-radius: var(--radius); font-family: var(--font-mono); font-size: 12px; transition: border-color 0.1s; }
        .form-input:focus { outline: none; border-color: var(--accent-lavender); box-shadow: 0 0 0 3px rgba(180, 142, 173, 0.15); }
        .form-select { appearance: none; background-image: url("data:image/svg+xml,%3csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 20 20'%3e%3cpath stroke='%238B949E' stroke-linecap='round' stroke-linejoin='round' stroke-width='1.5' d='M6 8l4 4 4-4'/%3e%3c/svg%3e"); background-position: right 10px center; background-repeat: no-repeat; background-size: 16px; padding-right: 36px; }

        /* Progress */
        .progress-track { height: 6px; background: var(--bg-deep); border-radius: 3px; overflow: hidden; }
        .progress-fill { height: 100%; background: var(--accent-lavender); border-radius: 3px; transition: width 0.3s ease; }
        .progress-text { display: flex; justify-content: space-between; margin-bottom: 6px; font-size: 11px; color: var(--text-secondary); }

        /* Search/Filter */
        .search-box { position: relative; max-width: 320px; }
        .search-box input { padding-left: 36px; }
        .search-box svg { position: absolute; left: 12px; top: 50%; transform: translateY(-50%); width: 16px; height: 16px; color: var(--text-muted); pointer-events: none; }

        /* Empty State */
        .empty-state { text-align: center; padding: 48px 24px; color: var(--text-muted); }
        .empty-state svg { width: 64px; height: 64px; margin-bottom: 16px; opacity: 0.5; }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: var(--bg-deep); }
        ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; border: 2px solid var(--bg-deep); }
        ::-webkit-scrollbar-thumb:hover { background: var(--accent-lavender); }

        /* Modal */
        .modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.7); display: none; align-items: center; justify-content: center; z-index: 1000; padding: 24px; }
        .modal-overlay.active { display: flex; }
        .modal { background: var(--bg-panel); border: 1px solid var(--border); border-radius: var(--radius); max-width: 560px; width: 100%; max-height: 80vh; overflow: auto; box-shadow: var(--shadow); }
        .modal-header { padding: 16px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
        .modal-title { font-size: 14px; font-weight: 600; }
        .modal-close { background: none; border: none; color: var(--text-muted); cursor: pointer; padding: 4px; }
        .modal-close:hover { color: var(--text-primary); }
        .modal-body { padding: 20px; }
        .modal-footer { padding: 16px 20px; border-top: 1px solid var(--border); display: flex; justify-content: flex-end; gap: 8px; }

        /* Chart Canvas */
        .chart-container { height: 200px; position: relative; }
    </style>
</head>
<body>
    <!-- Top Telemetry Bar -->
    <div class="telemetry-bar" id="telemetryBar">
        <div class="telemetry-group">
            <span class="telemetry-label">CPU</span>
            <span class="telemetry-value" id="cpuValue">--%</span>
        </div>
        <div class="telemetry-group">
            <span class="telemetry-label">RAM</span>
            <span class="telemetry-value" id="ramValue">--%</span>
        </div>
        <div id="gpuContainer"></div>
        <div class="telemetry-group" style="margin-left: auto;">
            <span class="telemetry-label">Backend</span>
            <span class="telemetry-value ok" id="backendStatus">●</span>
        </div>
    </div>

    <!-- Main Layout -->
    <div class="app-container">
        <!-- Navigation Rail -->
        <nav class="nav-rail" role="navigation" aria-label="Main navigation">
            <button class="nav-btn active" data-view="hardware" title="Hardware & Diagnostics">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/></svg>
            </button>
            <button class="nav-btn" data-view="models" title="Model Discovery & Manager">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 22 8.5 22 15.5 12 22 2 15.5 2 8.5 12 2"/><path d="M12 22v-10M2 8.5l10 7"/></svg>
            </button>
            <button class="nav-btn" data-view="compatibility" title="Compatibility & Recommendations">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>
            </button>
            <button class="nav-btn" data-view="benchmark" title="Benchmark Runner & Queue">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/></svg>
            </button>
            <button class="nav-btn" data-view="optimization" title="Optimization Lab">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            </button>
            <button class="nav-btn" data-view="leaderboard" title="Leaderboards & History">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 6L9 17l-5-5"/></svg>
            </button>
        </nav>

        <!-- Content Area -->
        <main class="content-area" id="contentArea">
            <!-- View: Hardware & Diagnostics -->
            <section class="view active" id="view-hardware">
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">System Overview</h2></div>
                    <div class="panel-body">
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px;">
                            <div class="panel" style="margin: 0;"><div class="panel-body">
                                <div class="telemetry-label">Platform</div>
                                <div class="telemetry-value" id="sysPlatform">--</div>
                            </div></div>
                            <div class="panel" style="margin: 0;"><div class="panel-body">
                                <div class="telemetry-label">CPU Cores</div>
                                <div class="telemetry-value" id="sysCpuCores">--</div>
                            </div></div>
                            <div class="panel" style="margin: 0;"><div class="panel-body">
                                <div class="telemetry-label">CPU Usage</div>
                                <div class="telemetry-value" id="sysCpuUsage">--%</div>
                            </div></div>
                            <div class="panel" style="margin: 0;"><div class="panel-body">
                                <div class="telemetry-label">System RAM</div>
                                <div class="telemetry-value" id="sysRam">-- / -- GB</div>
                            </div></div>
                            <div class="panel" style="margin: 0;"><div class="panel-body">
                                <div class="telemetry-label">Disk Free</div>
                                <div class="telemetry-value" id="sysDisk">-- GB</div>
                            </div></div>
                        </div>
                    </div>
                </div>
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">GPU Details</h2></div>
                    <div class="panel-body">
                        <div id="gpuTableContainer" class="empty-state">No GPUs detected</div>
                    </div>
                </div>
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">Backend Services</h2></div>
                    <div class="panel-body">
                        <table>
                            <thead><tr><th>Service</th><th>Status</th><th>Endpoint</th><th>Models</th></tr></thead>
                            <tbody id="servicesTable"></tbody>
                        </table>
                    </div>
                </div>
            </section>

            <!-- View: Model Discovery & Manager -->
            <section class="view" id="view-models">
                <div class="panel">
                    <div class="panel-header">
                        <h2 class="panel-title">Model Discovery</h2>
                        <div style="display: flex; gap: 12px; align-items: center;">
                            <div class="search-box"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg><input type="text" class="form-input" id="modelSearch" placeholder="Search models..."></div>
                            <button class="btn primary" onclick="refreshModels()"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 4v6h-6"/><path d="M1 20v-6h6"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg> Refresh</button>
                            <button class="btn" onclick="pickModelFolder()"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg> Set Model Dir</button>
                        </div>
                    </div>
                    <div class="panel-body">
                        <div id="modelsTableContainer">
                            <table>
                                <thead><tr><th>Name</th><th>Source</th><th>Size</th><th>Quantization</th><th>Status</th><th>Actions</th></tr></thead>
                                <tbody id="modelsTableBody"></tbody>
                            </table>
                        </div>
                    </div>
                </div>
            </section>

            <!-- View: Compatibility & Recommendations -->
            <section class="view" id="view-compatibility">
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">Compatibility & Recommendations</h2></div>
                    <div class="panel-body">
                        <div style="display: grid; grid-template-columns: 300px 1fr; gap: 24px; align-items: start;">
                            <div class="panel" style="margin: 0;">
                                <div class="panel-header"><h3 class="panel-title" style="font-size: 13px;">Priority Selector</h3></div>
                                <div class="panel-body" style="display: flex; flex-direction: column; gap: 12px;">
                                    <label class="form-label">Optimize For</label>
                                    <select class="form-input form-select" id="prioritySelect">
                                        <option value="coding">💻 Coding & Development</option>
                                        <option value="reasoning">🧠 Reasoning & Analysis</option>
                                        <option value="tool-calling">🔧 Tool Calling / Agents</option>
                                        <option value="speed">⚡ Speed / Low Latency</option>
                                        <option value="memory">💾 Memory Efficiency</option>
                                        <option value="balanced">⚖️ Balanced</option>
                                    </select>
                                    <label class="form-label">Max VRAM per GPU</label>
                                    <select class="form-input form-select" id="vramLimit">
                                        <option value="auto">Auto-detect</option>
                                        <option value="4">4 GB</option>
                                        <option value="6">6 GB</option>
                                        <option value="8">8 GB</option>
                                        <option value="12">12 GB</option>
                                        <option value="16">16 GB</option>
                                        <option value="24">24 GB</option>
                                    </select>
                                    <button class="btn primary" onclick="computeRecommendations()">Compute Recommendations</button>
                                </div>
                            </div>
                            <div id="recommendationsContainer" class="empty-state">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7"/></svg>
                                <p>Select a priority and click <strong>Compute Recommendations</strong></p>
                                <p style="font-size: 12px; margin-top: 8px;">The engine will analyze your hardware and rank models by fit.</p>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- View: Benchmark Runner -->
            <section class="view" id="view-benchmark">
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">Benchmark Queue</h2></div>
                    <div class="panel-body">
                        <div style="display: grid; grid-template-columns: 1fr 300px; gap: 24px;">
                            <div>
                                <div class="form-group">
                                    <label class="form-label">Suite</label>
                                    <select class="form-input form-select" id="benchSuite">
                                        <option value="quick">Quick (3 prompts)</option>
                                        <option value="standard">Standard (10 prompts)</option>
                                        <option value="extended">Extended (30 prompts)</option>
                                        <option value="custom">Custom</option>
                                    </select>
                                </div>
                                <div id="modelSelectContainer">
                                    <label class="form-label">Models to Benchmark</label>
                                    <div id="benchModelList" style="display: flex; flex-wrap: wrap; gap: 8px; min-height: 40px;"></div>
                                </div>
                                <div class="form-group">
                                    <label class="form-label">Concurrent Runs</label>
                                    <input type="number" class="form-input" id="benchConcurrency" value="1" min="1" max="4" style="width: 100px;">
                                </div>
                                <div style="display: flex; gap: 12px; margin-top: 16px;">
                                    <button class="btn primary" onclick="startBenchmark()"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Start Queue</button>
                                    <button class="btn" onclick="pauseBenchmark()" disabled><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg> Pause</button>
                                    <button class="btn danger" onclick="cancelBenchmark()" disabled><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg> Cancel</button>
                                </div>
                            </div>
                            <div class="panel" style="margin: 0;">
                                <div class="panel-header"><h3 class="panel-title" style="font-size: 13px;">Live Metrics</h3></div>
                                <div class="panel-body" style="display: flex; flex-direction: column; gap: 16px;">
                                    <div>
                                        <div class="progress-text"><span>Current Prompt</span><span id="benchCurrentPrompt">0 / 0</span></div>
                                        <div class="progress-track"><div class="progress-fill" id="benchProgressOverall" style="width: 0%"></div></div>
                                    </div>
                                    <div>
                                        <div class="progress-text"><span>Queue Progress</span><span id="benchQueueProgress">0%</span></div>
                                        <div class="progress-track"><div class="progress-fill" id="benchProgressQueue" style="width: 0%"></div></div>
                                    </div>
                                    <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;">
                                        <div class="panel" style="margin: 0; padding: 12px; text-align: center;">
                                            <div class="telemetry-label">TTFT</div>
                                            <div class="telemetry-value copper" id="benchTtft">-- ms</div>
                                        </div>
                                        <div class="panel" style="margin: 0; padding: 12px; text-align: center;">
                                            <div class="telemetry-label">Tokens/sec</div>
                                            <div class="telemetry-value ok" id="benchTps">--</div>
                                        </div>
                                        <div class="panel" style="margin: 0; padding: 12px; text-align: center;">
                                            <div class="telemetry-label">VRAM Peak</div>
                                            <div class="telemetry-value" id="benchVram">-- GB</div>
                                        </div>
                                        <div class="panel" style="margin: 0; padding: 12px; text-align: center;">
                                            <div class="telemetry-label">Power</div>
                                            <div class="telemetry-value copper" id="benchPower">-- W</div>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">Benchmark Results</h2></div>
                    <div class="panel-body">
                        <div class="empty-state" id="benchEmptyState">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="3" width="7" height="9"/><rect x="14" y="3" width="7" height="5"/><rect x="3" y="16" width="7" height="5"/><rect x="14" y="16" width="7" height="5"/></svg>
                            <p>No benchmark runs yet. Start a queue to see results.</p>
                        </div>
                        <table id="benchResultsTable" style="display: none;">
                            <thead><tr><th>Model</th><th>Suite</th><th>TTFT (ms)</th><th>Tokens/s</th><th>VRAM Peak</th><th>Status</th><th>Actions</th></tr></thead>
                            <tbody id="benchResultsBody"></tbody>
                        </table>
                    </div>
                </div>
            </section>

            <!-- View: Optimization Lab -->
            <section class="view" id="view-optimization">
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">Optimization Lab</h2></div>
                    <div class="panel-body">
                        <div style="display: grid; grid-template-columns: 300px 1fr; gap: 24px;">
                            <div>
                                <div class="form-group">
                                    <label class="form-label">Model</label>
                                    <select class="form-input form-select" id="optModel"></select>
                                </div>
                                <div class="form-group">
                                    <label class="form-label">GPU Layers (-ngl)</label>
                                    <input type="range" class="form-input" id="optNgl" min="0" max="100" value="99" style="width: 100%;" oninput="document.getElementById('optNglVal').textContent=this.value">
                                    <div style="display: flex; justify-content: space-between; margin-top: 4px;"><span>0 (CPU)</span><span id="optNglVal">99</span><span>Max</span></div>
                                </div>
                                <div class="form-group">
                                    <label class="form-label">Context Size</label>
                                    <select class="form-input form-select" id="optCtx">
                                        <option value="2048">2048</option>
                                        <option value="4096" selected>4096</option>
                                        <option value="8192">8192</option>
                                        <option value="16384">16384</option>
                                        <option value="32768">32768</option>
                                    </select>
                                </div>
                                <div class="form-group">
                                    <label class="form-label">KV Cache Quantization</label>
                                    <select class="form-input form-select" id="optKvQuant">
                                        <option value="f16">FP16 (Default)</option>
                                        <option value="q8_0">Q8_0</option>
                                        <option value="q4_0">Q4_0</option>
                                    </select>
                                </div>
                                <div class="form-group">
                                    <label class="form-label">Flash Attention</label>
                                    <select class="form-input form-select" id="optFlash">
                                        <option value="auto">Auto</option>
                                        <option value="true">Enabled</option>
                                        <option value="false">Disabled</option>
                                    </select>
                                </div>
                                <div class="form-group">
                                    <label class="form-label">Threads</label>
                                    <input type="number" class="form-input" id="optThreads" value="8" min="1" max="32" style="width: 100px;">
                                </div>
                                <button class="btn primary" onclick="runOptimizationTest()" style="width: 100%;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Run Test</button>
                            </div>
                            <div class="panel" style="margin: 0;">
                                <div class="panel-header"><h3 class="panel-title" style="font-size: 13px;">Results Matrix</h3></div>
                                <div class="panel-body">
                                    <div class="empty-state" id="optEmptyState">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/></svg>
                                        <p>Run a test to see the optimization matrix</p>
                                    </div>
                                    <table id="optResultsTable" style="display: none;">
                                        <thead><tr><th>Config</th><th>TTFT</th><th>Tokens/s</th><th>VRAM</th><th>Score</th></tr></thead>
                                        <tbody id="optResultsBody"></tbody>
                                    </table>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- View: Leaderboards -->
            <section class="view" id="view-leaderboard">
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">Leaderboards</h2></div>
                    <div class="panel-body">
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px;">
                            <div class="panel" style="margin: 0;" id="lbFastest"><div class="panel-header"><h3 class="panel-title">⚡ Fastest Inference</h3></div><div class="panel-body"><div class="empty-state">Run benchmarks to populate</div></div></div>
                            <div class="panel" style="margin: 0;" id="lbCoding"><div class="panel-header"><h3 class="panel-title">💻 Best Coding</h3></div><div class="panel-body"><div class="empty-state">Run benchmarks to populate</div></div></div>
                            <div class="panel" style="margin: 0;" id="lbReasoning"><div class="panel-header"><h3 class="panel-title">🧠 Best Reasoning</h3></div><div class="panel-body"><div class="empty-state">Run benchmarks to populate</div></div></div>
                            <div class="panel" style="margin: 0;" id="lbTools"><div class="panel-header"><h3 class="panel-title">🔧 Best Tool Calling</h3></div><div class="panel-body"><div class="empty-state">Run benchmarks to populate</div></div></div>
                            <div class="panel" style="margin: 0;" id="lbMemory"><div class="panel-header"><h3 class="panel-title">💾 Best Memory Efficiency</h3></div><div class="panel-body"><div class="empty-state">Run benchmarks to populate</div></div></div>
                        </div>
                    </div>
                </div>
                <div class="panel">
                    <div class="panel-header"><h2 class="panel-title">History</h2></div>
                    <div class="panel-body">
                        <table>
                            <thead><tr><th>Date</th><th>Model</th><th>Suite</th><th>TTFT</th><th>Tokens/s</th><th>Status</th><th>Export</th></tr></thead>
                            <tbody id="historyBody"></tbody>
                        </table>
                    </div>
                </div>
            </section>
        </main>
    </div>

    <!-- Modals -->
    <div class="modal-overlay" id="modalOverlay">
        <div class="modal">
            <div class="modal-header">
                <h3 class="modal-title" id="modalTitle">Confirm</h3>
                <button class="modal-close" onclick="closeModal()"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
            </div>
            <div class="modal-body" id="modalBody"></div>
            <div class="modal-footer" id="modalFooter"></div>
        </div>
    </div>

    <script>
        window.scriptLoaded = true;
        window.step1 = true;
        // --- Global State ---
        let API = null;
        function getAPI() {
            if (!API) API = window.pywebview?.api;
            return API;
        }
        window.step2 = true;
        let currentView = 'hardware';
        window.step3 = true;
        let telemetryInterval = null;
        window.step4 = true;
        let benchmarkWS = null;

        // --- Navigation ---
        document.querySelectorAll('.nav-btn').forEach(btn => {
            btn.addEventListener('click', () => switchView(btn.dataset.view));
        });

        function switchView(viewName) {
            document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
            document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('view-' + viewName).classList.add('active');
            document.querySelector('[data-view="' + viewName + '"]').classList.add('active');
            currentView = viewName;
            loadViewData(viewName);
        }

        // --- Telemetry Polling ---
        async function startTelemetry() {
            telemetryInterval = setInterval(updateTelemetry, 2000);
            await updateTelemetry();
        }

        async function updateTelemetry() {
            try {
                const info = await getAPI().get_system_info();
                if (info.error) return;

                document.getElementById('cpuValue').textContent = info.cpu_percent.toFixed(1) + '%';
                document.getElementById('cpuValue').className = 'telemetry-value ' + (info.cpu_percent > 80 ? 'warn' : 'ok');
                document.getElementById('ramValue').textContent = info.memory_percent.toFixed(1) + '%';
                document.getElementById('ramValue').className = 'telemetry-value ' + (info.memory_percent > 85 ? 'warn' : 'ok');

                // GPU cards
                const container = document.getElementById('gpuContainer');
                if (info.gpus && info.gpus.length) {
                    container.innerHTML = info.gpus.map(gpu => `
                        <div class="gpu-card">
                            <div class="gpu-header"><span class="gpu-name">GPU ${gpu.index}: ${gpu.name}</span><span>${gpu.temperature_c.toFixed(0)}°C</span></div>
                            <div class="gpu-bars">
                                <div class="gpu-bar-row">
                                    <span class="gpu-bar-label">VRAM</span>
                                    <div class="gpu-bar-track"><div class="gpu-bar-fill vram" style="width: ${(gpu.memory_used_mb/gpu.memory_total_mb)*100}%"></div></div>
                                    <span class="gpu-bar-value">${(gpu.memory_used_mb/1024).toFixed(1)}/${(gpu.memory_total_mb/1024).toFixed(1)} GB</span>
                                </div>
                                <div class="gpu-bar-row">
                                    <span class="gpu-bar-label">Util</span>
                                    <div class="gpu-bar-track"><div class="gpu-bar-fill util" style="width: ${gpu.utilization_pct}%"></div></div>
                                    <span class="gpu-bar-value">${gpu.utilization_pct.toFixed(0)}%</span>
                                </div>
                                <div class="gpu-bar-row">
                                    <span class="gpu-bar-label">Power</span>
                                    <div class="gpu-bar-track"><div class="gpu-bar-fill power" style="width: ${(gpu.power_watts/350)*100}%"></div></div>
                                    <span class="gpu-bar-value">${gpu.power_watts.toFixed(0)}W</span>
                                </div>
                            </div>
                        </div>
                    `).join('');
                } else {
                    container.innerHTML = '<span class="telemetry-label">No GPUs</span>';
                }

                // System info
                document.getElementById('sysPlatform').textContent = info.platform;
                document.getElementById('sysCpuCores').textContent = info.cpu_count;
                document.getElementById('sysCpuUsage').textContent = info.cpu_percent.toFixed(1) + '%';
                document.getElementById('sysRam').textContent = `${info.memory_available_gb.toFixed(1)} / ${info.memory_total_gb.toFixed(1)} GB`;
                document.getElementById('sysDisk').textContent = Object.values(info.disk_usage).join(' GB, ') + ' GB';

                // Services
                const models = await getAPI().list_models();
                const servicesTbody = document.getElementById('servicesTable');
                const loadedModels = models.data || [];
                const uniqueModels = [...new Set(loadedModels.map(m => m.id))];
                servicesTbody.innerHTML = `
                    <tr><td>LM Studio / llama.cpp</td><td><span class="badge ok">Online</span></td><td>${getAPI().backend_url}</td><td>${uniqueModels.length} loaded</td></tr>
                `;
            } catch (e) {
                console.error('Telemetry error:', e);
            }
        }

        // --- View Data Loading ---
        async function loadViewData(view) {
            switch (view) {
                case 'hardware':
                    await loadGPUTable();
                    break;
                case 'models':
                    await loadModelsTable();
                    break;
                case 'compatibility':
                    await loadModelOptions();
                    break;
                case 'benchmark':
                    await loadBenchModels();
                    break;
                case 'optimization':
                    await loadOptModels();
                    break;
                case 'leaderboard':
                    await loadHistory();
                    break;
            }
        }

        async function loadGPUTable() {
            const info = await getAPI().get_system_info();
            const container = document.getElementById('gpuTableContainer');
            if (info.gpus && info.gpus.length) {
                container.innerHTML = `
                    <table>
                        <thead><tr><th>GPU</th><th>VRAM</th><th>Temp</th><th>Power</th><th>Util</th></tr></thead>
                        <tbody>${info.gpus.map(g => `
                            <tr>
                                <td>${g.name} (GPU ${g.index})</td>
                                <td>${(g.memory_used_mb/1024).toFixed(1)} / ${(g.memory_total_mb/1024).toFixed(1)} GB</td>
                                <td>${g.temperature_c.toFixed(0)}°C</td>
                                <td>${g.power_watts.toFixed(0)} W</td>
                                <td>${g.utilization_pct.toFixed(0)}%</td>
                            </tr>
                        `).join('')}</tbody>
                    </table>
                `;
            }
        }

        async function loadModelsTable() {
            const models = await getAPI().list_models();
            const tbody = document.getElementById('modelsTableBody');
            const loaded = models.data || [];
            if (loaded.length === 0) {
                tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:32px;">No models loaded. Use LM Studio to load models.</td></tr>';
                return;
            }
            tbody.innerHTML = loaded.map(m => `
                <tr>
                    <td>${m.id}</td>
                    <td>LM Studio</td>
                    <td>--</td>
                    <td>--</td>
                    <td><span class="badge ok">Loaded</span></td>
                    <td><button class="btn danger" style="padding:4px 8px;font-size:11px;" onclick="deleteModel('${m.id}')">Delete</button></td>
                </tr>
            `).join('');
        }

        async function deleteModel(name) {
            if (!confirm(`Delete model ${name}?`)) return;
            const result = await getAPI().delete_model(name);
            if (result.success) {
                loadModelsTable();
                getAPI().notify('Model Deleted', `${name} removed successfully`);
            } else {
                getAPI().notify('Error', result.error, 'critical');
            }
        }

        function pickModelFolder() {
            getAPI().pick_folder('Select Model Storage Directory').then(path => {
                if (path) getAPI().notify('Model Directory', `Set to: ${path}`);
            });
        }

        function refreshModels() {
            loadModelsTable();
            getAPI().notify('Refreshing', 'Model list updated');
        }

        // --- Compatibility ---
        async function loadModelOptions() {
            const models = await getAPI().list_models();
            const loaded = models.data || [];
            const unique = [...new Set(loaded.map(m => m.id))];
            const select = document.getElementById('optModel');
            select.innerHTML = unique.map(m => `<option value="${m}">${m}</option>`).join('');
        }

        async function computeRecommendations() {
            const priority = document.getElementById('prioritySelect').value;
            const vramLimit = document.getElementById('vramLimit').value;
            const container = document.getElementById('recommendationsContainer');
            container.innerHTML = '<div class="empty-state"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg><p>Computing recommendations...</p></div>';

            // Mock computation - in real app this would call backend
            await new Promise(r => setTimeout(r, 1000));
            const models = await getAPI().list_models();
            const loaded = models.data || [];
            const unique = [...new Set(loaded.map(m => m.id))];

            container.innerHTML = unique.map(m => `
                <div class="panel" style="margin-bottom: 12px;">
                    <div class="panel-body" style="display: flex; justify-content: space-between; align-items: center; padding: 16px;">
                        <div>
                            <strong>${m}</strong>
                            <div style="font-size: 12px; color: var(--text-muted); margin-top: 4px;">Priority: ${priority} | VRAM Limit: ${vramLimit}GB</div>
                        </div>
                        <span class="badge ok">Full GPU Fit</span>
                    </div>
                </div>
            `).join('');
        }

        // --- Benchmark ---
        async function loadBenchModels() {
            const models = await getAPI().list_models();
            const loaded = models.data || [];
            const unique = [...new Set(loaded.map(m => m.id))];
            const container = document.getElementById('benchModelList');
            container.innerHTML = unique.map(m => `
                <label style="display: flex; align-items: center; gap: 8px; padding: 8px 12px; background: var(--bg-deep); border: 1px solid var(--border); border-radius: var(--radius); cursor: pointer;">
                    <input type="checkbox" value="${m}" checked style="accent-color: var(--accent-lavender);">
                    <span>${m}</span>
                </label>
            `).join('');
        }

        function startBenchmark() {
            const models = Array.from(document.querySelectorAll('#benchModelList input:checked')).map(c => c.value);
            if (models.length === 0) return;
            document.getElementById('benchEmptyState').style.display = 'none';
            document.getElementById('benchResultsTable').style.display = 'table';
            // Simulate benchmark
            simulateBenchmark(models);
        }

        function simulateBenchmark(models) {
            let prompt = 0;
            const total = models.length * 10;
            const interval = setInterval(() => {
                prompt++;
                document.getElementById('benchCurrentPrompt').textContent = `${prompt} / ${total}`;
                document.getElementById('benchProgressOverall').style.width = (prompt/total*100) + '%';
                document.getElementById('benchTtft').textContent = (Math.random()*200+50).toFixed(0) + ' ms';
                document.getElementById('benchTps').textContent = (Math.random()*50+20).toFixed(1);
                document.getElementById('benchVram').textContent = (Math.random()*4+2).toFixed(1) + ' GB';
                document.getElementById('benchPower').textContent = (Math.random()*50+20).toFixed(0) + ' W';

                if (prompt >= total) {
                    clearInterval(interval);
                    getAPI().notify('Benchmark Complete', `${models.length} models finished`);
                    // Add to results table
                    models.forEach(m => {
                        const row = document.createElement('tr');
                        row.innerHTML = `
                            <td>${m}</td><td>Standard</td><td>${(Math.random()*200+50).toFixed(0)}</td>
                            <td>${(Math.random()*50+20).toFixed(1)}</td><td>${(Math.random()*4+2).toFixed(1)} GB</td>
                            <td><span class="badge ok">Done</span></td>
                            <td><button class="btn" style="padding:2px 8px;font-size:11px;">Export</button></td>
                        `;
                        document.getElementById('benchResultsBody').appendChild(row);
                    });
                }
            }, 500);
        }

        function pauseBenchmark() { alert('Pause not implemented in demo'); }
        function cancelBenchmark() { alert('Cancel not implemented in demo'); }

        // --- Optimization ---
        async function loadOptModels() {
            await loadModelOptions();
        }

        function runOptimizationTest() {
            const model = document.getElementById('optModel').value;
            const ngl = document.getElementById('optNgl').value;
            const ctx = document.getElementById('optCtx').value;
            document.getElementById('optEmptyState').style.display = 'none';
            document.getElementById('optResultsTable').style.display = 'table';
            const tbody = document.getElementById('optResultsBody');
            tbody.innerHTML = '';
            for (let i = 0; i < 5; i++) {
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td>ngl=${ngl}, ctx=${ctx}, threads=8</td>
                    <td>${(Math.random()*200+50).toFixed(0)} ms</td>
                    <td>${(Math.random()*50+20).toFixed(1)}</td>
                    <td>${(Math.random()*4+2).toFixed(1)} GB</td>
                    <td>${(Math.random()*100).toFixed(0)}</td>
                `;
                tbody.appendChild(row);
            }
        }

        // --- Leaderboard/History ---
        async function loadHistory() {
            // Mock history
            const tbody = document.getElementById('historyBody');
            tbody.innerHTML = `
                <tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:32px;">Run benchmarks to populate history</td></tr>
            `;
        }

        // --- Modal ---
        function openModal(title, body, footer) {
            document.getElementById('modalTitle').textContent = title;
            document.getElementById('modalBody').innerHTML = body;
            document.getElementById('modalFooter').innerHTML = footer;
            document.getElementById('modalOverlay').classList.add('active');
        }
        function closeModal() {
            document.getElementById('modalOverlay').classList.remove('active');
        }
        document.getElementById('modalOverlay').addEventListener('click', e => {
            if (e.target === e.currentTarget) closeModal();
        });

        // --- Init ---
        async function init() {
            try {
                window.initRan = true;
                await startTelemetry();
                loadViewData('hardware');
            } catch (e) {
                window.initError = e.message;
                console.error('Init error:', e);
            }
        }
        window.readyStateAtInit = document.readyState;
        if (document.readyState === 'loading') {
            window.elseBranchRan = false;
            document.addEventListener('DOMContentLoaded', init);
        } else {
            window.elseBranchRan = true;
            init();
        }
    </script>
</body>
</html>'''


def setup_webview_env():
    """Configure environment for WebKitGTK on Ubuntu with NVIDIA."""
    import os
    import subprocess

    # Check for NVIDIA GPU
    has_nvidia = False
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, timeout=2)
        has_nvidia = result.returncode == 0
    except Exception:
        pass

    if has_nvidia:
        os.environ['WEBKIT_DISABLE_DMABUF_RENDERER'] = '1'
        os.environ['WEBKIT_DISABLE_COMPOSITING_MODE'] = '1'
        print("NVIDIA GPU detected - WebKitGTK compositing flags enabled")

    # Ensure GTK theme
    os.environ.setdefault('GTK_THEME', 'Adwaita:dark')


def main():
    import argparse

    parser = argparse.ArgumentParser(description='AI Swarm Engine - Native Ubuntu Desktop App')
    parser.add_argument('--router-only', action='store_true', help='Start only the router backend')
    parser.add_argument('--swarm-repl', action='store_true', help='Start swarm REPL')
    parser.add_argument('--port', type=int, default=0, help='Backend port (0 = auto)')
    args = parser.parse_args()

    # Handle CLI modes
    if args.router_only:
        print("Starting router only...")
        config = get_config()
        uvicorn.run(router_app, host="127.0.0.1", port=1235, log_level="info")
        return

    if args.swarm_repl:
        asyncio.run(repl())
        return

    # Setup WebKitGTK environment
    setup_webview_env()

    if not WEBVIEW_AVAILABLE:
        print("ERROR: pywebview not installed. Run: pip install pywebview")
        sys.exit(1)

    # Start backend server
    print("Starting AI Swarm Engine backend...")
    backend = BackendServer(port=args.port)
    try:
        backend.start()
    except Exception as e:
        print(f"Failed to start backend: {e}")
        sys.exit(1)

    print(f"Backend running on {backend.base_url}")

    # Create JS API
    js_api = JSAPI(backend)

    # Create webview window
    html_content = create_frontend_html()

    # Write HTML to temp file for webview to load
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
        f.write(html_content)
        html_file = f.name

    def on_closing():
        print("Shutting down...")
        backend.stop()
        try:
            os.unlink(html_file)
        except Exception:
            pass

    # Create window
    window = webview.create_window(
        'AI Swarm Engine',
        f'file://{html_file}',
        width=1400,
        height=900,
        min_size=(1000, 700),
        js_api=js_api,
        on_top=False,
    )
    js_api.set_window(window)

    try:
        webview.start(debug=False)
    finally:
        on_closing()


if __name__ == '__main__':
    main()