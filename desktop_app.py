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

    # Use external frontend files
    import os
    frontend_dir = os.path.join(os.path.dirname(__file__), 'frontend')
    html_file = os.path.join(frontend_dir, 'index.html')

    def on_closing():
        print("Shutting down...")
        backend.stop()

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