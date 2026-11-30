"""mDNS/Zeroconf discovery for AI Swarm LAN nodes."""
from __future__ import annotations

import asyncio
import json
import logging
import platform
import socket
import uuid
from dataclasses import dataclass, field
from datetime import datetime, UTC
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class DiscoveredNode:
    """Discovered node from mDNS or network scan."""
    id: str
    name: str
    host: str
    port: int
    node_type: str  # "aibench", "ollama", "lmstudio", "llamacpp"
    gpu_summary: str | None = None
    backends: list[str] = field(default_factory=list)
    version: str | None = None
    hardware_profile: dict | None = None
    metadata: dict = field(default_factory=dict)
    discovered_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_seen: datetime = field(default_factory=lambda: datetime.now(UTC))
    source: str = "mdns"  # "mdns", "scan", "manual"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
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
            "metadata": self.metadata,
            "discovered_at": self.discovered_at.isoformat() if self.discovered_at else None,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "source": self.source,
        }


class MDNSDiscovery:
    """mDNS/Zeroconf service discovery for AI inference nodes."""
    
    def __init__(
        self,
        service_name: str = "_aibench._tcp.local.",
        port: int = 1234,
        node_name: str | None = None,
        node_type: str = "aibench",
        hardware_summary: str | None = None,
        backends: list[str] | None = None,
        version: str = "1.0.0",
    ):
        self.service_name = service_name
        self.port = port
        self.node_name = node_name or socket.gethostname()
        self.node_type = node_type
        self.hardware_summary = hardware_summary
        self.backends = backends or []
        self.version = version
        
        self._zeroconf = None
        self._service_info = None
        self._browser = None
        self._running = False
        self._discovered: dict[str, DiscoveredNode] = {}
        self._callbacks: list[Callable[[DiscoveredNode], None]] = []
        self._scan_task: asyncio.Task | None = None
        self._mdns_available = False
        self._loop: asyncio.AbstractEventLoop | None = None
        
    async def start(self):
        """Start mDNS advertisement and discovery."""
        self._running = True
        
        # Try to import zeroconf
        try:
            from zeroconf import ServiceInfo, Zeroconf, ServiceBrowser, ServiceListener
            self._mdns_available = True
            logger.info("Zeroconf/mDNS available")
        except ImportError:
            logger.warning("zeroconf not installed - mDNS discovery disabled. Install with: pip install zeroconf")
            self._mdns_available = False
        
        # Store the event loop for thread-safe callbacks
        self._loop = asyncio.get_running_loop()
        
        if self._mdns_available:
            await self._start_mdns()
        
        # Start network scanning as fallback
        self._scan_task = asyncio.create_task(self._scan_loop())
    
    async def _start_mdns(self):
        """Start mDNS advertisement and browsing."""
        from zeroconf import ServiceInfo, Zeroconf, ServiceBrowser, ServiceListener
        
        # Get local IP
        local_ip = self._get_local_ip()
        if not local_ip:
            logger.warning("Could not determine local IP for mDNS")
            return
        
        # Create service info
        hostname = socket.gethostname()
        service_type = self.service_name
        service_name = f"{self.node_name}.{service_type}"
        
        # Prepare TXT records
        txt_records = {
            "hostname": hostname,
            "port": str(self.port),
            "node_type": self.node_type,
            "version": self.version,
        }
        if self.hardware_summary:
            txt_records["gpu_summary"] = self.hardware_summary
        if self.backends:
            # Limit backends to first 3 to keep TXT record under 255 bytes
            backends_str = ",".join(self.backends[:3])
            if len(backends_str) > 200:
                backends_str = backends_str[:200]
            txt_records["backends"] = backends_str
        
        self._service_info = ServiceInfo(
            service_type,
            service_name,
            addresses=[socket.inet_aton(local_ip)],
            port=self.port,
            properties={k: v.encode() for k, v in txt_records.items()},
            server=f"{hostname}.local.",
        )
        
        # Register service
        self._zeroconf = Zeroconf()
        await asyncio.get_event_loop().run_in_executor(
            None, self._zeroconf.register_service, self._service_info
        )
        logger.info(f"Registered mDNS service: {service_name} at {local_ip}:{self.port}")
        
# Start browser for discovering other nodes
        class DiscoveryListener(ServiceListener):
            def __init__(self, discovery: MDNSDiscovery):
                self.discovery = discovery

            def _schedule(self, coro):
                if self.discovery._loop and not self.discovery._loop.is_closed():
                    future = asyncio.run_coroutine_threadsafe(coro, self.discovery._loop)
                    def _done(fut):
                        try:
                            fut.result()
                        except Exception as e:
                            logger.error(f"mDNS callback error: {e}")
                    future.add_done_callback(_done)

            def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
                self._schedule(self.discovery._on_service_discovered(zc, type_, name))

            def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
                self._schedule(self.discovery._on_service_discovered(zc, type_, name))

            def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
                self._schedule(self.discovery._on_service_removed(name))
        
        self._browser = ServiceBrowser(
            self._zeroconf, 
            self.service_name, 
            DiscoveryListener(self)
        )
    
    def _get_local_ip(self) -> str | None:
        """Get the local non-loopback IP address."""
        try:
            import netifaces
            for iface in netifaces.interfaces():
                addrs = netifaces.ifaddresses(iface)
                if netifaces.AF_INET in addrs:
                    for addr in addrs[netifaces.AF_INET]:
                        ip = addr['addr']
                        if not ip.startswith('127.'):
                            return ip
        except Exception:
            pass
        
        # Fallback: connect to a remote address to find local IP
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                return s.getsockname()[0]
        except Exception:
            pass
        
        return None
    
    async def _on_service_discovered(self, zc, type_: str, name: str):
        """Handle discovered service."""
        from zeroconf import ServiceInfo
        
        info = zc.get_service_info(type_, name)
        if not info:
            return
        
        # Parse properties
        props = {k.decode(): v.decode() for k, v in info.properties.items()} if info.properties else {}
        
        # Get IP address
        ip = None
        if info.addresses:
            ip = socket.inet_ntoa(info.addresses[0])
        
        # Skip self
        if ip and ip == self._get_local_ip():
            return
        
        node_id = props.get("hostname", name.replace(f".{type_}", ""))
        
        discovered = DiscoveredNode(
            id=node_id,
            name=props.get("hostname", name.replace(f".{type_}", "")),
            host=ip or "unknown",
            port=info.port,
            node_type=props.get("node_type", "aibench"),
            gpu_summary=props.get("gpu_summary"),
            backends=props.get("backends", "").split(",") if props.get("backends") else [],
            version=props.get("version"),
            metadata=props,
            source="mdns",
        )
        
        self._discovered[node_id] = discovered
        await self._notify_callbacks(discovered)
        logger.info(f"Discovered mDNS node: {discovered.name} ({discovered.host}:{discovered.port})")
    
    async def _on_service_removed(self, name: str):
        """Handle removed service."""
        node_id = name.replace(f".{self.service_name}", "")
        if node_id in self._discovered:
            del self._discovered[node_id]
            logger.info(f"mDNS node removed: {node_id}")
    
    async def _scan_loop(self):
        """Periodically scan for common inference endpoints."""
        while self._running:
            await asyncio.sleep(30)  # Scan every 30 seconds
            if not self._running:
                break
            await self._scan_common_ports()
    
    async def _scan_common_ports(self):
        """Scan local network for common inference endpoints."""
        local_ip = self._get_local_ip()
        if not local_ip:
            return
        
        # Parse subnet
        try:
            import ipaddress
            import netifaces
            network = None
            for iface in netifaces.interfaces():
                addrs = netifaces.ifaddresses(iface)
                if netifaces.AF_INET in addrs:
                    for addr in addrs[netifaces.AF_INET]:
                        ip = addr['addr']
                        netmask = addr.get('netmask', '255.255.255.0')
                        if not ip.startswith('127.'):
                            network = ipaddress.IPv4Network(f"{ip}/{netmask}", strict=False)
                            break
                if network:
                    break
        except Exception:
            return
        
        if not network:
            return
        
        # Common inference ports to scan
        scan_ports = {
            11434: "ollama",      # Ollama default
            1234: "lmstudio",     # LM Studio / LM Link
            8080: "aibench",      # AI Bench default
            8000: "llamacpp",     # llama.cpp server
            8081: "aibench_web",  # AI Bench web dashboard
            4000: "textgen",      # text-generation-webui
            5000: "openwebui",    # Open WebUI
        }
        
        # Scan a few IPs in the subnet (not full scan to be polite)
        ips_to_scan = [str(ip) for ip in list(network.hosts())[:20]]
        
        async def check_host(ip: str):
            for port, node_type in scan_ports.items():
                try:
                    reader, writer = await asyncio.wait_for(
                        asyncio.open_connection(ip, port),
                        timeout=1.0
                    )
                    writer.close()
                    await writer.wait_closed()
                    
                    # Try to get more info
                    await self._probe_node(ip, port, node_type)
                except Exception:
                    pass
        
        # Run scans concurrently but limit concurrency
        semaphore = asyncio.Semaphore(10)
        
        async def limited_check(ip: str):
            async with semaphore:
                await check_host(ip)
        
        await asyncio.gather(*[limited_check(ip) for ip in ips_to_scan], return_exceptions=True)
    
    async def _probe_node(self, ip: str, port: int, node_type: str):
        """Probe a discovered node for more details."""
        import httpx
        
        base_url = f"http://{ip}:{port}"
        endpoints_to_try = [
            ("/health", "GET"),
            ("/v1/models", "GET"),
            ("/api/health", "GET"),
            ("/api/tags", "GET"),  # Ollama
        ]
        
        async with httpx.AsyncClient(timeout=2.0) as client:
            for endpoint, method in endpoints_to_try:
                try:
                    resp = await client.request(method, f"{base_url}{endpoint}")
                    if resp.status_code == 200:
                        data = resp.json()
                        
                        # Extract hardware info if available
                        gpu_summary = None
                        backends = []
                        version = None
                        hardware_profile = None
                        
                        if node_type == "ollama":
                            # Ollama returns tags
                            version = data.get("version")
                            models = data.get("models", [])
                            if models:
                                backends = list(set(m.get("details", {}).get("format", "") for m in models))
                        elif "gpus" in data:
                            # AI Bench / custom format
                            gpus = data.get("gpus", [])
                            if gpus:
                                gpu_summary = ", ".join(f"{g.get('name', 'GPU')}:{g.get('memory_total_gb', 0):.1f}GB" for g in gpus[:2])
                                hardware_profile = data
                        
                        discovered = DiscoveredNode(
                            id=f"{ip}:{port}",
                            name=f"{node_type}-{ip.split('.')[-1]}",
                            host=ip,
                            port=port,
                            node_type=node_type,
                            gpu_summary=gpu_summary,
                            backends=backends,
                            version=version,
                            hardware_profile=hardware_profile,
                            source="scan",
                        )
                        
                        self._discovered[discovered.id] = discovered
                        await self._notify_callbacks(discovered)
                        logger.info(f"Discovered {node_type} node at {ip}:{port}")
                        break
                except Exception:
                    continue
    
    def add_callback(self, callback: Callable[[DiscoveredNode], None]):
        """Add callback for discovered nodes."""
        self._callbacks.append(callback)
    
    async def _notify_callbacks(self, node: DiscoveredNode):
        """Notify all callbacks of discovered node."""
        for callback in self._callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(node)
                else:
                    callback(node)
            except Exception as e:
                logger.error(f"Callback error: {e}")
    
    def get_discovered_nodes(self) -> list[DiscoveredNode]:
        """Get all discovered nodes."""
        return list(self._discovered.values())
    
    async def stop(self):
        """Stop mDNS advertisement and discovery."""
        self._running = False
        
        if self._scan_task:
            self._scan_task.cancel()
            try:
                await self._scan_task
            except asyncio.CancelledError:
                pass
        
        if self._mdns_available and self._zeroconf:
            if self._service_info:
                try:
                    await asyncio.get_event_loop().run_in_executor(
                        None, self._zeroconf.unregister_service, self._service_info
                    )
                except Exception:
                    pass
            try:
                await asyncio.get_event_loop().run_in_executor(
                    None, self._zeroconf.close
                )
            except Exception:
                pass
            logger.info("mDNS discovery stopped")


# Global discovery instance
_discovery: MDNSDiscovery | None = None


async def get_discovery() -> MDNSDiscovery | None:
    """Get global discovery instance."""
    return _discovery


async def start_discovery(
    service_name: str = "_aibench._tcp.local.",
    port: int = 1234,
    node_name: str | None = None,
    node_type: str = "aibench",
    hardware_summary: str | None = None,
    backends: list[str] | None = None,
    version: str = "1.0.0",
) -> MDNSDiscovery:
    """Start mDNS discovery."""
    global _discovery
    _discovery = MDNSDiscovery(
        service_name=service_name,
        port=port,
        node_name=node_name,
        node_type=node_type,
        hardware_summary=hardware_summary,
        backends=backends,
        version=version,
    )
    await _discovery.start()
    return _discovery


async def stop_discovery():
    """Stop mDNS discovery."""
    global _discovery
    if _discovery:
        await _discovery.stop()
        _discovery = None