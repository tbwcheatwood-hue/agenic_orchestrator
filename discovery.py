"""Hybrid LAN + Tailscale node discovery, encrypted pairing, and worker control.

Runs inside the orchestrator (router) process so that pairing, interface
switching and node removal act on the live Router with no restart:

    mDNS (_lmlink-swarm._tcp.local.)   ─┐
                                       ├─▶ DiscoveryService.peers ─▶ TopologyEvent ─▶ Router.apply_topology()
    tailscale status --json (polled)   ─┘          │                (event bus)       (mutexes, routes)
                                                  ▼
                                   PairedNodeConfig, persisted under `mesh:` in config.yaml

A machine is one Peer however many times it is seen. mDNS records and Tailscale
peers are merged on machine UUID, Tailscale IP, hostname, or shared LAN
endpoint, so a node reachable on both networks carries two routes and the
operator chooses the transport (LAN Direct vs Tailscale E2EE).

Air-gap kill-switch: every outbound URL is built by `route_url`, which resolves
the target and refuses anything outside RFC1918 / 100.64.0.0/10 / loopback (see
worker_agent.ALLOWED_NETWORKS). There is no override.

Authentication: every worker request is HMAC-SHA256 signed with the per-node
secret issued at pairing; responses are signed back and bound to the request
nonce. Pairing itself is authorised by a one-time token or the shared cluster
secret. Optional mTLS: set mesh.tls_ca / tls_cert / tls_key.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import ipaddress
import json
import logging
import secrets
import socket
import time
from collections import deque
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from config import Config, NodeConfig, PairedGPU, PairedNodeConfig, get_config, save_mesh_config
from telemetry import seed_paired_metrics
from worker_agent import (
    ALLOWED_CIDRS,
    HEADER_SIGNATURE,
    AuthError,
    BlockedAddressError,
    PROTOCOL_VERSION,
    ReplayCache,
    SERVICE_TYPE,
    allowed_url,
    derive_key,
    is_allowed_address,
    local_addresses,
    make_signed_headers,
    resolve_allowed_host,
    split_host_port,
    verify_signed_headers,
)

logger = logging.getLogger(__name__)

TRANSPORTS = ("lan", "tailscale")
_TSNET = ipaddress.ip_network("100.64.0.0/10")
PACKAGE_DIR = Path(__file__).resolve().parent
TELEMETRY_TIMEOUT_SEC = 4.0
MODELS_CACHE_TTL_SEC = 10.0
# Seconds a worker may take to answer a control action, by action name.
CONTROL_TIMEOUT_SEC: dict[str, float] = {
    "load": 250.0, "unload": 70.0, "server_start": 70.0, "server_stop": 40.0, "link": 40.0, "status": 45.0,
}
DEFAULT_CONTROL_TIMEOUT_SEC = 30.0
# Worker actions after which the set of routable models may have changed.
MODEL_MUTATING_ACTIONS = frozenset({"load", "unload", "server_start", "server_stop"})

TopologyCallback = Callable[[dict[str, Any]], Awaitable[None]]


class WorkerUnreachable(Exception):
    """The worker daemon could not be reached on its route."""


class WorkerTimeout(Exception):
    """The worker did not finish the action in time."""


def _is_lan(ip: str) -> bool:
    """Private, non-mesh, non-loopback address: a genuine LAN route."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return is_allowed_address(ip) and addr not in _TSNET and not addr.is_loopback


def _is_mesh(ip: str) -> bool:
    try:
        return is_allowed_address(ip) and ipaddress.ip_address(ip) in _TSNET
    except ValueError:
        return False


class Peer:
    """A machine seen on the LAN, the Tailscale mesh, or both."""

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.hostname = ""
        self.port = 0
        self.lan_ips: list[str] = []
        self.tailscale_ips: list[str] = []
        self.gpu = ""
        self.vram_total_gb = 0.0
        self.source = ""
        self.agent = False  # a worker daemon is advertising or answered /health
        self.paired = False
        self.foreign_controller = ""  # paired to a different controller until reset there
        self.os = ""
        self.tailscale_online: bool | None = None
        self.direct: bool | None = None  # Tailscale direct connection rather than relayed
        self.dns_name = ""
        self.rtt_ms: dict[str, float] = {}
        self.reachable: dict[str, bool] = {}
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.mdns = False

    def routes(self) -> dict[str, str]:
        """Usable routes by transport; LAN first because it is the faster path."""
        out: dict[str, str] = {}
        if self.lan_ips:
            out["lan"] = self.lan_ips[0]
        if self.tailscale_ips:
            out["tailscale"] = self.tailscale_ips[0]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id, "hostname": self.hostname or self.node_id[:12], "port": self.port,
            "lan_ips": self.lan_ips, "tailscale_ips": self.tailscale_ips, "routes": self.routes(),
            "gpu": self.gpu, "vram_total_gb": self.vram_total_gb, "source": self.source, "agent": self.agent,
            "paired": self.paired, "foreign_controller": self.foreign_controller, "os": self.os,
            "tailscale_online": self.tailscale_online, "direct": self.direct, "dns_name": self.dns_name,
            "rtt_ms": self.rtt_ms, "reachable": self.reachable, "mdns": self.mdns,
            "first_seen": self.first_seen, "last_seen": self.last_seen,
        }


class PairRequest(BaseModel):
    # token-based: pair a discovered peer using an outstanding pairing token
    node_id: str | None = None
    transport: str | None = None
    # manual: an explicit host that was not discovered
    host: str | None = None
    port: int | None = None
    lm_port: int = 1234
    # explicit credentials (manual pairing, or the shared cluster secret)
    token: str | None = Field(default=None, repr=False)
    secret: str | None = Field(default=None, repr=False)


class SwitchRequest(BaseModel):
    transport: str


class SSHBootstrapRequest(BaseModel):
    node_id: str | None = None
    host: str | None = None
    ssh_user: str
    transport: str = "lan"  # "lan" = SSH over the LAN IP, "tailscale" = `tailscale ssh`


def _public(record: PairedNodeConfig) -> dict[str, Any]:
    """Pairing record without the secret, for API responses."""
    data = record.model_dump()
    data.pop("secret", None)
    data["routes"] = {"lan": record.lan_ip, "tailscale": record.tailscale_ip}
    return data


class DiscoveryService:
    """Live view of unclaimed and paired peers; the single owner of pairing state."""

    def __init__(self, config: Config | None = None, *, on_change: TopologyCallback | None = None):
        self.config = config or get_config()
        self.mesh = self.config.mesh
        self._on_change = on_change
        self.peers: dict[str, Peer] = {}
        self._pairing_tokens: dict[str, float] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=200)
        self._event_seq = 0
        self._subscribers: list[TopologyCallback] = []
        self._replay = ReplayCache()
        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task | None = None
        self._zc = None
        self._registry_lock = asyncio.Lock()
        self._models_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._rtt: dict[str, float] = {}
        self._agent_online: dict[str, bool] = {}
        self._tailscale_state = "unknown"  # unknown | ok | down | missing
        self._last_tailscale_poll = 0.0
        self.mdns_available = False
        self.tailscale_ips: list[str] = []

    # ---------- lifecycle ----------

    async def start(self) -> None:
        tls: dict[str, Any] = {"verify": self.mesh.tls_ca or True}
        if self.mesh.tls_cert and self.mesh.tls_key:
            tls["cert"] = (self.mesh.tls_cert, self.mesh.tls_key)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            **tls,
        )
        self._materialize_persisted()
        await self._start_mdns()
        self._task = asyncio.create_task(self._maintenance())
        logger.info("Discovery service started (mdns=%s)", self.mdns_available)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._zc is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(None, self._zc.close)
            except Exception as exc:
                logger.warning("Error closing zeroconf: %s", exc)
        if self._client:
            await self._client.aclose()

    @property
    def scheme(self) -> str:
        return "https" if (self.mesh.tls_ca or self.mesh.tls_cert) else "http"

    @property
    def tailscale_available(self) -> bool:
        return self._tailscale_state == "ok"

    # ---------- event bus ----------

    def subscribe(self, callback: TopologyCallback) -> Callable[[], None]:
        self._subscribers.append(callback)
        return lambda: self._subscribers.remove(callback) if callback in self._subscribers else None

    async def emit(self, kind: str, node_id: str = "", detail: str = "", **extra: Any) -> dict[str, Any]:
        """Record and fan out a topology event to the Router and any HUD/engine subscribers."""
        self._event_seq += 1
        peer = self.peers.get(node_id)
        event = {
            "id": self._event_seq, "ts": time.time(), "kind": kind, "node_id": node_id,
            "hostname": peer.hostname if peer else "", "detail": detail, **extra,
        }
        self._events.append(event)
        logger.info(json.dumps({"event": f"discovery.{kind}", "node_id": node_id, "detail": detail}))
        for callback in [*self._subscribers, *([self._on_change] if self._on_change else [])]:
            try:
                await callback(event)
            except Exception as exc:
                logger.error("Topology callback failed for %s: %s", kind, exc)
        return event

    # ---------- persistence ----------

    def _record(self, node_id: str) -> PairedNodeConfig | None:
        return next((r for r in self.mesh.paired_nodes if r.node_id == node_id), None)

    def _save(self) -> None:
        try:
            save_mesh_config(self.mesh)
        except Exception as exc:
            logger.error("Could not persist pairing state: %s", exc)

    def _materialize_persisted(self) -> None:
        """Re-create in-memory NodeConfigs for every persisted pairing and mark them claimed."""
        for record in self.mesh.paired_nodes:
            node = record.to_node_config()
            existing = next((n for n in self.config.nodes if n.id == record.node_id), None)
            if existing is not None:
                node.models = existing.models
                self.config.nodes[self.config.nodes.index(existing)] = node
            else:
                self.config.nodes.append(node)
            peer = Peer(record.node_id)
            peer.hostname = record.hostname
            peer.lan_ips = [record.lan_ip] if record.lan_ip else []
            peer.tailscale_ips = [record.tailscale_ip] if record.tailscale_ip else []
            peer.port = record.port
            peer.gpu = ", ".join(f"{g.name} ({g.vram_gb:g}GB)" for g in record.gpus)
            peer.vram_total_gb = round(sum(g.vram_gb for g in record.gpus), 1)
            peer.paired = True
            peer.agent = True
            peer.source = "paired"
            self.peers[record.node_id] = peer
        if self.mesh.paired_nodes:
            logger.info("Restored %d paired worker(s): %s", len(self.mesh.paired_nodes),
                        ", ".join(r.hostname for r in self.mesh.paired_nodes))

    def controller_lan_ip(self) -> str | None:
        if self.mesh.controller_lan_ip not in ("auto", "", None):
            return self.mesh.controller_lan_ip
        lan, _ = local_addresses()
        return lan[0] if lan else None

    # ---------- routing (the kill-switch choke point) ----------

    async def route_url(self, ip: str, port: int) -> str:
        """Build a worker base URL pinned to a validated private address."""
        return await allowed_url(ip, port, scheme=self.scheme)

    async def _record_url(self, record: PairedNodeConfig) -> str:
        ip = record.lan_ip if record.transport == "lan" else record.tailscale_ip
        if not ip:
            raise HTTPException(409, f"{record.hostname} has no {record.transport} route")
        return await self.route_url(ip, record.port)

    # ---------- worker client ----------

    async def request(
        self, key: bytes, method: str, url: str, path: str, body: dict[str, Any] | None = None,
        *, expect_key: bytes | None = None, timeout: float = DEFAULT_CONTROL_TIMEOUT_SEC,
    ) -> tuple[int, dict[str, Any]]:
        """Send a signed request and verify the signed, nonce-bound response."""
        body_bytes = json.dumps(body, separators=(",", ":")).encode() if body is not None else b""
        headers = make_signed_headers(key, method, path, body_bytes)
        try:
            resp = await self._client.request(
                method, f"{url}{path}", content=body_bytes if body is not None else None, headers=headers, timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise WorkerTimeout(f"worker did not answer within {timeout:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise WorkerUnreachable(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code == 401:
            raise AuthError("worker rejected our credentials")
        if not resp.headers.get(HEADER_SIGNATURE):
            raise AuthError(f"unsigned response from worker (HTTP {resp.status_code})")
        try:
            verify_signed_headers(expect_key or key, method, path, resp.headers, resp.content, replay=self._replay)
        except AuthError as exc:
            raise AuthError(f"worker response failed verification: {exc}") from exc
        try:
            return resp.status_code, resp.json()
        except ValueError as exc:
            raise AuthError("worker response was not JSON") from exc

    # ---------- mDNS ----------

    async def _start_mdns(self) -> None:
        try:
            from zeroconf import ServiceBrowser, ServiceListener, Zeroconf
        except ImportError:
            logger.warning("zeroconf not installed: mDNS disabled (Tailscale polling and manual pairing still work)")
            return

        loop = asyncio.get_running_loop()
        service = self  # inside the listener, `self` is the listener, not the service

        class Listener(ServiceListener):
            def _schedule(self, name: str, added: bool) -> None:
                loop.call_soon_threadsafe(
                    functools.partial(asyncio.create_task, self._handle(name, added))
                )

            async def _handle(self, name: str, added: bool) -> None:
                try:
                    if added:
                        info = await loop.run_in_executor(None, partial(service._zc.get_service_info, SERVICE_TYPE, name, 3000))
                        if info:
                            await service._apply_mdns(info)
                    else:
                        await service._mdns_removed(name)
                except Exception as exc:
                    logger.warning("mDNS handler error for %s: %s", name, exc)

            def add_service(self, zc, type_: str, name: str) -> None:
                self._schedule(name, True)

            def update_service(self, zc, type_: str, name: str) -> None:
                self._schedule(name, True)

            def remove_service(self, zc, type_: str, name: str) -> None:
                self._schedule(name, False)

        try:
            self._zc = await loop.run_in_executor(None, Zeroconf)
            ServiceBrowser(self._zc, SERVICE_TYPE, Listener())
            self.mdns_available = True
            logger.info("Browsing mDNS for %s", SERVICE_TYPE)
        except Exception as exc:
            self._zc = None
            logger.warning("Could not start mDNS (%s): Tailscale polling and manual pairing remain active", exc)

    async def _apply_mdns(self, info: Any) -> None:
        txt = {k.decode(errors="replace"): v.decode(errors="replace") for k, v in (info.properties or {}).items()}
        node_id = txt.get("id") or info.name.split(".", 1)[0]
        hostname = txt.get("hn") or (info.server or "").split(".", 1)[0] or node_id
        lan = [ip for ip in txt.get("lan", "").split(",") if _is_lan(ip)]
        for packed in info.addresses or []:
            if len(packed) == 4:
                ip = socket.inet_ntoa(packed)
                if _is_lan(ip):
                    lan.append(ip)
        mesh = [txt["tsip"]] if _is_mesh(txt.get("tsip", "")) else []
        try:
            port = int(txt.get("port") or info.port or 0)
        except ValueError:
            port = 0

        async with self._registry_lock:
            peer, _ = self._lookup(node_id, hostname, lan, mesh)
            before, was_agent = peer.routes(), peer.agent
            # An already-paired id is stable; a placeholder adopts the advertised UUID.
            peer = self._rekey(peer, peer.node_id if self._record(peer.node_id) else node_id)
            peer.hostname = hostname or peer.hostname
            peer.lan_ips = list(dict.fromkeys([*peer.lan_ips, *lan]))
            peer.tailscale_ips = list(dict.fromkeys([*peer.tailscale_ips, *mesh]))
            peer.port = port or peer.port or self.mesh.worker_port
            peer.gpu = txt.get("gpu") or peer.gpu
            try:
                peer.vram_total_gb = float(txt.get("vram", "")) or peer.vram_total_gb
            except ValueError:
                pass
            peer.os = txt.get("pl") or peer.os
            peer.mdns, peer.agent = True, True
            peer.source = "mdns+tailscale" if peer.tailscale_ips else "mdns"
            peer.last_seen = time.time()
            if txt.get("paired") == "1":
                ctl = txt.get("ctl", "")
                peer.paired = True
                peer.foreign_controller = "" if ctl == self.mesh.controller_id[:8] else ctl
            elif not self._record(peer.node_id):
                peer.paired, peer.foreign_controller = False, ""
            routes_changed = before != peer.routes()
        if not was_agent:
            await self.emit("peer_found", peer.node_id, f"{peer.hostname} discovered via mDNS ({peer.gpu})")
        elif routes_changed:
            await self.emit("transport_change", peer.node_id, f"{peer.hostname} route change: {', '.join(peer.routes())}")

    async def _mdns_removed(self, name: str) -> None:
        node_id = name.split(".", 1)[0]
        async with self._registry_lock:
            peer = self.peers.get(node_id)
            if peer is not None:
                # mDNS records flap (re-announces, cache flushes). Dropping the peer
                # here would churn the HUD; the health probe and TTL decide when it
                # is really gone.
                peer.mdns = False

    # ---------- tailscale ----------

    async def _run_tailscale(self) -> dict | None:
        """Return `tailscale status --json`, or None when unavailable. Never raises."""
        try:
            proc = await asyncio.create_subprocess_exec(
                self.mesh.tailscale_binary, "status", "--json",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise WorkerTimeout("tailscale status timed out")
            if proc.returncode != 0:
                raise WorkerUnreachable(f"tailscale exited {proc.returncode}")
            status = json.loads(stdout)
        except FileNotFoundError:
            if self._tailscale_state != "missing":
                logger.warning("Tailscale CLI not found: mesh discovery disabled (mDNS and manual pairing still work)")
            self._tailscale_state = "missing"
            return None
        except Exception as exc:
            if self._tailscale_state != "down":
                logger.warning("Tailscale unavailable (%s); will keep retrying", exc)
            self._tailscale_state = "down"
            return None
        self._tailscale_state = "ok"
        return status

    async def _poll_tailscale(self) -> None:
        self._last_tailscale_poll = time.time()
        status = await self._run_tailscale()
        if not status:
            return
        self.tailscale_ips = [ip for ip in status.get("Self", {}).get("TailscaleIPs", []) if _is_mesh(ip)]
        found, changed = [], []
        async with self._registry_lock:
            for entry in (status.get("Peer") or {}).values():
                hostname = (entry.get("HostName") or "").split(".", 1)[0]
                mesh = [ip for ip in entry.get("TailscaleIPs", []) if _is_mesh(ip)]
                if not hostname and not mesh:
                    continue
                lan = []
                for addr in entry.get("Addrs") or []:
                    try:
                        host, _ = split_host_port(addr)
                    except BlockedAddressError:
                        continue
                    if _is_lan(host):
                        lan.append(host)
                placeholder = f"ts:{entry.get('ID') or (mesh[0] if mesh else hostname)}"
                peer, created = self._lookup(placeholder, hostname, lan, mesh)
                before = peer.routes()
                peer.hostname = peer.hostname or hostname
                peer.tailscale_ips = list(dict.fromkeys([*peer.tailscale_ips, *mesh]))
                peer.lan_ips = list(dict.fromkeys([*peer.lan_ips, *lan]))
                peer.dns_name = entry.get("DNSName", "")
                peer.tailscale_online = bool(entry.get("Online"))
                peer.direct = bool(entry.get("CurAddr")) or entry.get("Relay") == ""
                peer.os = (entry.get("OS") or "").lower() or peer.os
                peer.source = "mdns+tailscale" if peer.mdns else "tailscale"
                peer.port = peer.port or self.mesh.worker_port
                if self._record(peer.node_id):
                    peer.paired = True
                # Only first sight is news; a device without the daemon is not re-announced every poll.
                if created:
                    found.append((peer.node_id, hostname))
                elif before != peer.routes():
                    changed.append((peer.node_id, peer.routes()))
        for node_id, hostname in found:
            await self.emit("peer_found", node_id, f"{hostname} seen on Tailscale")
        for node_id, routes in changed:
            await self.emit("transport_change", node_id, f"route change: {', '.join(routes)}")

    # ---------- registry ----------

    def _lookup(self, node_id: str, hostname: str, lan: list[str], mesh: list[str]) -> tuple[Peer, bool]:
        """Find the Peer a sighting belongs to, merging on any shared identity.

        Returns (peer, created). Caller holds the lock."""
        if node_id in self.peers:
            return self.peers[node_id], False
        for peer in self.peers.values():
            if mesh and set(mesh) & set(peer.tailscale_ips):
                return peer, False
        folded = hostname.casefold()
        for peer in self.peers.values():
            if folded and peer.hostname.casefold() == folded:
                return peer, False
        for peer in self.peers.values():
            if lan and set(lan) & set(peer.lan_ips):
                return peer, False
        peer = Peer(node_id)
        self.peers[node_id] = peer
        return peer, True

    def _rekey(self, peer: Peer, node_id: str) -> Peer:
        """Give a peer its stable machine id. Returns the peer to keep using. Caller holds the lock."""
        if node_id == peer.node_id:
            return peer
        other = self.peers.get(node_id)
        if other is not None and other is not peer:
            for attr in ("lan_ips", "tailscale_ips"):
                setattr(other, attr, list(dict.fromkeys([*getattr(other, attr), *getattr(peer, attr)])))
            other.last_seen = max(other.last_seen, peer.last_seen)
            other.mdns = other.mdns or peer.mdns
            self.peers.pop(peer.node_id, None)
            return other
        self.peers.pop(peer.node_id, None)
        peer.node_id = node_id
        self.peers[node_id] = peer
        return peer

    def _apply_health(self, peer: Peer, health: dict[str, Any]) -> Peer:
        """Fold a worker's /health facts into its peer. Caller holds the lock."""
        peer = self._rekey(peer, str(health.get("node_id") or peer.node_id))
        peer.hostname = health.get("hostname") or peer.hostname
        peer.port = int(health.get("port") or peer.port)
        peer.gpu = health.get("gpu") or peer.gpu
        peer.vram_total_gb = float(health.get("vram_total_gb") or peer.vram_total_gb)
        peer.agent = True
        peer.last_seen = time.time()
        if health.get("paired"):
            ctl = health.get("controller", "")
            peer.paired = True
            peer.foreign_controller = "" if ctl == self.mesh.controller_id[:8] else ctl
        elif not self._record(peer.node_id):
            peer.paired, peer.foreign_controller = False, ""
        return peer

    async def probe(self, peer: Peer) -> dict[str, dict[str, Any]]:
        """Measure reachability and RTT of every route of a peer."""
        results: dict[str, dict[str, Any]] = {}
        for transport, ip in peer.routes().items():
            try:
                url = await self.route_url(ip, peer.port or self.mesh.worker_port)
            except BlockedAddressError:
                continue
            started = time.perf_counter()
            try:
                resp = await self._client.get(f"{url}/health", timeout=2.0)
                ok = resp.status_code == 200 and resp.json().get("service") == "lmlink-swarm"
                health = resp.json() if ok else {}
            except (httpx.HTTPError, ValueError):
                ok, health = False, {}
            results[transport] = {"ok": ok, "rtt_ms": round((time.perf_counter() - started) * 1000, 1)}
            if ok:
                async with self._registry_lock:
                    peer = self._apply_health(peer, health)
        peer.reachable = {t: r["ok"] for t, r in results.items()}
        peer.rtt_ms = {t: r["rtt_ms"] for t, r in results.items() if r["ok"]}
        return results

    async def _probe_unclaimed(self) -> None:
        for peer in list(self.peers.values()):
            if peer.paired:
                continue
            was_agent = peer.agent
            results = await self.probe(peer)
            if not results:
                continue
            online = any(r["ok"] for r in results.values())
            if online and not was_agent:
                await self.emit("peer_found", peer.node_id, f"{peer.hostname} is running the swarm worker ({peer.gpu})")
            elif not online and was_agent and peer.node_id in self.peers:
                async with self._registry_lock:
                    keep = peer.paired or bool(peer.tailscale_ips)
                    if not keep:
                        self.peers.pop(peer.node_id, None)
                await self.emit("peer_lost", peer.node_id, f"{peer.hostname} is no longer reachable")
        await self._prune()

    async def _prune(self) -> None:
        cutoff = time.time() - self.mesh.peer_ttl_sec
        for peer in list(self.peers.values()):
            if peer.paired or peer.mdns or peer.tailscale_ips or peer.last_seen >= cutoff:
                continue
            async with self._registry_lock:
                self.peers.pop(peer.node_id, None)
            await self.emit("peer_lost", peer.node_id, f"{peer.hostname} timed out")

    async def _maintenance(self) -> None:
        while True:
            await asyncio.sleep(self.mesh.probe_interval_sec)
            try:
                if time.time() - self._last_tailscale_poll >= self.mesh.tailscale_poll_interval_sec:
                    await self._poll_tailscale()
                await self._probe_unclaimed()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Discovery maintenance error: %s", exc)

    # ---------- pairing ----------

    def issue_pairing_token(self) -> dict[str, Any]:
        """Mint a single-use pairing token shown once in the HUD."""
        now = time.time()
        self._pairing_tokens = {t: exp for t, exp in self._pairing_tokens.items() if exp > now}
        token = secrets.token_urlsafe(24)
        expires = now + self.mesh.pairing_token_ttl_sec
        self._pairing_tokens[token] = expires
        lan_ip = self.controller_lan_ip()
        return {
            "token": token,
            "expires_at": datetime.fromtimestamp(expires, timezone.utc).isoformat(),
            "controller_url": f"http://{lan_ip}:{self.mesh.bootstrap_port}" if lan_ip else None,
            "cluster_secret_configured": bool(self.mesh.cluster_secret),
        }

    async def pair(self, req: PairRequest) -> PairedNodeConfig:
        """Pair a worker: token-based (discovered peer) or manual (explicit host)."""
        if req.node_id:
            peer = self.peers.get(req.node_id)
            if peer is None:
                raise HTTPException(404, f"Unknown node {req.node_id}")
            if peer.foreign_controller:
                raise HTTPException(409, f"{peer.hostname} is paired to another controller; run worker_agent.py --reset there first")
            if self._record(peer.node_id):
                raise HTTPException(409, f"{peer.hostname} is already paired")
        elif req.host:
            host, port = split_host_port(req.host, req.port or self.mesh.worker_port)
            try:
                ip = (await resolve_allowed_host(host, port))[0]
            except BlockedAddressError as exc:
                raise HTTPException(403, {"error": "Blocked by air-gap kill-switch", "detail": str(exc)}) from exc
            peer = Peer(f"pending:{host}:{port}")
            peer.port = port
            # Loopback counts as a LAN route so a controller can pair a local worker for testing.
            (peer.tailscale_ips if _is_mesh(ip) else peer.lan_ips).append(ip)
        else:
            raise HTTPException(400, "Provide node_id (discovered peer) or host (manual)")

        transport = req.transport or ("lan" if peer.lan_ips else "tailscale")
        pending = peer.node_id.startswith("pending:")
        async with self._registry_lock:
            self.peers[peer.node_id] = peer
        try:
            return await self._pair_worker(peer, transport, req)
        except HTTPException:
            if pending:  # a failed manual attempt must not leave a ghost peer behind
                async with self._registry_lock:
                    self.peers.pop(peer.node_id, None)
            raise

    async def _pair_worker(self, peer: Peer, transport: str, req: PairRequest) -> PairedNodeConfig:
        if transport not in TRANSPORTS:
            raise HTTPException(400, f"transport must be one of {TRANSPORTS}")
        route_ip = peer.routes().get(transport)
        if not route_ip:
            raise HTTPException(409, f"{peer.hostname or peer.node_id} has no {transport} route")
        try:
            url = await self.route_url(route_ip, peer.port or self.mesh.worker_port)
        except BlockedAddressError as exc:
            raise HTTPException(403, {"error": "Blocked by air-gap kill-switch", "detail": str(exc)}) from exc
        if self._client is None:
            raise HTTPException(503, "Discovery service is not running")

        # An explicit credential means exactly that. Only when none is given do we
        # fall back to the cluster secret and the tokens minted in the HUD; a
        # one-time token is consumed only when it is the one that succeeded.
        if req.token or req.secret:
            candidates = [derive_key(v) for v in (req.token, req.secret) if v]
        else:
            now = time.time()
            self._pairing_tokens = {t: exp for t, exp in self._pairing_tokens.items() if exp > now}
            candidates = [(t, derive_key(t)) for t in self._pairing_tokens]
            if self.mesh.cluster_secret:
                candidates.append((None, derive_key(self.mesh.cluster_secret)))
        if not candidates:
            raise HTTPException(400, "No pairing credential available: open '+ LINK RIG' to mint a token, or supply token/secret")

        new_secret = secrets.token_bytes(32)
        errors: list[str] = []
        data: dict[str, Any] = {}
        matched_token: str | None = None
        for token_str, key in candidates:
            try:
                status, data = await self.request(
                    key, "POST", url, "/control",
                    {"action": "pair", "secret": new_secret.hex(), "controller_id": self.mesh.controller_id},
                    expect_key=new_secret, timeout=20.0,
                )
                if status == 200:
                    matched_token = token_str
                    break
                errors.append(f"HTTP {status}: {data.get('error')}")
            except (AuthError, WorkerUnreachable, WorkerTimeout) as exc:
                errors.append(str(exc))
        if matched_token is None:
            raise HTTPException(401, {"error": "Pairing rejected", "detail": errors[0] if errors else "no response"})
        # Consume the used token immediately
        if matched_token:
            self._pairing_tokens.pop(matched_token, None)

        result = data.get("result") or {}
        gpus, lm_port = await self._worker_facts(url, new_secret, req.lm_port)
        record = PairedNodeConfig(
            node_id=str(result.get("node_id") or peer.node_id),
            hostname=str(result.get("hostname") or peer.hostname or peer.node_id),
            secret=new_secret.hex(), controller_id=self.mesh.controller_id,
            lan_ip=peer.lan_ips[0] if peer.lan_ips else None,
            tailscale_ip=peer.tailscale_ips[0] if peer.tailscale_ips else None,
            port=peer.port or self.mesh.worker_port, lm_port=lm_port, transport=transport,
            gpus=gpus, paired_at=datetime.now(timezone.utc).isoformat(),
        )
        async with self._registry_lock:
            self.mesh.paired_nodes = [r for r in self.mesh.paired_nodes if r.node_id != record.node_id]
            self.mesh.paired_nodes.append(record)
            self._save()
            self._apply_node(record)
            # The sample fetched above becomes the node's first metrics, so the rig
            # is visible and routable without waiting for the next collection tick.
            if getattr(self, "_last_pairing_telemetry", None):
                seed_paired_metrics(record.to_node_config(), self._last_pairing_telemetry)
            peer = self._rekey(peer, record.node_id)
            peer.hostname = record.hostname
            peer.paired, peer.foreign_controller = True, ""
            peer.agent = True
        self._agent_online[record.node_id] = True
        await self.emit("paired", record.node_id,
                        f"{record.hostname} paired over {transport} ({', '.join(g.name for g in gpus) or 'no GPU'})",
                        transport=transport)
        return record

    async def _worker_facts(self, url: str, secret: bytes, default_lm_port: int) -> tuple[list[PairedGPU], int]:
        """GPU list and LM Studio server port, read from the worker's signed telemetry."""
        try:
            _, data = await self.request(secret, "GET", url, "/telemetry", timeout=TELEMETRY_TIMEOUT_SEC)
        except (AuthError, WorkerUnreachable, WorkerTimeout) as exc:
            logger.warning("Could not read worker facts while pairing: %s", exc)
            return [], default_lm_port
        self._last_pairing_telemetry = data
        gpus = [
            PairedGPU(id=str(g["id"]), name=str(g.get("name") or g["id"]),
                      vram_gb=round(float(g.get("vram_total_gb") or 0), 2), device_index=int(g.get("index") or 0))
            for g in data.get("gpus") or [] if isinstance(g, dict) and g.get("id")
        ]
        # The worker's own LM Studio may not run on the default port; trust what it reports.
        server = (data.get("lm") or {}).get("server")
        port = server.get("port") if isinstance(server, dict) else None
        return gpus, int(port) if isinstance(port, int) and 0 < port < 65536 else default_lm_port

    def _apply_node(self, record: PairedNodeConfig) -> None:
        """Insert or replace the live NodeConfig for a pairing in place, so every holder sees it."""
        node = record.to_node_config()
        for index, existing in enumerate(self.config.nodes):
            if existing.id == record.node_id:
                node.models = existing.models
                self.config.nodes[index] = node
                return
        self.config.nodes.append(node)

    async def unpair(self, node_id: str) -> dict[str, Any]:
        record = self._record(node_id)
        if record is None:
            raise HTTPException(404, f"Not paired to {node_id}")
        # Best effort: let the worker forget us so it returns to the unclaimed pool.
        try:
            await self.request(bytes.fromhex(record.secret), "POST", await self._record_url(record), "/control",
                               {"action": "unpair"}, timeout=5.0)
        except Exception as exc:
            logger.info("Worker %s was not notified of unpair (%s); its secret is no longer accepted here",
                        record.hostname, exc)
        async with self._registry_lock:
            self.mesh.paired_nodes = [r for r in self.mesh.paired_nodes if r.node_id != node_id]
            self._models_cache.pop(node_id, None)
            self._rtt.pop(node_id, None)
            self._agent_online.pop(node_id, None)
            self.config.nodes[:] = [n for n in self.config.nodes if not (n.paired and n.id == node_id)]
            self._save()
        peer = self.peers.get(node_id)
        if peer:
            peer.paired, peer.foreign_controller = False, ""
        await self.emit("unpaired", node_id, f"{record.hostname} unpaired")
        return {"ok": True, "node_id": node_id}

    async def auto_pair(self) -> dict[str, Any]:
        """Pair every unclaimed LAN-only worker that knows the shared cluster secret."""
        if not self.mesh.cluster_secret:
            raise HTTPException(400, "mesh.cluster_secret is not configured")
        targets = [p for p in list(self.peers.values())
                   if not p.paired and not p.foreign_controller and p.lan_ips and not p.tailscale_ips]
        paired, failed = [], []
        for peer in targets:
            try:
                record = await self._pair_worker(peer, "lan", PairRequest(secret=self.mesh.cluster_secret))
                paired.append({"node_id": record.node_id, "hostname": record.hostname})
            except HTTPException as exc:
                failed.append({"node_id": peer.node_id, "hostname": peer.hostname, "error": str(exc.detail)})
        return {"paired": paired, "failed": failed}

    async def switch_interface(self, node_id: str, transport: str) -> PairedNodeConfig:
        """Change the preferred transport of a paired node. The Router is notified through the event bus."""
        if transport not in TRANSPORTS:
            raise HTTPException(400, f"transport must be one of {TRANSPORTS}")
        record = self._record(node_id)
        if record is None:
            raise HTTPException(404, f"Not paired to {node_id}")
        ip = record.lan_ip if transport == "lan" else record.tailscale_ip
        if not ip:
            raise HTTPException(409, f"{record.hostname} has no {transport} route")
        try:
            await self.route_url(ip, record.port)  # kill-switch re-check
        except BlockedAddressError as exc:
            raise HTTPException(403, {"error": "Blocked by air-gap kill-switch", "detail": str(exc)}) from exc
        if record.transport == transport:
            return record
        async with self._registry_lock:
            record.transport = transport
            self._apply_node(record)
            self._save()
        await self.emit("transport_change", node_id, f"{record.hostname} switched to {transport}", transport=transport)
        return record

    # ---------- control ----------

    def _translate(self, exc: Exception) -> HTTPException:
        if isinstance(exc, BlockedAddressError):
            return HTTPException(403, {"error": "Blocked by air-gap kill-switch", "detail": str(exc)})
        if isinstance(exc, WorkerTimeout):
            return HTTPException(504, {"error": "Worker timed out", "detail": str(exc)})
        if isinstance(exc, WorkerUnreachable):
            return HTTPException(502, {"error": "Worker unreachable", "detail": str(exc)})
        if isinstance(exc, AuthError):
            return HTTPException(401, {"error": "Worker rejected the pairing secret", "detail": str(exc)})
        return HTTPException(500, str(exc))

    async def control(self, node_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Run an allow-listed action on a paired worker over a signed channel."""
        record = self._record(node_id)
        if record is None:
            raise HTTPException(404, f"Not paired to {node_id}")
        action = str(body.get("action", ""))
        if not action or not action.replace("_", "").isalnum():
            raise HTTPException(400, "invalid action")
        started = time.perf_counter()
        try:
            url = await self._record_url(record)
            status, data = await self.request(
                bytes.fromhex(record.secret), "POST", url, "/control", body,
                timeout=CONTROL_TIMEOUT_SEC.get(action, DEFAULT_CONTROL_TIMEOUT_SEC),
            )
        except (BlockedAddressError, WorkerUnreachable, WorkerTimeout, AuthError) as exc:
            self._agent_online[node_id] = not isinstance(exc, (WorkerUnreachable, WorkerTimeout))
            raise self._translate(exc) from exc
        self._note_reachable(node_id, (time.perf_counter() - started) * 1000)
        if status != 200:
            if status in (400, 404):
                # The worker judged the request itself (bad action, bad argument): relay its verdict.
                raise HTTPException(status, {"error": data.get("error") or f"worker rejected '{action}'"})
            raise HTTPException(502, {"error": f"Worker rejected '{action}'", "detail": data.get("error")})
        if action in MODEL_MUTATING_ACTIONS:
            await self.emit("models_changed", node_id, f"{record.hostname}: {action} {body.get('model', '')}".strip())
        return data

    async def node_models(self, node_id: str) -> dict[str, Any]:
        """The worker's downloadable and loaded models (cached briefly; the HUD polls this)."""
        cached = self._models_cache.get(node_id)
        if cached and time.time() - cached[0] < MODELS_CACHE_TTL_SEC:
            return cached[1]
        result = (await self.control(node_id, {"action": "status"})).get("result") or {}
        out = {
            "node_id": node_id, "available": result.get("available") or [], "loaded": result.get("loaded") or [],
            "server": result.get("server"), "lms_installed": result.get("lms_installed", True),
        }
        self._models_cache[node_id] = (time.time(), out)
        return out

    async def node_probe(self, node_id: str) -> dict[str, Any]:
        peer = self.peers.get(node_id)
        if peer is None:
            raise HTTPException(404, f"Unknown node {node_id}")
        try:
            return {"node_id": node_id, "routes": await self.probe(peer)}
        except BlockedAddressError as exc:
            raise self._translate(exc) from exc

    def _note_reachable(self, node_id: str, rtt_ms: float) -> None:
        self._rtt[node_id] = round(rtt_ms, 1)
        self._agent_online[node_id] = True

    # ---------- telemetry (consumed by telemetry.py for paired nodes) ----------

    async def worker_telemetry(self, node: NodeConfig) -> dict[str, Any] | None:
        """Signed telemetry for a paired node, or None when it is not ours or is unreachable."""
        record = self._record(node.id)
        if record is None or self._client is None:
            return None
        started = time.perf_counter()
        try:
            _, data = await self.request(
                bytes.fromhex(record.secret), "GET", await self._record_url(record), "/telemetry",
                timeout=TELEMETRY_TIMEOUT_SEC,
            )
        except (BlockedAddressError, HTTPException, AuthError, WorkerUnreachable, WorkerTimeout) as exc:
            was_online = self._agent_online.get(node.id)
            self._agent_online[node.id] = False
            if was_online:
                await self.emit("agent_down", node.id, f"{record.hostname} is not answering ({exc})")
            return None
        if not self._agent_online.get(node.id):
            await self.emit("agent_up", node.id, f"{record.hostname} is answering again")
        self._note_reachable(node.id, (time.perf_counter() - started) * 1000)
        return data

    # ---------- SSH bootstrap ----------

    async def ssh_bootstrap(self, req: SSHBootstrapRequest) -> dict[str, Any]:
        """Install the worker on a peer over SSH using a freshly minted pairing token."""
        if not req.ssh_user or any(c in req.ssh_user for c in " \t\r\n@"):
            raise HTTPException(400, "ssh_user must be a bare username")
        lan_ip = self.controller_lan_ip()
        if not lan_ip:
            raise HTTPException(409, "Controller has no RFC1918 address; set mesh.controller_lan_ip")
        target_os = ""
        if req.node_id:
            peer = self.peers.get(req.node_id)
            if peer is None:
                raise HTTPException(404, f"Unknown node {req.node_id}")
            ip = peer.routes().get(req.transport) or (peer.lan_ips[0] if peer.lan_ips else None)
            if not ip:
                raise HTTPException(409, f"{peer.hostname} has no {req.transport} route")
            target_os = peer.os
        elif req.host:
            host, port = split_host_port(req.host)
            try:
                ip = (await resolve_allowed_host(host, port or 22))[0]
            except BlockedAddressError as exc:
                raise self._translate(exc) from exc
        else:
            raise HTTPException(400, "Provide node_id or host")

        token = self.issue_pairing_token()["token"]
        python = "python" if target_os == "windows" else "python3"
        remote = f"curl -s http://{lan_ip}:{self.mesh.bootstrap_port}/bootstrap.py | {python} - --token {token} --install"
        if req.transport == "tailscale":
            argv = [self.mesh.tailscale_binary, "ssh", f"{req.ssh_user}@{ip}", remote]
        else:
            # BatchMode keeps this non-interactive: key auth must already work, and an
            # unknown host key is an error rather than silently trusted.
            argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes",
                    f"{req.ssh_user}@{ip}", remote]
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.mesh.ssh_timeout_sec)
        except FileNotFoundError:
            raise HTTPException(503, f"{argv[0]} is not installed on the controller")
        except asyncio.TimeoutError:
            if proc:
                proc.kill()
                await proc.wait()
            raise HTTPException(504, f"SSH bootstrap timed out after {self.mesh.ssh_timeout_sec}s")
        rc = proc.returncode or 0
        return {
            "ok": rc == 0, "exit_code": rc, "target": f"{req.ssh_user}@{ip}", "command": remote,
            "stdout": stdout.decode(errors="replace")[-4000:], "stderr": stderr.decode(errors="replace")[-4000:],
        }

    # ---------- snapshot ----------

    def snapshot(self) -> dict[str, Any]:
        paired = []
        for record in self.mesh.paired_nodes:
            peer = self.peers.get(record.node_id)
            paired.append({
                **_public(record),
                "agent_online": self._agent_online.get(record.node_id, False),
                "rtt_ms": self._rtt.get(record.node_id),
                "reachable": peer.reachable if peer else {},
                "os": peer.os if peer else "", "direct": peer.direct if peer else None,
                "dns_name": peer.dns_name if peer else "",
            })
        return {
            "protocol": PROTOCOL_VERSION, "controller_id": self.mesh.controller_id[:8],
            "controller_lan_ip": self.controller_lan_ip(), "bootstrap_port": self.mesh.bootstrap_port,
            "mdns": self.mdns_available, "tailscale": self.tailscale_available, "tailscale_state": self._tailscale_state,
            "cluster_secret_configured": bool(self.mesh.cluster_secret),
            "kill_switch": {"allowed": list(ALLOWED_CIDRS)},
            "peers": [p.to_dict() for p in self.peers.values() if not p.paired],
            "paired": paired, "events": list(self._events)[-50:],
        }


# ===== HTTP surface =====

async def _kill_switch_guard(request: Request) -> None:
    """Inbound half of the air-gap for the node-management API."""
    if not is_allowed_address(request.client.host if request.client else ""):
        raise HTTPException(403, "Blocked by air-gap kill-switch")


def create_api_router(
    get_service: Callable[[], DiscoveryService | None],
    auth: Any = None,
    decorate: Callable[[DiscoveryService, dict[str, Any]], None] | None = None,
) -> APIRouter:
    """/api/nodes: pairing, interface switching, removal and worker control.

    `get_service` is lazy because the service is created in the app lifespan.
    `decorate` lets the host process attach live telemetry to the listing.
    """
    router = APIRouter(prefix="/api/nodes", dependencies=[Depends(_kill_switch_guard)] + ([Depends(auth)] if auth else []))

    def service() -> DiscoveryService:
        svc = get_service()
        if svc is None:
            raise HTTPException(503, "Discovery service is not running (is mesh.enabled false?)")
        return svc

    async def run(fn: Callable[[], Awaitable[Any]]) -> Any:
        svc = service()
        try:
            return await fn()
        except (BlockedAddressError, WorkerUnreachable, WorkerTimeout, AuthError) as exc:
            raise svc._translate(exc) from exc

    @router.get("")
    async def list_nodes() -> dict[str, Any]:
        svc = service()
        out = svc.snapshot()
        if decorate:
            decorate(svc, out)
        return out

    @router.post("/pairing-token")
    async def pairing_token() -> dict[str, Any]:
        return service().issue_pairing_token()

    @router.post("/pair")
    async def pair(req: PairRequest) -> dict[str, Any]:
        record = await run(lambda: service().pair(req))
        return {"ok": True, "node": _public(record)}

    @router.post("/auto-pair")
    async def auto_pair() -> dict[str, Any]:
        return await run(lambda: service().auto_pair())

    @router.post("/ssh-bootstrap")
    async def ssh_bootstrap(req: SSHBootstrapRequest) -> dict[str, Any]:
        return await run(lambda: service().ssh_bootstrap(req))

    @router.post("/{node_id}/probe")
    async def probe(node_id: str) -> dict[str, Any]:
        return await run(lambda: service().node_probe(node_id))

    @router.post("/{node_id}/switch-interface")
    async def switch_interface(node_id: str, req: SwitchRequest) -> dict[str, Any]:
        return {"ok": True, "node": _public(await run(lambda: service().switch_interface(node_id, req.transport)))}

    @router.delete("/{node_id}")
    async def unpair(node_id: str) -> dict[str, Any]:
        return await run(lambda: service().unpair(node_id))

    @router.post("/{node_id}/control")
    async def control(node_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return await run(lambda: service().control(node_id, body))

    @router.get("/{node_id}/models")
    async def models(node_id: str) -> dict[str, Any]:
        return await run(lambda: service().node_models(node_id))

    return router


def create_bootstrap_router() -> APIRouter:
    """Serves what a new machine needs to join: the bootstrap script and the worker itself."""
    router = APIRouter()
    worker_source = (PACKAGE_DIR / "worker_agent.py").read_text()
    # The bootstrap verifies its download against the hash of this exact copy of the daemon.
    bootstrap_source = (PACKAGE_DIR / "bootstrap.py").read_text().replace(
        "__WORKER_SHA256__", hashlib.sha256(worker_source.encode()).hexdigest(),
    )

    @router.get("/bootstrap.py", response_class=PlainTextResponse)
    async def bootstrap_script(request: Request) -> PlainTextResponse:
        # Wherever this server was reached from is where the worker must fetch its daemon.
        script = bootstrap_source.replace("__CONTROLLER_URL__", f"http://{request.headers.get('host', '')}")
        return PlainTextResponse(script, media_type="text/x-python")

    @router.get("/worker_agent.py", response_class=PlainTextResponse)
    async def worker_agent_source() -> PlainTextResponse:
        return PlainTextResponse(worker_source, media_type="text/x-python")

    return router


# ===== process-wide instance =====

_discovery: DiscoveryService | None = None


def get_discovery() -> DiscoveryService | None:
    return _discovery


def set_discovery(service: DiscoveryService | None) -> None:
    global _discovery
    _discovery = service


async def start_discovery(config: Config | None = None, *, on_change: TopologyCallback | None = None) -> DiscoveryService:
    global _discovery
    if _discovery is None:
        _discovery = DiscoveryService(config, on_change=on_change)
        await _discovery.start()
    return _discovery


async def stop_discovery() -> None:
    global _discovery
    service, _discovery = _discovery, None
    if service:
        await service.stop()
