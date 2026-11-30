#!/usr/bin/env python3
"""LM Link Swarm worker daemon.

Single-file FastAPI service that any Windows / Linux / macOS machine runs to
join the swarm. It advertises itself over mDNS (_lmlink-swarm._tcp.local.),
serves live GPU telemetry, and executes an allow-list of LM Studio CLI actions
on behalf of a paired controller.

Security model
    * Every /telemetry and /control request must carry an HMAC-SHA256 signature
      derived from a key the worker already holds: the bootstrap token it was
      started with (--token) or the per-node secret issued at pairing time.
      Unsigned, stale, replayed or tampered requests are rejected.
    * Only private addresses may talk to or be talked to by this daemon
      (RFC1918, Tailscale CGNAT, loopback). See ALLOWED_NETWORKS.
    * The control surface is a fixed allow-list of `lms` subcommands executed
      through argv (never a shell). It is not a remote shell.

This file is deliberately self-contained: a new machine only needs this one
file. The controller imports the wire-protocol primitives from this module
instead of keeping a second copy.

Usage
    python worker_agent.py --token <pairing-token> [--port 8765]

Optional mTLS (the controller presents a certificate signed by --tls-ca):
    python worker_agent.py --tls-cert server.pem --tls-key server.key --tls-ca ca.pem
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import platform
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

try:
    import psutil
except ImportError:  # optional: enables CPU/RAM metrics and better interface enumeration
    psutil = None  # type: ignore[assignment]

SERVICE_TYPE = "_lmlink-swarm._tcp.local."
PROTOCOL_VERSION = "1.0.0"
DEFAULT_PORT = 8765
DEFAULT_STATE_PATH = Path.home() / ".lmlink-swarm" / "worker.json"

# ===== WIRE PROTOCOL (shared with the controller) =====

MAX_SKEW_SEC = 30  # seconds a signed request may be older/newer than our clock
HEADER_KEY_ID = "X-Swarm-Key-Id"
HEADER_TIMESTAMP = "X-Swarm-Timestamp"
HEADER_NONCE = "X-Swarm-Nonce"
HEADER_SIGNATURE = "X-Swarm-Signature"


class AuthError(Exception):
    """A request failed authentication (signature, freshness, or replay)."""


def canonical_request(method: str, path: str, timestamp: str, nonce: str, body: bytes) -> bytes:
    return f"{method.upper()}\n{path}\n{timestamp}\n{nonce}\n{hashlib.sha256(body).hexdigest()}".encode()


def key_id(secret: bytes) -> str:
    """Public identifier for a key, derived so it reveals nothing about the key."""
    return hmac.new(secret, b"swarm-key-id", hashlib.sha256).hexdigest()[:16]


def derive_key(token: str) -> bytes:
    """Turn an opaque pairing/cluster token string into the HMAC key both sides use."""
    return hashlib.sha256(token.strip().encode()).digest()


def sign_payload(secret: bytes, method: str, path: str, timestamp: int, nonce: str, body: bytes) -> str:
    canon = canonical_request(method, path, str(timestamp), nonce, body)
    return hmac.new(secret, canon, hashlib.sha256).hexdigest()


def make_signed_headers(secret: bytes, method: str, path: str, body: bytes = b"", *, nonce: str | None = None) -> dict[str, str]:
    """Sign a request, or a response when `nonce` is the request's nonce (binds the two)."""
    timestamp = int(time.time())
    nonce = nonce or uuid.uuid4().hex
    return {
        HEADER_KEY_ID: key_id(secret),
        HEADER_TIMESTAMP: str(timestamp),
        HEADER_NONCE: nonce,
        HEADER_SIGNATURE: sign_payload(secret, method, path, timestamp, nonce, body),
    }


class ReplayCache:
    """Remembers nonces for one clock window so a captured request cannot be replayed."""

    def __init__(self, max_entries: int = 100_000):
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._max = max_entries

    def check_and_add(self, scope: str, nonce: str, now: float) -> bool:
        """Return True if (scope, nonce) was already seen within the window; otherwise record it."""
        while self._seen and next(iter(self._seen.values())) <= now:
            self._seen.popitem(last=False)
        entry = f"{scope}:{nonce}"
        replayed = entry in self._seen
        if not replayed:
            self._seen[entry] = now + MAX_SKEW_SEC
            while len(self._seen) > self._max:
                self._seen.popitem(last=False)
        return replayed


def verify_signed_headers(
    secret: bytes,
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes,
    *,
    now: float | None = None,
    replay: ReplayCache | None = None,
) -> None:
    """Raise AuthError unless the headers carry a fresh, unreplayed signature under `secret`."""
    h = {k.lower(): v for k, v in headers.items()}
    timestamp = h.get(HEADER_TIMESTAMP.lower(), "")
    nonce = h.get(HEADER_NONCE.lower(), "")
    signature = h.get(HEADER_SIGNATURE.lower(), "")
    if not timestamp or not nonce or not signature:
        raise AuthError("missing signature headers")
    if not re.fullmatch(r"[0-9a-f]{32,64}", nonce):
        raise AuthError("malformed nonce")
    if not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise AuthError("malformed signature")
    now = time.time() if now is None else now
    try:
        skew = abs(now - int(timestamp))
    except ValueError as exc:
        raise AuthError("malformed timestamp") from exc
    if skew > MAX_SKEW_SEC:
        raise AuthError(f"timestamp skew {skew:.0f}s exceeds {MAX_SKEW_SEC}s")
    expected = sign_payload(secret, method, path, int(timestamp), nonce, body)
    if not hmac.compare_digest(expected, signature):
        raise AuthError("bad signature")
    # Only a request that proved knowledge of the key may consume a nonce.
    if replay is not None and replay.check_and_add(key_id(secret), nonce, now):
        raise AuthError("replayed nonce")


# ===== AIR-GAP KILL-SWITCH =====
# The only networks any swarm traffic may ever touch. Everything else -
# public WAN, cloud metadata (169.254.169.254), NAT64, 6to4, Teredo - is
# hard-blocked with no configuration override.
ALLOWED_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale CGNAT
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),  # ULA, covers Tailscale's fd7a:115c:a1e0::/48
    ipaddress.ip_network("fe80::/10"),
)
ALLOWED_CIDRS: tuple[str, ...] = tuple(str(n) for n in ALLOWED_NETWORKS)


class BlockedAddressError(ValueError):
    """An address or host falls outside the air-gap allow-list."""


def canonical_ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Parse an address, unwrapping IPv4-embedded IPv6 forms (mapped, 6to4, Teredo).

    The embedded IPv4 address is what the address actually denotes, so it is
    what the allow-list must judge: ::ffff:8.8.8.8 is public, not IPv6-local.
    Teredo addresses are always rejected because they embed the client's public IPv4.
    """
    ip = ipaddress.ip_address(text.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
        elif ip.teredo is not None:
            raise ValueError("Teredo addresses are not allowed")
    return ip


def is_allowed_address(address: str) -> bool:
    """True iff `address` is RFC1918, Tailscale CGNAT, or loopback. Unit-testable."""
    try:
        ip = canonical_ip(address)
    except ValueError:
        return False
    return any(ip in net for net in ALLOWED_NETWORKS)


def split_host_port(host: str, port: int | str | None = None) -> tuple[str, int | None]:
    """Split "host[:port]" or "[v6]:port"; raises BlockedAddressError on malformed input."""
    if not host or any(c in host for c in "/?#@ \t\r\n\\"):
        raise BlockedAddressError(f"invalid host: {host!r}")
    if host.startswith("["):
        host, _, rest = host[1:].partition("]")
        if rest.startswith(":"):
            port = rest[1:]
    elif host.count(":") == 1:
        host, port = host.split(":", 1)
    if port in (None, ""):
        return host, None
    if not re.fullmatch(r"[0-9]{1,5}", str(port)):
        raise BlockedAddressError(f"invalid port: {port!r}")
    port_int = int(port)
    if not 1 <= port_int <= 65535:
        raise BlockedAddressError(f"port out of range: {port_int}")
    return host, port_int


async def resolve_allowed_host(host: str, port: int | None = None) -> list[str]:
    """Resolve `host` and return its IPs, all of which must be allow-listed.

    Every resolved address is checked so a name with a mixed public/private
    answer is rejected outright, and callers connect to the returned IPs rather
    than re-resolving (closing the DNS-rebinding window).
    """
    try:
        if not is_allowed_address(host):
            raise BlockedAddressError(f"address {host} is outside the air-gap allow-list")
        return [str(canonical_ip(host))]
    except ValueError as literal_error:
        if re.fullmatch(r"[0-9.]+", host) or ":" in host:
            raise BlockedAddressError(f"address {host} is outside the air-gap allow-list") from literal_error
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port or 0, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as exc:
        raise BlockedAddressError(f"cannot resolve {host}: {exc}") from exc
    addrs = list(dict.fromkeys(info[4][0].split("%", 1)[0] for info in infos))
    blocked = [a for a in addrs if not is_allowed_address(a)]
    if not addrs or blocked:
        raise BlockedAddressError(f"{host} resolves outside the air-gap allow-list: {blocked or addrs}")
    return addrs


async def allowed_url(host: str, port: int, path: str = "", scheme: str = "http") -> str:
    """Build a URL pinned to a validated address of `host`. Raises BlockedAddressError."""
    host, resolved_port = split_host_port(host, port)
    port = resolved_port or port
    if port is None:
        raise BlockedAddressError("a port is required")
    ip = (await resolve_allowed_host(host, port))[0]
    bracketed = f"[{ip}]" if ":" in ip else ip
    return f"{scheme}://{bracketed}:{port}{path}"


# ===== STRUCTURED LOGGING =====

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info).splitlines()[-1]
        return json.dumps(payload, default=str)


def log(event: str, level: int = logging.INFO, **fields: Any) -> None:
    logging.getLogger("swarm.worker").log(level, event, extra={"event": event, "fields": fields})


def _setup_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


# ===== CONFIGURATION KNOBS =====

@dataclass
class WorkerConfig:
    port: int = DEFAULT_PORT
    host: str = "0.0.0.0"
    name: str = ""
    token: str = ""  # bootstrap / cluster pairing token
    state_path: Path = DEFAULT_STATE_PATH
    mdns: bool = True
    lm_binary: str = ""
    lm_bind: str = "0.0.0.0"  # address `lms server start` binds; 0.0.0.0 exposes it to LAN + mesh
    lm_port: int = 1234
    lm_load_timeout_sec: float = 240.0
    sample_interval_sec: float = 2.0  # GPU sampling cadence
    lm_poll_interval_sec: float = 5.0  # `lms ps` cadence; 0 disables
    tls_cert: str = ""
    tls_key: str = ""
    tls_ca: str = ""

    @property
    def tls(self) -> bool:
        return bool(self.tls_cert and self.tls_key)


# ===== HARDWARE SAMPLING =====

@dataclass
class GPU:
    id: str
    index: int
    name: str
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    temperature_c: float | None = None
    power_watts: float | None = None
    utilization_pct: float | None = None
    source: str = "none"


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise RuntimeError(f"{cmd[0]} is not installed")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} timed out after {timeout}s")


def _opt(fn: Callable[[], Any]) -> float | None:
    try:
        value = float(fn())
        return value if value == value else None  # NaN
    except Exception:
        return None


def _num(text: str) -> float | None:
    text = text.strip()
    if text in ("", "-", "N/A") or text.startswith("["):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _sample_pynvml() -> list[GPU]:
    import pynvml

    pynvml.nvmlInit()
    gpus = []
    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = raw_name.decode(errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        gpus.append(GPU(
            id=f"gpu{index}", index=index, name=name,
            vram_total_gb=mem.total / 2**30, vram_used_gb=mem.used / 2**30, vram_free_gb=mem.free / 2**30,
            temperature_c=_opt(lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)),
            power_watts=_opt(lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0),
            utilization_pct=_opt(lambda: pynvml.nvmlDeviceGetUtilizationRates(handle).gpu),
            source="pynvml",
        ))
    if not gpus:
        raise RuntimeError("pynvml sees no GPUs")
    return gpus


_NVSMI_QUERY = "index,name,temperature.gpu,power.draw,memory.used,memory.total,memory.free,utilization.gpu"


def _sample_nvidia_smi() -> list[GPU]:
    out = _run(["nvidia-smi", f"--query-gpu={_NVSMI_QUERY}", "--format=csv,noheader,nounits"], timeout=8)
    gpus = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8 or _num(parts[0]) is None:
            continue
        total_mb, used_mb = _num(parts[5]), _num(parts[4])
        if total_mb is None or used_mb is None:
            continue
        index = int(_num(parts[0]))
        gpus.append(GPU(
            id=f"gpu{index}", index=index, name=parts[1],
            vram_total_gb=total_mb / 1024, vram_used_gb=used_mb / 1024, vram_free_gb=max(total_mb - used_mb, 0) / 1024,
            temperature_c=_num(parts[2]), power_watts=_num(parts[3]), utilization_pct=_num(parts[7]),
            source="nvidia-smi",
        ))
    if not gpus:
        raise RuntimeError(out.stderr.strip() or "nvidia-smi returned no GPUs")
    return gpus


def _rocm_field(entry: dict[str, Any], *patterns: str) -> float | None:
    for key, value in entry.items():
        lowered = key.lower()
        if isinstance(value, dict):
            value = value.get("value")
        if isinstance(value, (int, float, str)) and all(p in lowered for p in patterns):
            return _num(str(value))
    return None


def _sample_rocm_smi() -> list[GPU]:
    out = _run(["rocm-smi", "--showmemuse", "--showmeminfo", "vram", "--showtemp", "--showpower", "--showuse", "--json"], timeout=8)
    gpus = []
    for key, raw in json.loads(out.stdout).items():
        if not key.startswith("card"):
            continue
        entry = raw[0] if isinstance(raw, list) else raw
        if not isinstance(entry, dict):
            continue
        index = int(key[4:] or 0)
        total = _rocm_field(entry, "vram", "total") or _rocm_field(entry, "mem", "total")
        used = _rocm_field(entry, "vram", "used") or _rocm_field(entry, "mem", "used")
        if total is None or used is None:
            continue
        if total > 4096:  # reported in MB rather than GB
            total, used = total / 1024, used / 1024
        gpus.append(GPU(
            id=f"gpu{index}", index=index, name=f"AMD card{index}",
            vram_total_gb=total, vram_used_gb=used, vram_free_gb=max(total - used, 0),
            temperature_c=_rocm_field(entry, "temp"),
            power_watts=_rocm_field(entry, "power") or _rocm_field(entry, "w"),
            utilization_pct=_rocm_field(entry, "gpu", "use"),
            source="rocm-smi",
        ))
    if not gpus:
        raise RuntimeError("rocm-smi returned no GPUs")
    return gpus


def _sample_apple() -> list[GPU]:
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=20)
    displays = json.loads(out.stdout).get("SPDisplaysDataType", [])
    model = next((d.get("sppci_model") for d in displays if d.get("sppci_model")), platform.machine())
    total_gb = int(_run(["sysctl", "-n", "hw.memsize"], timeout=5).stdout.strip() or 0) / 2**30
    if not total_gb:
        raise RuntimeError("cannot read unified memory size")
    # Unified memory has no public per-process GPU counter, so used/free are left at zero.
    return [GPU("gpu0", 0, str(model), total_gb, 0.0, total_gb, source="apple")]


# Backends in order of preference.
SAMPLERS: tuple[tuple[str, Callable[[], list[GPU]]], ...] = (
    ("pynvml", _sample_pynvml),
    ("nvidia-smi", _sample_nvidia_smi),
    ("rocm-smi", _sample_rocm_smi),
    ("apple", _sample_apple),
)
REDETECT_AFTER_FAILURES = 5


def short_gpu_name(gpus: list[GPU]) -> str:
    if not gpus:
        return "CPU"
    names = sorted({re.sub(r"^(NVIDIA |AMD |Apple )?(Radeon |GeForce )?", "", g.name).strip() for g in gpus})
    label = "+".join(names)[:48]
    return f"{label} x{len(gpus)}" if len(names) == 1 and len(gpus) > 1 else label


class Sampler:
    """Refreshes hardware metrics off the event loop and serves the latest snapshot."""

    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sampler")
        self._busy = threading.Lock()
        self.gpus: list[GPU] = []
        self.source = "none"
        self.last_sample = 0.0
        self.errors = 0

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(loop.run_in_executor(self._executor, self.refresh), timeout=25)
        except Exception as exc:  # a slow or failed first sample must not block startup
            log("sampler.first_sample_failed", level=logging.WARNING, error=str(exc))

    def stop(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def tick(self) -> None:
        """Kick a background refresh; returns immediately if one is already running."""
        if not self._busy.acquire(blocking=False):
            return
        try:
            future = asyncio.get_running_loop().run_in_executor(self._executor, self._sample)
        except RuntimeError:
            self._busy.release()
            return
        future.add_done_callback(lambda f: f.exception())

    def _sample(self) -> None:
        try:
            self.refresh()
        finally:
            self._busy.release()

    def refresh(self) -> None:
        self.last_sample = time.time()
        self.gpus, self.source = self._detect_and_sample()

    def _detect_and_sample(self) -> tuple[list[GPU], str]:
        # Stick with the working backend; after repeated failures probe the whole
        # list again so a driver that loads late is still picked up.
        backends = SAMPLERS if self.errors >= REDETECT_AFTER_FAILURES or self.source == "none" else self._current()
        for name, sampler in backends:
            try:
                gpus = sampler()
                self.errors = 0
                return gpus, name
            except Exception:
                self.errors += 1
        return [], "cpu"

    def _current(self) -> tuple[tuple[str, Callable[[], list[GPU]]], ...]:
        current = next((entry for entry in SAMPLERS if entry[0] == self.source), None)
        return (current,) if current else SAMPLERS


# ===== LM STUDIO ADAPTER =====

class LMStudio:
    """Runs an allow-list of `lms` commands. Never a shell; never arbitrary argv."""

    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self.binary = cfg.lm_binary or os.environ.get("LMS_BINARY") or self._locate()
        self._lock = asyncio.Lock()

    @staticmethod
    def _locate() -> str:
        found = shutil.which("lms")
        if found:
            return found
        candidate = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
        return str(candidate) if candidate.exists() else ""

    @property
    def installed(self) -> bool:
        return bool(self.binary)

    async def _call(self, args: list[str], timeout: float = 20.0) -> tuple[int, str, str]:
        if not self.installed:
            raise FileNotFoundError("LM Studio CLI (lms) not found on this machine")
        # LM Studio's CLI is not designed for concurrent commands: one at a time.
        async with self._lock:
            proc = await asyncio.create_subprocess_exec(
                self.binary, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            log("lms.exec", level=logging.DEBUG, args=args)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
                raise TimeoutError(f"lms {args[0]} timed out after {timeout:.0f}s")
        return proc.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")

    @staticmethod
    def _json(stdout: str) -> Any:
        start = min((i for i in (stdout.find("["), stdout.find("{")) if i >= 0), default=-1)
        return json.loads(stdout[start:]) if start >= 0 else None

    @staticmethod
    def _summarize(model: dict[str, Any]) -> dict[str, Any]:
        quant = model.get("quantization")
        return {
            "model_key": model.get("modelKey"),
            "identifier": model.get("identifier") or model.get("modelKey"),
            "display_name": model.get("displayName"),
            "params": model.get("paramsString"),
            "size_gb": round((model.get("sizeBytes") or 0) / 2**30, 2),
            "type": model.get("type", "llm"),
            "variants": model.get("variants") or [],
            "quantization": quant.get("name") if isinstance(quant, dict) else quant,
            "context_length": model.get("contextLength"),
        }

    async def status(self) -> dict[str, Any]:
        rc, out, _ = await self._call(["server", "status", "--json"])
        server = self._json(out) if rc == 0 and out.strip() else None
        if not isinstance(server, dict):
            rc, text, _ = await self._call(["server", "status"])
            server = {"running": rc == 0 and "is running" in text.lower()}
        rc, out, _ = await self._call(["ps", "--json"])
        loaded = [self._summarize(m) for m in (self._json(out) or [])] if rc == 0 else []
        return {"server": server, "loaded": loaded}

    async def available(self) -> list[dict[str, Any]]:
        rc, out, err = await self._call(["ls", "--json"])
        if rc != 0:
            raise RuntimeError(err.strip() or out.strip() or f"lms ls exited {rc}")
        return [self._summarize(m) for m in (self._json(out) or []) if isinstance(m, dict)]

    @staticmethod
    def _positional(value: Any, name: str) -> str:
        # Positional argv values must not be parseable as flags or span lines.
        if not isinstance(value, str) or not value or value.startswith("-") or len(value) > 512:
            raise ValueError(f"invalid {name}")
        if any(ord(c) < 32 for c in value):
            raise ValueError(f"invalid {name}")
        return value

    async def server_start(self) -> dict[str, Any]:
        rc, out, err = await self._call(["server", "start", "--bind", self.cfg.lm_bind, "--port", str(self.cfg.lm_port)], 60)
        if rc != 0 and "already" not in (out + err).lower():
            raise RuntimeError(err.strip() or out.strip() or f"lms server start exited {rc}")
        return {"bind": self.cfg.lm_bind, "port": self.cfg.lm_port, "output": (out or err).strip()[-400:]}

    async def server_stop(self) -> dict[str, Any]:
        rc, out, err = await self._call(["server", "stop"], 30)
        if rc != 0:
            raise RuntimeError(err.strip() or out.strip() or f"lms server stop exited {rc}")
        return {"output": out.strip()[-400:]}

    async def load(self, params: dict[str, Any]) -> dict[str, Any]:
        args = ["load", "-y", self._positional(params.get("model"), "model")]
        offload = params.get("gpu")
        if offload is not None:
            offload = str(offload)
            if offload not in ("off", "max"):
                offload = str(float(offload))
                if not 0.0 <= float(offload) <= 1.0:
                    raise ValueError("gpu must be off, max, or a ratio between 0 and 1")
            args += ["--gpu", offload]
        for flag, key in (("-c", "context_length"), ("--ttl", "ttl_sec"), ("--identifier", "identifier")):
            if params.get(key) is not None:
                args += [flag, self._positional(str(params[key]), key)]
        rc, out, err = await self._call(args, self.cfg.lm_load_timeout_sec)
        if rc != 0:
            raise RuntimeError(err.strip() or out.strip()[-400:] or f"lms load exited {rc}")
        rc, out, _ = await self._call(["ps", "--json"])
        loaded = [m.get("identifier") or m.get("modelKey") for m in (self._json(out) or [])] if rc == 0 else []
        return {"model": params.get("model"), "loaded": loaded}

    async def unload(self, params: dict[str, Any]) -> dict[str, Any]:
        args = ["unload", "--all"] if params.get("all") else ["unload", self._positional(params.get("model"), "model")]
        rc, out, err = await self._call(args, 60)
        if rc != 0:
            raise RuntimeError(err.strip() or out.strip() or f"lms unload exited {rc}")
        return {"output": out.strip()[-400:]}

    async def link(self, params: dict[str, Any]) -> dict[str, Any]:
        command = params.get("command", "status")
        if command not in ("status", "enable", "disable"):
            raise ValueError("link command must be status, enable, or disable")
        rc, out, err = await self._call(["link", command], 30)
        return {"command": command, "ok": rc == 0, "output": (out or err).strip()[-1500:]}

    async def dispatch(self, action: str, params: dict[str, Any]) -> Any:
        handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "server_start": lambda p: self.server_start(),
            "server_stop": lambda p: self.server_stop(),
            "status": lambda p: self.status(),
            "load": self.load,
            "unload": self.unload,
            "link": self.link,
        }
        if action not in handlers:
            raise ValueError(f"unsupported action {action!r}")
        return await handlers[action](params)


# ===== DAEMON =====

@dataclass
class WorkerState:
    machine_id: str = ""
    node_secret: str | None = None  # hex; issued by the controller at pairing time
    controller_id: str | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2))
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "WorkerState":
        try:
            data = json.loads(path.read_text())
            return cls(machine_id=str(data.get("machine_id", "")), node_secret=data.get("node_secret"),
                       controller_id=data.get("controller_id"))
        except (OSError, ValueError, AttributeError):
            return cls()


def _cpu_percent() -> float | None:
    return psutil.cpu_percent(interval=None) if psutil else None


def _memory_gb() -> tuple[float | None, float | None]:
    if psutil:
        vm = psutil.virtual_memory()
        return round((vm.total - vm.available) / 2**30, 2), round(vm.total / 2**30, 2)
    try:
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        total = pages * page_size / 2**30
        return None, round(total, 2)
    except (ValueError, AttributeError, OSError):
        return None, None


class WorkerDaemon:
    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self.hostname = (cfg.name or socket.gethostname()).split(".", 1)[0]
        self.state = WorkerState.load(cfg.state_path)
        if not self.state.machine_id:
            self.state.machine_id = uuid.uuid4().hex
            self.state.save(cfg.state_path)
        self.bootstrap_key = derive_key(cfg.token) if cfg.token.strip() else None
        self.sampler = Sampler(cfg)
        self.lm = LMStudio(cfg)
        self.advertiser: Advertiser | None = None
        self._replay = ReplayCache()
        self._lm_status: dict[str, Any] = {"server": None, "loaded": []}
        self._lm_checked = 0.0

    # --- authentication ---

    def _key_for(self, headers: Mapping[str, str]) -> bytes | None:
        kid = {k.lower(): v for k, v in headers.items()}.get(HEADER_KEY_ID.lower())
        if not kid:
            return None
        candidates = [bytes.fromhex(self.state.node_secret)] if self.state.node_secret else []
        if self.bootstrap_key:
            candidates.append(self.bootstrap_key)
        for secret in candidates:
            if hmac.compare_digest(key_id(secret), kid):
                return secret
        return None

    async def authenticate(self, request: Request, body: bytes) -> bytes | None:
        """Return the verified key for a request, or None if it must be rejected with 401."""
        if not is_allowed_address(request.client.host if request.client else ""):
            return None
        key = self._key_for(request.headers)
        if key is None:
            return None
        try:
            verify_signed_headers(key, request.method, request.url.path, request.headers, body, replay=self._replay)
        except AuthError as exc:
            log("request.rejected", level=logging.WARNING, path=request.url.path, reason=str(exc))
            return None
        return key

    def _is_node_key(self, key: bytes) -> bool:
        return bool(self.state.node_secret) and hmac.compare_digest(key, bytes.fromhex(self.state.node_secret))

    # --- endpoints ---

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok", "service": "lmlink-swarm", "version": PROTOCOL_VERSION,
            "node_id": self.state.machine_id, "hostname": self.hostname, "port": self.cfg.port,
            "paired": bool(self.state.node_secret),
            "controller": (self.state.controller_id or "")[:8],
            "gpu": short_gpu_name(self.sampler.gpus),
            "vram_total_gb": round(sum(g.vram_total_gb for g in self.sampler.gpus), 1),
            "accelerator": self.sampler.source,
        }

    def telemetry(self) -> dict[str, Any]:
        gpus = self.sampler.gpus
        age = time.time() - self.sampler.last_sample
        temps = [g.temperature_c for g in gpus if g.temperature_c is not None]
        powers = [g.power_watts for g in gpus if g.power_watts is not None]
        utils = [g.utilization_pct for g in gpus if g.utilization_pct is not None]
        health = "ok"
        if not gpus:
            health = "unknown"
        elif age > max(30.0, self.cfg.sample_interval_sec * 10):
            health = "degraded"
        elif temps and max(temps) >= 85:
            health = "critical"
        elif temps and max(temps) >= 80:
            health = "degraded"
        ram_used, ram_total = _memory_gb()
        return {
            "node_id": self.state.machine_id,
            "hostname": self.hostname,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "health": health,
            "sample_age_sec": round(age, 1),
            "accelerator": self.sampler.source,
            "gpus": [asdict(g) for g in gpus],
            "gpu_name": short_gpu_name(gpus),
            "vram_total_gb": round(sum(g.vram_total_gb for g in gpus), 2),
            "vram_used_gb": round(sum(g.vram_used_gb for g in gpus), 2),
            "vram_free_gb": round(sum(g.vram_free_gb for g in gpus), 2),
            "temperature_c": round(max(temps), 1) if temps else None,
            "power_watts": round(sum(powers), 1) if powers else None,
            "utilization_pct": round(sum(utils) / len(utils), 1) if utils else None,
            "cpu_percent": _cpu_percent(),
            "ram_used_gb": ram_used,
            "ram_total_gb": ram_total,
            "lm": self._lm_status,
            "loaded_models": [m.get("identifier") or m.get("model_key") for m in self._lm_status.get("loaded", [])],
        }

    async def poll_lm(self, force: bool = False) -> None:
        if not self.cfg.lm_poll_interval_sec or not self.lm.installed:
            return
        if not force and time.time() - self._lm_checked < self.cfg.lm_poll_interval_sec:
            return
        self._lm_checked = time.time()
        try:
            self._lm_status = await self.lm.status()
        except Exception as exc:
            self._lm_status = {"server": None, "loaded": [], "error": str(exc)}

    async def handle_control(self, body: dict[str, Any], key: bytes) -> tuple[int, dict[str, Any], bytes | None]:
        """Returns (status, payload, response_key). response_key signs the reply."""
        action = str(body.get("action", ""))
        # The bootstrap token only ever proves eligibility to pair; acting on the
        # machine requires the per-node secret issued at pairing time.
        if action != "pair" and not self._is_node_key(key):
            return 403, {"ok": False, "error": f"action {action!r} requires the node pairing secret"}, key
        params = {k: v for k, v in body.items() if k != "action"}
        try:
            if action == "pair":
                return await self._pair(params)
            if action == "unpair":
                return self._unpair()
            if action == "status":
                await self.poll_lm(force=True)
                try:
                    available = await self.lm.available()
                except Exception as exc:
                    available = [{"error": str(exc)}]
                result = {**self._lm_status, "available": available, "lms_installed": self.lm.installed}
            else:
                result = await self.lm.dispatch(action, params)
                await self.poll_lm(force=True)
            return 200, {"ok": True, "action": action, "result": result}, key
        except (ValueError, FileNotFoundError) as exc:
            return 400, {"ok": False, "error": str(exc)}, key
        except TimeoutError as exc:
            return 504, {"ok": False, "error": str(exc)}, key
        except Exception as exc:
            log("control.failed", level=logging.ERROR, action=action, error=str(exc))
            return 500, {"ok": False, "error": str(exc)}, key

    async def _pair(self, params: dict[str, Any]) -> tuple[int, dict[str, Any], bytes | None]:
        secret_hex = str(params.get("secret", "")).strip().lower()
        try:
            secret = bytes.fromhex(secret_hex)
            valid = len(secret) >= 16
        except ValueError:
            valid = False
        if not valid:
            return 400, {"ok": False, "error": "secret must be hex, at least 16 bytes"}, None
        self.state.node_secret = secret_hex
        self.state.controller_id = str(params.get("controller_id", ""))[:128] or None
        self.state.save(self.cfg.state_path)
        if self.advertiser:
            await self.advertiser.refresh()
        log("paired", controller_id=self.state.controller_id)
        return 200, {"ok": True, "action": "pair", "result": {"node_id": self.state.machine_id, "hostname": self.hostname}}, secret

    def _unpair(self) -> tuple[int, dict[str, Any], bytes | None]:
        old = bytes.fromhex(self.state.node_secret)
        self.state.node_secret = None
        self.state.controller_id = None
        self.state.save(self.cfg.state_path)
        self._replay = ReplayCache()
        log("unpaired")
        return 200, {"ok": True, "action": "unpair"}, old

    async def maintenance(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.sample_interval_sec)
            await self.sampler.tick()
            await self.poll_lm()


# ===== mDNS ADVERTISEMENT =====

VIRTUAL_IFACE = re.compile(r"^(docker|br-|veth|virbr|zt|tailscale|tun|tap|utun|lo\d*$|vEthernet|WSL|meta|csc|nm-|flt|llw)", re.I)
TSNET = ipaddress.ip_network("100.64.0.0/10")


def local_addresses() -> tuple[list[str], str | None]:
    """Return (LAN IPv4 addresses, Tailscale IPv4 or None), filtered by the kill-switch."""
    lan: list[str] = []
    tailscale = None
    if psutil:
        try:
            stats = psutil.net_if_stats()
            for iface, addrs in psutil.net_if_addrs().items():
                for addr in addrs:
                    if addr.family != socket.AF_INET or not is_allowed_address(addr.address) or addr.address.startswith("127."):
                        continue
                    if iface in stats and not stats[iface].isup:
                        continue
                    if ipaddress.ip_address(addr.address) in TSNET:
                        tailscale = tailscale or addr.address
                    elif not VIRTUAL_IFACE.match(iface):
                        lan.append(addr.address)
        except Exception:
            pass
    if not lan:
        # Source address of the default route; connect() on a UDP socket sends nothing.
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("10.255.255.255", 1))
                ip = probe.getsockname()[0]
            if is_allowed_address(ip) and not ip.startswith("127.") and ipaddress.ip_address(ip) not in TSNET:
                lan.append(ip)
        except OSError:
            pass
    return lan, tailscale


class Advertiser:
    def __init__(self, cfg: WorkerConfig, daemon: WorkerDaemon):
        self.cfg = cfg
        self.daemon = daemon
        self._zc = None
        self._info = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mdns")
        self.available = False

    def txt(self) -> dict[str, str]:
        lan, tailscale = local_addresses()
        gpus = self.daemon.sampler.gpus
        state = self.daemon.state
        return {
            "id": state.machine_id,
            "hn": self.daemon.hostname[:63],
            "lan": ",".join(lan)[:120],
            "tsip": tailscale or "",
            "gpu": short_gpu_name(gpus),
            "vram": f"{sum(g.vram_total_gb for g in gpus):.1f}",
            "port": str(self.cfg.port),
            "paired": "1" if state.node_secret else "0",
            "ctl": (state.controller_id or "")[:8],
            "ver": PROTOCOL_VERSION,
            "pl": platform.system().lower(),
        }

    async def start(self) -> None:
        if not self.cfg.mdns:
            return
        try:
            from zeroconf import Zeroconf
        except ImportError:
            log("mdns.unavailable", level=logging.WARNING, hint="pip install zeroconf (manual pairing still works)")
            return
        self._zc = Zeroconf()
        await self.refresh()
        self.available = True

    async def refresh(self) -> None:
        """(Re-)publish the service record. Call after any change to the advertised facts."""
        if self._zc:
            await asyncio.get_running_loop().run_in_executor(self._executor, self._publish)

    def _publish(self) -> None:
        from zeroconf import ServiceInfo

        if self._info:
            with contextlib.suppress(Exception):
                self._zc.unregister_service(self._info)
        txt = self.txt()
        lan, _ = local_addresses()
        self._info = ServiceInfo(
            SERVICE_TYPE,
            f"{self.daemon.state.machine_id}.{SERVICE_TYPE}",
            addresses=[socket.inet_aton(ip) for ip in (lan or ["127.0.0.1"])],
            port=self.cfg.port,
            properties={k: v.encode() for k, v in txt.items() if v != ""},
            server=f"{txt['hn']}.local.",
        )
        self._zc.register_service(self._info)
        log("mdns.advertised", **txt)

    async def stop(self) -> None:
        if self._zc:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(self._executor, self._zc.close), timeout=5)
        self._executor.shutdown(wait=False)


# ===== FASTAPI APP =====

def _json_response(
    status: int, payload: dict[str, Any], method: str, path: str, key: bytes | None, request: Request,
) -> Response:
    body = json.dumps(payload, separators=(",", ":")).encode()
    # Rejections are never signed: signing attacker-triggered bodies would turn
    # the daemon into a signature oracle.
    headers = {}
    if key and status != 401:
        headers = make_signed_headers(key, method, path, body, nonce=request.headers.get(HEADER_NONCE, ""))
    return Response(body, status_code=status, media_type="application/json", headers=headers)


def build_app(daemon: WorkerDaemon) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await daemon.sampler.start()
        daemon.advertiser = Advertiser(daemon.cfg, daemon)
        await daemon.advertiser.start()
        task = asyncio.create_task(daemon.maintenance())
        scheme = "https" if daemon.cfg.tls else "http"
        log("worker.started", url=f"{scheme}://{daemon.cfg.host}:{daemon.cfg.port}", **daemon.health(),
            lm_binary=daemon.lm.binary or None, mdns=daemon.advertiser.available)
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await daemon.advertiser.stop()
            daemon.sampler.stop()
            log("worker.stopped")

    app = FastAPI(title="LM Link Swarm Worker", version=PROTOCOL_VERSION, lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def kill_switch(request: Request, call_next):
        # Inbound half of the air-gap: refuse anything that is not LAN, mesh or loopback.
        if not is_allowed_address(request.client.host if request.client else ""):
            return JSONResponse({"detail": "blocked by air-gap kill-switch"}, status_code=403)
        return await call_next(request)

    @app.get("/health")
    async def health():
        return daemon.health()

    @app.get("/telemetry")
    async def telemetry(request: Request):
        key = await daemon.authenticate(request, b"")
        if key is None:
            return _json_response(401, {"ok": False, "error": "unauthorized"}, "GET", request.url.path, None, request)
        await daemon.sampler.tick()
        # A controller pairs within seconds of startup; make sure the LM server port is already known.
        if not isinstance(daemon._lm_status.get("server"), dict):
            await daemon.poll_lm(force=True)
        return _json_response(200, {"ok": True, **daemon.telemetry()}, "GET", request.url.path, key, request)

    @app.post("/control")
    async def control(request: Request):
        body = await request.body()
        key = await daemon.authenticate(request, body)
        if key is None:
            return _json_response(401, {"ok": False, "error": "unauthorized"}, "POST", request.url.path, None, request)
        try:
            payload = json.loads(body or b"{}")
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            return _json_response(400, {"ok": False, "error": "body must be a JSON object"}, "POST", request.url.path, key, request)
        status, result, response_key = await daemon.handle_control(payload, key)
        return _json_response(status, result, "POST", request.url.path, response_key or key, request)

    return app


# ===== CLI =====

def parse_args(argv: list[str] | None = None) -> tuple[WorkerConfig, bool, str]:
    p = argparse.ArgumentParser(description="LM Link Swarm worker daemon")
    p.add_argument("--token", default=os.environ.get("SWARM_PAIRING_TOKEN", ""), help="pairing token from the controller HUD")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--name", default="", help="hostname to advertise (default: OS hostname)")
    p.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH, help="where the machine id and pairing secret live")
    p.add_argument("--no-mdns", action="store_true", help="skip mDNS (manual and Tailscale pairing still work)")
    p.add_argument("--lm-binary", default="", help="path to the LM Studio CLI (default: auto-detect)")
    p.add_argument("--lm-bind", default="0.0.0.0", help="address `lms server start` binds")
    p.add_argument("--lm-port", type=int, default=1234)
    p.add_argument("--lm-load-timeout", type=float, default=240.0)
    p.add_argument("--sample-interval", type=float, default=2.0)
    p.add_argument("--lm-poll-interval", type=float, default=5.0, help="seconds between `lms ps` polls; 0 disables")
    p.add_argument("--tls-cert", default="", help="server certificate (optional mTLS)")
    p.add_argument("--tls-key", default="", help="server key (optional mTLS)")
    p.add_argument("--tls-ca", default="", help="CA of accepted client certificates; setting this requires them")
    p.add_argument("--reset", action="store_true", help="clear pairing state and exit")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args(argv)
    cfg = WorkerConfig(
        port=a.port, host=a.host, name=a.name, token=a.token, state_path=Path(a.state), mdns=not a.no_mdns,
        lm_binary=a.lm_binary, lm_bind=a.lm_bind, lm_port=a.lm_port, lm_load_timeout_sec=a.lm_load_timeout,
        sample_interval_sec=a.sample_interval, lm_poll_interval_sec=a.lm_poll_interval,
        tls_cert=a.tls_cert, tls_key=a.tls_key, tls_ca=a.tls_ca,
    )
    return cfg, a.reset, a.log_level


def main(argv: list[str] | None = None) -> int:
    cfg, reset, log_level = parse_args(argv)
    _setup_logging(log_level)
    if reset:
        WorkerState(machine_id=WorkerState.load(cfg.state_path).machine_id).save(cfg.state_path)
        log("pairing_state_cleared", path=str(cfg.state_path))
        return 0
    daemon = WorkerDaemon(cfg)

    import uvicorn

    tls_kwargs: dict[str, Any] = {}
    if cfg.tls:
        tls_kwargs = {"ssl_certfile": cfg.tls_cert, "ssl_keyfile": cfg.tls_key}
        if cfg.tls_ca:
            tls_kwargs.update(ssl_ca_certs=cfg.tls_ca, ssl_cert_reqs=ssl.CERT_REQUIRED)
    uvicorn.run(build_app(daemon), host=cfg.host, port=cfg.port, log_level="warning", access_log=False, **tls_kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
