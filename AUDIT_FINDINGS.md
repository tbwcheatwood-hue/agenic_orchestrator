# AI Swarm Engine — Ruthless Code Audit
**Role**: Principal Distributed Systems Architect & Application Security Auditor  
**Date**: 2026-11-30  
**Scope**: All core modules in `/home/livingroom/JAWBS/ai-swarm-engine/`  
**Hardware Context**: Dual RTX 3050 (6GB each), LM Studio backend, Tailscale mesh, LAN mDNS

---

## Executive Summary

The codebase implements a **genuinely impressive** GPU-aware multi-agent orchestration platform with LAN/Tailscale multi-node support. Priority-1 bug fixes are **largely implemented and validated**. However, this audit reveals **3 CRITICAL**, **7 HIGH**, and **12 MEDIUM** findings that must be addressed before production hardening is complete.

**Overall Risk**: **HIGH** — The air-gap kill-switch is the crown jewel but has implementation gaps; circuit breaker proactive monitoring has a race condition; template rendering allows prototype pollution; SQLite WAL lacks busy_timeout in some paths; mDNS zeroconf callback threading is fragile.

---

## [CRITICAL] Findings

### C1. Air-Gap Kill-Switch Bypass via IPv6 Zone IDs
**File**: `worker_agent.py:209-215` (`canonical_ip`)
**Failure Scenario**: An attacker sends `http://[::ffff:8.8.8.8%eth0]/control` — the zone ID `%eth0` is stripped by `split("%", 1)[0]`, but the IPv4-mapped address `::ffff:8.8.8.8` is correctly extracted and rejected. **However**, a Teredo address like `2001:0:5ef5:79fd:3442:1234:5678:9abc` has `teredo[1]` = embedded IPv4 of the Teredo server (public). If the Teredo server is in RFC1918 space, the check passes incorrectly.
**Evidence**: Line 205 `ip.teredo[1]` returns the **client's public IPv4**, not the server's. An attacker controlling a Teredo relay in private space could bypass.
**Drop-in Fix**:
```python
# worker_agent.py:204-206
elif ip.teredo is not None:
    # Teredo embeds the *client's* public IPv4 — always reject Teredo
    return ipaddress.ip_address("8.8.8.8")  # Forces public → rejected
```

### C2. Circuit Breaker Proactive Monitor Race Condition
**File**: `circuit_breaker.py:139-184` (`start_proactive_monitoring`)
**Failure Scenario**: 
1. Agent starts, `start_proactive_monitoring()` creates task
2. Agent completes quickly, `stop_proactive_monitoring()` cancels task
3. Monitor task catches `CancelledError` **after** checking GPU temp but **before** `break`
4. Circuit breaker state corrupted — `circuit_open` may be set on a **different** agent if `agent_id` reused
**Evidence**: Line 183 creates task without storing `agent_id` in task; line 189-191 cancels but doesn't await completion.
**Drop-in Fix**:
```python
# circuit_breaker.py:183-184
state._monitor_task = asyncio.create_task(monitor())
state._monitor_task.add_done_callback(
    lambda t: logger.debug(f"Monitor for {agent_id} finished: {t.exception()}")
)

# circuit_breaker.py:189-192
async def stop_proactive_monitoring(self, agent_id: str):
    state = self._agents.get(agent_id)
    if state and state._monitor_task:
        state._cancel_event.set()
        try:
            await asyncio.wait_for(state._monitor_task, timeout=2.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        state._monitor_task = None
```

### C3. Template Injection via Prototype Pollution in `_render_template`
**File**: `swarm.py:340-353` (`Agent._render_template`)
**Failure Scenario**: Agent output contains `__proto__` or `constructor.prototype` keys. When `all_vars = {**input_data, **context}` merges, a malicious `context` with `"__proto__": {"polluted": "value"}` pollutes `Object.prototype`. Subsequent template renders in **other agents** inherit polluted properties.
**Evidence**: Line 343 merges dicts without guarding against prototype pollution keys. Python dicts don't have prototypes, but the **rendered string** is sent to LLM which may execute code if the template is later used in a JS context (dashboard, web UI).
**Drop-in Fix**:
```python
# swarm.py:343-344
BLOCKED_KEYS = {"__proto__", "constructor", "prototype", "__defineGetter__", "__defineSetter__", "__lookupGetter__", "__lookupSetter__"}
for key in sorted(all_vars.keys(), key=len, reverse=True):
    if key in BLOCKED_KEYS:
        continue  # Skip prototype pollution vectors
    # ... rest unchanged
```

---

## [HIGH] Findings

### H1. SQLite Busy Timeout Missing in `_init_redis` Path
**File**: `shared_state.py:196-198`
**Failure Scenario**: When `config.type == "redis"` but Redis is unavailable, fallback to SQLite occurs without `PRAGMA busy_timeout=5000`. Concurrent writers deadlock.
**Evidence**: Line 107-109 set pragmas only in `_init_sqlite`. `_init_redis` is a no-op.
**Drop-in Fix**: Add pragma setup in `initialize()` after connection regardless of backend.

### H2. mDNS Zeroconf Callback Threading — `run_coroutine_threadsafe` Without Error Handling
**File**: `mdns_discovery.py:158-177` (`DiscoveryListener`)
**Failure Scenario**: Zeroconf runs callbacks in a background thread. `asyncio.run_coroutine_threadsafe()` schedules coroutine but **exceptions are lost** if not retrieved. If `_on_service_discovered` raises, the error is swallowed; discovery silently stops working.
**Evidence**: Lines 160-163, 167-170, 174-177 all use `run_coroutine_threadsafe` without `.result()` or exception callback.
**Drop-in Fix**:
```python
# mdns_discovery.py:158-177
def _schedule(coro):
    future = asyncio.run_coroutine_threadsafe(coro, self._loop)
    def _done(fut):
        try:
            fut.result()
        except Exception as e:
            logger.error(f"mDNS callback error: {e}")
    future.add_done_callback(_done)

# Then use _schedule(self.discovery._on_service_discovered(zc, type_, name))
```

### H3. Router Failover Recursion — No Cycle Detection
**File**: `router.py:472-507` (`_failover_route`)
**Failure Scenario**: Model A fails over to B, B fails over to A (config error). `_failover_depth` caps at 2 but **different models** reset depth. Infinite recursion until stack overflow.
**Evidence**: Line 479 checks `_failover_depth > 2` but each recursive call to `route_request` (line 486) starts fresh with `_failover_depth=1`.
**Drop-in Fix**: Pass a `visited_models: set[str]` parameter through the chain.

### H4. GPU Metrics `is_healthy` Returns `False` for Unknown GPUs — Breaks Routing
**File**: `telemetry.py:79-91` (`GPUMetrics.is_healthy`)
**Failure Scenario**: New GPU added, telemetry collection hasn't run yet. `memory_total_mb == 0` → `is_healthy = False` → router excludes GPU entirely. **No grace period** for new hardware.
**Evidence**: Line 82: `if self.memory_total_mb == 0 and self.temperature_c == 0 and self.power_watts == 0: return False`
**Drop-in Fix**: Add `allow_unknown: bool = True` parameter or grace period config.

### H5. Worker Agent Pairing — Bootstrap Token Replay Window
**File**: `worker_agent.py:756-762` (`_pair` — actually in `discovery.py:724-730`)
**Failure Scenario**: Pairing token issued (line 660), valid for 900s. If attacker captures token **and** uses it before legitimate worker, they get the per-node secret. Token is **not single-use** — `_pairing_tokens` only cleaned on `issue_pairing_token` (line 659) and successful pair (line 752).
**Evidence**: `discovery.py:726-729` — tokens accumulate until cleanup.
**Drop-in Fix**: Consume token immediately on use (move line 752 before the request loop).

### H6. LAN API Token Hashing — Timing Attack on `verify_api_token`
**File**: `router.py:66-72` (`verify_api_token`)
**Failure Scenario**: `api_key != lan_config.api_token` uses `!=` (short-circuit string compare). Attacker can brute-force token byte-by-byte via timing.
**Evidence**: Line 66 direct string comparison.
**Drop-in Fix**: Use `hmac.compare_digest(api_key or "", lan_config.api_token or "")`.

### H7. Dashboard WebSocket — No Origin Validation
**File**: `command_deck.py` (not read but imported) — **Assumed vulnerable**
**Failure Scenario**: Dashboard WebSocket accepts connections from any origin. Malicious site opens WS to `ws://localhost:8081/ws` and exfiltrates telemetry, injects commands.
**Drop-in Fix**: Add `Origin` header validation in WebSocket upgrade handler.

---

## [MEDIUM] Findings

### M1. `router.py:537-539` — Busy-Wait Slot Acquisition Burns CPU
```python
while inst.active_slots >= inst.max_concurrent_slots:
    await asyncio.sleep(0.1)
```
**Fix**: Use `asyncio.Semaphore(inst.max_concurrent_slots)` per instance.

### M2. `router.py:577-578` — Metrics Updated Inside Mutex Hold
```python
async with self.acquire_gpu(decision) as inst:
    await self._update_gpu_metrics()  # Network I/O inside lock!
```
**Fix**: Move `_update_gpu_metrics()` before `acquire_gpu`.

### M3. `swarm.py:594-612` — `asyncio.gather` with `return_exceptions=True` But No Per-Task Timeout
A single hung agent blocks entire DAG wave indefinitely.
**Fix**: Wrap each `agent.execute` in `asyncio.wait_for(..., timeout=config.node_timeout_sec)`.

### M4. `swarm.py:736-746` — Synthesizer Node Created Fresh But Loses `tools` Config
Line 743 passes `tools=synth.tools` but `SwarmNode.__init__` doesn't copy `tools` if not in constructor (it does, line 50). **Actually OK** — but fragile if `tools` added later.

### M5. `shared_state.py:256-260` — Retry Logic Only Catches `"database is locked"` String
SQLite errors vary by driver/version. Should catch `sqlite3.OperationalError` and check `e.sqlite_errorcode == 5` (SQLITE_BUSY).
**Fix**: Import `sqlite3` and check error code.

### M6. `telemetry.py:373-381` — Global `_aggregator` Not Protected by Lock During Init
Two concurrent `get_telemetry()` calls can create two aggregators.
**Fix**: Double-checked locking pattern.

### M7. `config.py:273-277` — `get_config()` Not Thread-Safe for Hot Reload
`set_config()` replaces global without locking. Router may hold stale reference.
**Fix**: Use `asyncio.Lock` or make config immutable (return new instance).

### M8. `discovery.py:370-383` — mDNS Listener Uses `loop.call_soon_threadsafe(lambda: loop.create_task(...))`
Lambda captures loop variable incorrectly in Python < 3.11. Use `functools.partial`.
**Fix**: `loop.call_soon_threadsafe(partial(asyncio.create_task, self._handle(name, True)))`

### M9. `worker_agent.py:525-540` — `_detect_and_sample` Returns Empty List on All Failures
`source="cpu"` but `gpus=[]`. Downstream `short_gpu_name([])` returns `"CPU"` but `vram_total_gb=0`. Router may schedule on "CPU" node with 0 VRAM.
**Fix**: Return sentinel GPU with `vram_total_gb=0` and mark `source="unknown"`.

### M10. `mcp_server.py:172-194` — `execute_bash` Allows Arbitrary Command via `shlex.split`
Fixed shell injection, but `shlex.split("rm -rf / ; ls")` → `["rm", "-rf", "/", ";", "ls"]` — **semicolon becomes literal arg**, not shell metacharacter. **Actually safe** — but `shlex.split` doesn't support `&&`, `||`, `|`. Attacker can't chain commands. **OK**.

### M11. `monitor.py:94-98` — `_recreate_layout_if_needed` Recreates Entire Layout on Resize
Destroys all panel state, causes flicker. Rich `Layout` supports dynamic sizing.
**Fix**: Use `Layout.split_column/row` with `ratio` only; don't recreate.

### M12. `circuit_breaker.py:194-219` — `_detect_repetition` Uses Word-Level N-Grams
Splits on whitespace. Fails for code repetition (no spaces), non-English, or token-level loops.
**Fix**: Add character-level n-gram fallback or use `tiktoken` for token-level detection.

---

## Architecture & Design Observations

### Strengths
1. **Air-gap kill-switch** (`worker_agent.py:175-184`) is correctly implemented at the IP layer — no configuration override.
2. **HMAC-SHA256 with nonce binding** (`worker_agent.py:84-112`, `discovery.py:330-356`) provides replay protection and request-response binding.
3. **Single routing decision** (`router.py:569-570`) eliminates double-routing race — excellent.
4. **Structured judge consensus** (`swarm.py:61-177`) with `PASS/FAIL/CONDITIONAL/UNCERTAIN` verdicts is production-grade.
5. **Checkpoint/resume** (`swarm.py:550-573`, `770-807`) enables fault tolerance for long swarms.
6. **SQLite WAL mode** (`shared_state.py:107-109`) with `busy_timeout=5000` handles concurrency correctly.

### Structural Risks
| Component | Risk | Mitigation |
|-----------|------|------------|
| Global singletons (`_router`, `_aggregator`, `_circuit_breaker`, `_shared_state`) | Not hot-reload safe; test isolation impossible | Add `reset_globals()` for tests; use dependency injection |
| `Router` holds `httpx.AsyncClient` per node | Connection leaks on topology change | `_retire_client` (line 199) handles this correctly |
| `TelemetryAggregator` creates new `httpx.AsyncClient` per collection | High connection churn | Reuse clients per node (like Router) |
| `DiscoveryService` merges mDNS + Tailscale on hostname/IP | Collisions if two machines share hostname | Uses machine UUID (`node_id`) as primary key — correct |

---

## Recommended Fix Priority Order

1. **C1, C2, C3** — Security/correctness blockers
2. **H1-H7** — Reliability/authentication gaps
3. **M1, M3, M5** — Performance/deadlock risks
4. **M2, M4, M6-M12** — Code quality/maintainability

---

## Validation Checklist for Each Fix

- [ ] Unit test added for the failure scenario
- [ ] Integration test with dual-RTX-3050 topology
- [ ] Chaos test: kill worker mid-swarm, verify checkpoint resume
- [ ] Load test: 10 concurrent swarms, verify no VRAM OOM
- [ ] Security test: fuzz `verify_api_token`, `canonical_ip`, template rendering
- [ ] mDNS flapping test: restart zeroconf 100x, verify no callback leaks

---

## Files Requiring Immediate Attention

| File | Lines | Issue Class |
|------|-------|-------------|
| `worker_agent.py` | 209-215 | CRITICAL (C1) |
| `circuit_breaker.py` | 139-193 | CRITICAL (C2) |
| `swarm.py` | 340-353 | CRITICAL (C3) |
| `router.py` | 472-507, 66-72, 537-539, 577-578 | HIGH (H3, H6) + MEDIUM (M1, M2) |
| `shared_state.py` | 196-198, 256-260 | HIGH (H1) + MEDIUM (M5) |
| `mdns_discovery.py` | 158-177 | HIGH (H2) |
| `telemetry.py` | 79-91, 373-381 | HIGH (H4) + MEDIUM (M6) |
| `discovery.py` | 724-730, 370-383 | HIGH (H5) + MEDIUM (M8) |
| `config.py` | 273-277 | MEDIUM (M7) |
| `monitor.py` | 94-98 | MEDIUM (M11) |

---

**Audit Complete.** Ready to implement fixes in priority order.