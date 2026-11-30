"""Circuit breakers for runaway loop protection."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable

from config import get_config, CircuitBreakerConfig, GPUConfig

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    agent_id: str
    model: str
    node_id: str
    gpu_id: str
    started_at: float = field(default_factory=time.time)
    total_tokens: int = 0
    turn_count: int = 0
    recent_ngrams: deque = field(default_factory=lambda: deque(maxlen=100))
    last_response: str = ""
    consecutive_repetitions: int = 0
    circuit_open: bool = False
    circuit_reason: str = ""
    # Proactive monitoring
    _monitor_task: asyncio.Task | None = None
    _cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    _last_check: float = field(default_factory=time.time)
    # Wall-clock timeout
    max_wall_time_sec: float = 300.0  # 5 min default


class CircuitBreaker:
    """Multi-dimensional circuit breaker for agent runaway protection."""

    def __init__(self, config: CircuitBreakerConfig | None = None):
        self.config = config or get_config().circuit_breakers
        self._agents: dict[str, AgentState] = {}
        self._gpu_health: dict[str, dict] = {}  # gpu_id -> {temp, power, status}
        self._node_quarantine: set[str] = set()

    def register_agent(
        self,
        agent_id: str,
        model: str,
        node_id: str,
        gpu_id: str,
    ) -> AgentState:
        state = AgentState(
            agent_id=agent_id,
            model=model,
            node_id=node_id,
            gpu_id=gpu_id,
            max_wall_time_sec=self.config.max_wall_time_sec,
        )
        self._agents[agent_id] = state
        return state

    def unregister_agent(self, agent_id: str):
        state = self._agents.get(agent_id)
        if state and state._monitor_task:
            state._cancel_event.set()
            state._monitor_task.cancel()
        self._agents.pop(agent_id, None)

    def check_and_record(
        self,
        agent_id: str,
        response_text: str,
        token_count: int,
        gpu_temp_c: float | None = None,
        gpu_power_w: float | None = None,
    ) -> tuple[bool, str | None]:
        """
        Check all circuit breaker conditions.
        Returns (should_continue, reason_if_tripped)
        """
        state = self._agents.get(agent_id)
        if not state:
            return True, None

        if state.circuit_open:
            return False, state.circuit_reason

        # 1. Token budget
        state.total_tokens += token_count
        if state.total_tokens > self.config.max_tokens_per_agent:
            state.circuit_open = True
            state.circuit_reason = f"Token budget exceeded: {state.total_tokens} > {self.config.max_tokens_per_agent}"
            logger.warning(f"Circuit open for {agent_id}: {state.circuit_reason}")
            return False, state.circuit_reason

        # 2. Turn limit
        state.turn_count += 1
        if state.turn_count > self.config.max_turns_per_agent:
            state.circuit_open = True
            state.circuit_reason = f"Turn limit exceeded: {state.turn_count} > {self.config.max_turns_per_agent}"
            logger.warning(f"Circuit open for {agent_id}: {state.circuit_reason}")
            return False, state.circuit_reason

        # 3. N-gram repetition detection
        if self._detect_repetition(state, response_text):
            state.circuit_open = True
            state.circuit_reason = f"Repetition detected (n-gram={self.config.repetition_ngram}, threshold={self.config.repetition_threshold})"
            logger.warning(f"Circuit open for {agent_id}: {state.circuit_reason}")
            return False, state.circuit_reason

        # 4. Thermal guard
        if gpu_temp_c is not None and gpu_temp_c > self.config.temp_limit_celsius:
            state.circuit_open = True
            state.circuit_reason = f"GPU thermal limit: {gpu_temp_c:.1f}°C > {self.config.temp_limit_celsius}°C"
            logger.warning(f"Circuit open for {agent_id}: {state.circuit_reason}")
            return False, state.circuit_reason

        # 5. Power guard
        if gpu_power_w is not None and gpu_power_w > self.config.tdp_limit_watts:
            state.circuit_open = True
            state.circuit_reason = f"GPU power limit: {gpu_power_w:.0f}W > {self.config.tdp_limit_watts}W"
            logger.warning(f"Circuit open for {agent_id}: {state.circuit_reason}")
            return False, state.circuit_reason

        # 6. Wall-clock timeout
        wall_elapsed = time.time() - state.started_at
        if wall_elapsed > state.max_wall_time_sec:
            state.circuit_open = True
            state.circuit_reason = f"Wall-clock timeout: {wall_elapsed:.0f}s > {state.max_wall_time_sec}s"
            logger.warning(f"Circuit open for {agent_id}: {state.circuit_reason}")
            return False, state.circuit_reason

        state.last_response = response_text
        return True, None

    async def start_proactive_monitoring(
        self,
        agent_id: str,
        get_gpu_metrics: Callable[[], tuple[float | None, float | None]],
        check_interval: float = 1.0,
    ) -> asyncio.Task:
        """Start background monitoring task for active request.

        Args:
            agent_id: The agent to monitor
            get_gpu_metrics: Callable returning (temp_c, power_w) for the agent's GPU
            check_interval: Seconds between checks
        """
        state = self._agents.get(agent_id)
        if not state:
            return None

        state._cancel_event.clear()

        async def monitor():
            while not state._cancel_event.is_set():
                try:
                    temp_c, power_w = get_gpu_metrics()
                    state._last_check = time.time()

                    # Thermal check
                    if temp_c is not None and temp_c > self.config.temp_limit_celsius:
                        state.circuit_open = True
                        state.circuit_reason = f"Proactive: GPU thermal limit {temp_c:.1f}°C"
                        logger.warning(f"Proactive circuit open for {agent_id}: {state.circuit_reason}")
                        break

                    # Power check
                    if power_w is not None and power_w > self.config.tdp_limit_watts:
                        state.circuit_open = True
                        state.circuit_reason = f"Proactive: GPU power limit {power_w:.0f}W"
                        logger.warning(f"Proactive circuit open for {agent_id}: {state.circuit_reason}")
                        break

                except Exception as e:
                    logger.debug(f"Monitor check error for {agent_id}: {e}")

                await asyncio.sleep(check_interval)

        state._monitor_task = asyncio.create_task(monitor())
        state._monitor_task.add_done_callback(
            lambda t: logger.debug(f"Monitor for {agent_id} finished: {t.exception()}")
        )
        return state._monitor_task

    async def stop_proactive_monitoring(self, agent_id: str):
        """Stop background monitoring for an agent."""
        state = self._agents.get(agent_id)
        if state and state._monitor_task:
            state._cancel_event.set()
            try:
                await asyncio.wait_for(state._monitor_task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            state._monitor_task = None

    def _detect_repetition(self, state: AgentState, text: str) -> bool:
        """Detect n-gram repetition in recent outputs."""
        n = self.config.repetition_ngram
        words = text.split()
        if len(words) < n:
            return False

        # Extract n-grams
        ngrams = []
        for i in range(len(words) - n + 1):
            ngram = " ".join(words[i:i+n])
            ngrams.append(ngram)
            state.recent_ngrams.append(ngram)

        if not ngrams:
            return False

        # Count frequency of each n-gram in recent history
        total_ngrams = len(state.recent_ngrams)
        if total_ngrams < n * 2:  # Need minimum history
            return False

        counts = Counter(state.recent_ngrams)
        max_freq = max(counts.values()) / total_ngrams

        return max_freq > self.config.repetition_threshold

    def get_state(self, agent_id: str) -> AgentState | None:
        return self._agents.get(agent_id)

    def force_open(self, agent_id: str, reason: str):
        state = self._agents.get(agent_id)
        if state:
            state.circuit_open = True
            state.circuit_reason = reason

    def reset(self, agent_id: str):
        if agent_id in self._agents:
            del self._agents[agent_id]

    # ===== GPU/Node Health Management =====

    def update_gpu_health(self, gpu_id: str, temp_c: float | None, power_w: float | None, node_id: str):
        """Update GPU health metrics for proactive routing decisions."""
        self._gpu_health[gpu_id] = {
            "temp_c": temp_c,
            "power_w": power_w,
            "node_id": node_id,
            "last_update": time.time(),
            "healthy": True,
        }
        # Check if GPU is overheating
        if temp_c is not None and temp_c > self.config.temp_limit_celsius:
            self._gpu_health[gpu_id]["healthy"] = False
            self.quarantine_node(node_id, f"GPU {gpu_id} overheating: {temp_c:.1f}°C")
        if power_w is not None and power_w > self.config.tdp_limit_watts:
            self._gpu_health[gpu_id]["healthy"] = False
            self.quarantine_node(node_id, f"GPU {gpu_id} power limit: {power_w:.0f}W")

    def is_gpu_healthy(self, gpu_id: str) -> bool:
        """Check if GPU is healthy for routing."""
        health = self._gpu_health.get(gpu_id)
        if not health:
            return True  # Unknown = assume healthy
        return health.get("healthy", True)

    def quarantine_node(self, node_id: str, reason: str):
        """Quarantine a failing node - stop dispatching to it."""
        self._node_quarantine.add(node_id)
        logger.warning(f"Node {node_id} quarantined: {reason}")

    def unquarantine_node(self, node_id: str):
        """Remove node from quarantine."""
        self._node_quarantine.discard(node_id)

    def is_node_quarantined(self, node_id: str) -> bool:
        return node_id in self._node_quarantine

    def get_quarantined_nodes(self) -> set[str]:
        return self._node_quarantine.copy()

    def get_gpu_health(self, gpu_id: str) -> dict | None:
        return self._gpu_health.get(gpu_id)


# Global instance
_circuit_breaker: CircuitBreaker | None = None


def get_circuit_breaker() -> CircuitBreaker:
    global _circuit_breaker
    if _circuit_breaker is None:
        _circuit_breaker = CircuitBreaker()
    return _circuit_breaker