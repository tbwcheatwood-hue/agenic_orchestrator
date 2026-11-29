"""Circuit breakers for runaway loop protection."""
from __future__ import annotations

import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from config import get_config, CircuitBreakerConfig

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


class CircuitBreaker:
    """Multi-dimensional circuit breaker for agent runaway protection."""

    def __init__(self, config: CircuitBreakerConfig | None = None):
        self.config = config or get_config().circuit_breakers
        self._agents: dict[str, AgentState] = {}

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
        )
        self._agents[agent_id] = state
        return state

    def unregister_agent(self, agent_id: str):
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

        state.last_response = response_text
        return True, None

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

        from collections import Counter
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


# Global instance
_circuit_breaker: CircuitBreaker | None = None


def get_circuit_breaker() -> CircuitBreaker:
    global _circuit_breaker
    if _circuit_breaker is None:
        _circuit_breaker = CircuitBreaker()
    return _circuit_breaker