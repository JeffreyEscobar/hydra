"""Failure handling for agent calls: retries, timeouts, a circuit breaker,
output validation, and a fault injector for demos and tests.

The rule for the whole pipeline: a worker never raises. It returns a result
with status ``ok``, ``degraded`` (fallback model answered) or ``failed``, and
the graph keeps going. The judge decides what a failure means for the run.
"""

from __future__ import annotations

import functools
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Literal, TypeVar

from hydra_agents.llm import LLMError

R = TypeVar("R")


class StepTimeout(LLMError):
    pass


class CircuitOpen(LLMError):
    pass


class InvalidOutput(LLMError):
    pass


@dataclass
class RetryPolicy:
    attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    timeout_s: float = 120.0
    jitter: float = 0.25

    def delay(self, attempt: int) -> float:
        raw = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return raw * (1 + random.uniform(-self.jitter, self.jitter))


class CircuitBreaker:
    """Shared across workers. After ``threshold`` consecutive failures the circuit
    opens and calls fail fast for ``cooldown_s``; then one trial call is let
    through (half-open). This stops five parallel workers from all hammering a
    provider that is already down."""

    def __init__(
        self,
        threshold: int = 4,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> Literal["closed", "open", "half_open"]:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self.clock() - self._opened_at >= self.cooldown_s:
                return "half_open"
            return "open"

    def before_call(self) -> None:
        if self.state == "open":
            raise CircuitOpen("circuit open: provider marked unhealthy, failing fast")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.threshold:
                self._opened_at = self.clock()


_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="crew-call")


def call_with_timeout(fn: Callable[[], R], timeout_s: float) -> R:
    future = _POOL.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    except FutureTimeout as exc:
        future.cancel()
        raise StepTimeout(f"step exceeded {timeout_s:.1f}s") from exc


@dataclass
class AttemptLog:
    attempt: int
    model: str
    error: str | None
    seconds: float
    at: float = field(default_factory=time.time)  # wall clock when the attempt ended


def run_resilient(
    fn: Callable[[int], R],
    policy: RetryPolicy,
    breaker: CircuitBreaker | None = None,
    validate: Callable[[R], None] | None = None,
    label: str = "primary",
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[R | None, list[AttemptLog]]:
    """Run ``fn(attempt)`` until it returns a valid value or attempts run out.
    Returns ``(value_or_None, attempt_log)``; never raises ``LLMError``."""
    log: list[AttemptLog] = []
    for attempt in range(1, policy.attempts + 1):
        started = time.perf_counter()
        try:
            if breaker:
                breaker.before_call()
            value = call_with_timeout(functools.partial(fn, attempt), policy.timeout_s)
            if validate:
                validate(value)
        except CircuitOpen as exc:
            log.append(AttemptLog(attempt, label, str(exc), time.perf_counter() - started))
            return None, log  # retrying into an open circuit is pointless
        except (LLMError, ValueError) as exc:
            if breaker:
                breaker.record_failure()
            log.append(
                AttemptLog(
                    attempt, label, f"{type(exc).__name__}: {exc}", time.perf_counter() - started
                )
            )
            if attempt < policy.attempts:
                sleep(policy.delay(attempt))
            continue
        if breaker:
            breaker.record_success()
        log.append(AttemptLog(attempt, label, None, time.perf_counter() - started))
        return value, log
    return None, log


FaultMode = Literal["none", "transient", "permanent", "timeout", "garbage"]


@dataclass
class FaultInjector:
    """Breaks specific subtasks on purpose so the failure paths can be shown live.

    * ``transient``: the first ``times`` attempts raise, then it recovers (retry path)
    * ``permanent``: every primary attempt raises (fallback-model path)
    * ``timeout``:   the call hangs past the timeout (timeout path)
    * ``garbage``:   the call "succeeds" with unusable output (validation path)
    * ``also_fallback=True`` breaks the fallback model as well, so the subtask
      ends up ``failed`` and the run finishes degraded
    """

    mode: FaultMode = "none"
    targets: set[str] = field(default_factory=set)
    times: int = 1
    hang_s: float = 5.0
    also_fallback: bool = False
    _seen: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def hits(self, subtask_id: str, fallback: bool) -> bool:
        if self.mode == "none" or subtask_id not in self.targets:
            return False
        return not (fallback and not self.also_fallback)

    def before_call(self, subtask_id: str, fallback: bool = False) -> None:
        if not self.hits(subtask_id, fallback):
            return
        with self._lock:
            n = self._seen.get(subtask_id, 0) + 1
            self._seen[subtask_id] = n
        if self.mode == "transient" and n <= self.times:
            raise LLMError(f"injected transient failure #{n} (HTTP 529 overloaded)")
        if self.mode == "permanent":
            raise LLMError("injected permanent failure (HTTP 500)")
        if self.mode == "timeout":
            time.sleep(self.hang_s)

    def corrupt(self, subtask_id: str, output: str, fallback: bool = False) -> str:
        if self.mode == "garbage" and self.hits(subtask_id, fallback):
            return "As an AI"  # truncated junk that fails validation
        return output
