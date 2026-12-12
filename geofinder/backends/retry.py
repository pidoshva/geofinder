"""Retry with exponential backoff + jitter and thread-safe Circuit Breaker decorator."""

from __future__ import annotations

import logging
import random
import threading
import time
from enum import Enum
from typing import Callable

from ..exceptions import BackendError, CircuitOpenError
from ..logging_setup import redact_secrets
from ..scene import CapturedFrame
from .base import GeoBackend, GeoPrediction

logger = logging.getLogger("geofinder.backends.retry")


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Thread-safe circuit breaker protecting long-running sessions from cascading API failures."""

    def __init__(
        self,
        *,
        name: str,
        failure_threshold: int = 5,
        recovery_sec: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_sec = recovery_sec
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if (self._clock() - self._opened_at) >= self.recovery_sec:
                    return CircuitState.HALF_OPEN
            return self._state

    def allow_request(self) -> None:
        with self._lock:
            if self._state == CircuitState.OPEN:
                elapsed = self._clock() - self._opened_at
                if elapsed >= self.recovery_sec:
                    self._state = CircuitState.HALF_OPEN
                    logger.info("Circuit breaker '%s' transitioning OPEN -> HALF_OPEN", self.name)
                else:
                    raise CircuitOpenError(self.name, retry_after_sec=self.recovery_sec - elapsed)

    def record_success(self) -> None:
        with self._lock:
            if self._state != CircuitState.CLOSED:
                logger.info("Circuit breaker '%s' recovered -> CLOSED", self.name)
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._state == CircuitState.HALF_OPEN or self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                logger.warning(
                    "Circuit breaker '%s' tripped OPEN after %d consecutive failure(s) (cooldown %.1fs)",
                    self.name,
                    self._consecutive_failures,
                    self.recovery_sec,
                )


class ResilientBackend(GeoBackend):
    """Decorator adding retries with exponential backoff + jitter and circuit breaking to any GeoBackend."""

    def __init__(
        self,
        inner: GeoBackend,
        *,
        max_retries: int = 2,
        base_delay_sec: float = 1.0,
        circuit_failure_threshold: int = 5,
        circuit_recovery_sec: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self.name = inner.name
        self._max_retries = max_retries
        self._base_delay_sec = base_delay_sec
        self._sleep = sleep_fn
        self.circuit = CircuitBreaker(
            name=inner.name,
            failure_threshold=circuit_failure_threshold,
            recovery_sec=circuit_recovery_sec,
            clock=clock,
        )

    def check_credentials(self) -> tuple[bool, str]:
        return self._inner.check_credentials()

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        try:
            self.circuit.allow_request()
        except CircuitOpenError as exc:
            logger.warning("%s", exc)
            return GeoPrediction(backend=self.name, error=str(exc), attempts=0)

        last_error = "Unknown backend error"
        total_attempts = self._max_retries + 1

        for attempt in range(1, total_attempts + 1):
            start = time.perf_counter()
            try:
                pred = self._inner.predict(frame)
                pred.attempts = attempt
                if pred.ok:
                    self.circuit.record_success()
                    return pred
                # Returned non-raising error
                last_error = redact_secrets(pred.error or last_error)
                self.circuit.record_failure()
                return pred
            except BackendError as exc:
                last_error = redact_secrets(str(exc))
                if not exc.retryable or attempt >= total_attempts:
                    self.circuit.record_failure()
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    logger.error(
                        "Backend '%s' failed on attempt %d/%d (retryable=%s): %s",
                        self.name,
                        attempt,
                        total_attempts,
                        exc.retryable,
                        last_error,
                    )
                    return GeoPrediction(
                        backend=self.name,
                        latency_ms=latency_ms,
                        attempts=attempt,
                        error=last_error,
                    )
                delay = self._base_delay_sec * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
                logger.warning(
                    "Backend '%s' transient error (attempt %d/%d): %s; retrying in %.2fs",
                    self.name,
                    attempt,
                    total_attempts,
                    last_error,
                    delay,
                )
                self._sleep(delay)
            except Exception as exc:
                last_error = redact_secrets(f"{type(exc).__name__}: {exc}")
                self.circuit.record_failure()
                logger.exception("Unexpected error in backend '%s'", self.name)
                return GeoPrediction(
                    backend=self.name,
                    attempts=attempt,
                    error=last_error,
                )

        return GeoPrediction(backend=self.name, attempts=total_attempts, error=last_error)
