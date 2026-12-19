from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from lre.core.exceptions import (
    CircuitOpenError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from lre.observability.operations import Operations


class CircuitBreakerPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False, extra="forbid")

    failure_threshold: int = Field(default=5, gt=0)
    recovery_timeout_seconds: float = Field(default=60, gt=0)
    half_open_max_calls: int = Field(default=2, gt=0)


@dataclass(slots=True)
class _Circuit:
    state: Literal["closed", "open", "half_open"] = "closed"
    failures: int = 0
    retry_at: float = 0
    probes: int = 0
    recovered: bool = False


class CircuitBreakers:
    def __init__(
        self,
        policy: CircuitBreakerPolicy | None,
        clock: Callable[[], float],
        operations: Operations,
    ) -> None:
        self.policy = policy
        self.clock = clock
        self.operations = operations
        self._states: dict[str, _Circuit] = {}
        self._lock = Lock()

    def available(self, provider: str) -> bool:
        with self._lock:
            circuit = self._states.get(provider)
            if self.policy is None or circuit is None:
                return True
            if circuit.state == "open":
                return self.clock() >= circuit.retry_at
            return circuit.state != "half_open" or circuit.probes < self.policy.half_open_max_calls

    def _acquire(self, provider: str, policy: CircuitBreakerPolicy) -> _Circuit:
        transition = False
        with self._lock:
            circuit = self._states.setdefault(provider, _Circuit())
            if circuit.state == "open":
                if self.clock() < circuit.retry_at:
                    raise CircuitOpenError("Provider circuit is open")
                circuit = self._states[provider] = _Circuit(state="half_open")
                transition = True
            if circuit.state == "half_open":
                if circuit.probes >= policy.half_open_max_calls:
                    raise CircuitOpenError("Provider recovery probes are busy")
                circuit.probes += 1
        if transition:
            self.operations.emit(
                "circuit_breaker.transitions", provider=provider, state="half_open"
            )
        return circuit

    def _finish(
        self, provider: str, policy: CircuitBreakerPolicy, circuit: _Circuit, outcome: str
    ) -> None:
        transition = ""
        with self._lock:
            if self._states.get(provider) is not circuit:
                return
            if circuit.state == "half_open":
                circuit.probes -= 1
                if outcome == "success":
                    circuit.recovered = True
            if outcome == "failure":
                circuit.failures += 1
                if circuit.state == "half_open" or circuit.failures >= policy.failure_threshold:
                    transition = "open"
                    self._states[provider] = _Circuit(
                        state="open", retry_at=self.clock() + policy.recovery_timeout_seconds
                    )
            elif circuit.state == "half_open" and not circuit.probes and circuit.recovered:
                transition = "closed"
                self._states[provider] = _Circuit()
            elif outcome == "success":
                circuit.failures = 0
        if transition:
            self.operations.emit("circuit_breaker.transitions", provider=provider, state=transition)

    @contextmanager
    def attempt(self, provider: str) -> Iterator[None]:
        policy = self.policy
        if policy is None:
            yield
            return
        circuit = self._acquire(provider, policy)
        outcome = "neutral"
        try:
            yield
        except (ProviderUnavailableError, ProviderTimeoutError, ProviderRateLimitError):
            outcome = "failure"
            raise
        else:
            outcome = "success"
        finally:
            self._finish(provider, policy, circuit, outcome)
