import asyncio
import logging
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from lre.context_storage import SQLiteContextStore
from lre.core.exceptions import SessionLimitError
from lre.observability.operations import Operations

Key = tuple[str, str]
logger = logging.getLogger(__name__)


class SessionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False, strict=True, extra="forbid")

    max_sessions: int | None = Field(default=None, gt=0)
    max_sessions_per_tenant: int | None = Field(default=None, gt=0)
    idle_timeout_seconds: float | None = Field(default=None, gt=0)
    cleanup_interval_seconds: float | None = Field(default=None, gt=0)


class Sessions:
    def __init__(
        self,
        policy: SessionPolicy,
        store: SQLiteContextStore | None,
        clock: Callable[[], float],
        operations: Operations,
    ) -> None:
        self.policy = policy
        self.store = store
        self.clock = clock
        self.operations = operations
        self.activity: dict[Key, float] = {}
        self.leases: dict[Key, set[str]] = {}
        self.task: asyncio.Task[None] | None = None
        self.stop = asyncio.Event()
        if store is not None:
            store.initialize_activity(clock())

    def count(self, tenant: str | None = None) -> int:
        if self.store is not None:
            return self.store.count_sessions(tenant)
        if tenant is None:
            return len(self.activity)
        return sum(t == tenant for t, _ in self.activity)

    def admit(self, tenant: str) -> None:
        for scope, limit in (
            (None, self.policy.max_sessions),
            (tenant, self.policy.max_sessions_per_tenant),
        ):
            if limit is not None and self.count(scope) >= limit:
                reason = "global" if scope is None else "tenant"
                self.operations.emit("sessions.rejected", reason=reason)
                raise SessionLimitError(f"Session limit reached ({reason})")

    def touch(self, key: Key, *, creating: bool = False) -> bool:
        now = self.clock()
        ttl = self.policy.idle_timeout_seconds
        cutoff = now - ttl if ttl is not None and not creating else None
        if self.store is not None:
            return self.store.touch(key, now, cutoff)
        if cutoff is not None and self.activity.get(key, now) <= cutoff and key not in self.leases:
            return False
        self.activity[key] = now
        return True

    def acquire(self, key: Key, lease: str, timeout: float) -> None:
        if self.store is not None:
            self.store.acquire_lease(key, lease, self.clock() + timeout)
        else:
            self.leases.setdefault(key, set()).add(lease)

    def release(self, key: Key, lease: str) -> None:
        if self.store is not None:
            self.store.release_lease(key, lease, self.clock())
        elif key in self.leases and lease in self.leases[key]:
            self.leases[key].remove(lease)
            if not self.leases[key]:
                del self.leases[key]
            self.activity[key] = self.clock()

    def expired(self) -> list[Key]:
        if self.policy.idle_timeout_seconds is None:
            return []
        now = self.clock()
        cutoff = now - self.policy.idle_timeout_seconds
        if self.store is not None:
            return self.store.expire_sessions(cutoff, now)
        return [k for k, t in self.activity.items() if t <= cutoff and k not in self.leases]

    def start(self, cleanup: Callable[[], int]) -> None:
        interval = self.policy.cleanup_interval_seconds
        if interval is None or self.task is not None or self.policy.idle_timeout_seconds is None:
            return
        loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        self.task = loop.create_task(self._run(interval, cleanup), name="lre.session_cleanup")

    async def _run(self, interval: float, cleanup: Callable[[], int]) -> None:
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), interval)
                return
            except TimeoutError:
                pass
            try:
                await asyncio.to_thread(cleanup)
            except Exception as exc:
                logger.warning("sessions.cleanup_failed error_type=%s", type(exc).__name__)

    async def close(self) -> None:
        if self.task is not None:
            self.stop.set()
            await self.task
            self.task = None
