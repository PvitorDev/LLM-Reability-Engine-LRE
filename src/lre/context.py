import hashlib
import hmac
import json
import logging
import math
import time
from bisect import bisect_left
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from threading import RLock
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lre.context_storage import ContextStore, SQLiteContextStore
from lre.core.exceptions import (
    ContextBudgetExceededError,
    ContextPersistenceError,
    ContextSessionAlreadyExistsError,
    ContextSessionNotFoundError,
    MemoryIntegrityError,
)
from lre.core.models import Message, MessageRole
from lre.observability import Tracer
from lre.observability.operations import Operations
from lre.retrieval.adaptive import ContextPolicy, RetrievalReport, retrieve
from lre.sessions import SessionPolicy, Sessions

TokenCounter = Callable[[tuple[Message, ...]], int]
logger = logging.getLogger(__name__)


class ContextWindow(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    messages: tuple[Message, ...]
    token_count: int = Field(ge=0)
    omitted_message_ids: tuple[str, ...] = ()
    integrity_verified: Literal[True] = True
    selected_message_ids: tuple[str, ...] = ()
    retrieval: RetrievalReport | None = None


@dataclass(frozen=True, slots=True)
class _StoredMessage:
    message_id: str
    serialized_message: str
    priority: int
    critical: bool
    integrity_digest: str | None
    created_at: float


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    max_messages: int | None = None
    max_age_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_messages is not None and (
            isinstance(self.max_messages, bool)
            or not isinstance(self.max_messages, int)
            or self.max_messages <= 0
        ):
            raise ValueError("max_messages must be a positive integer or None")
        if self.max_age_seconds is not None and (
            isinstance(self.max_age_seconds, bool)
            or not isinstance(self.max_age_seconds, (int, float))
            or not math.isfinite(self.max_age_seconds)
            or self.max_age_seconds <= 0
        ):
            raise ValueError("max_age_seconds must be a positive finite number or None")


@dataclass(frozen=True, slots=True)
class _PendingTurn:
    window: ContextWindow
    revision: str
    records: list[_StoredMessage]
    manifest: dict[str, str]
    omitted: list[tuple[_StoredMessage, str]]


class ContextManager:
    def __init__(
        self,
        token_counter: TokenCounter,
        *,
        additive_tokens: bool = False,
        retention_policy: RetentionPolicy | None = None,
        store: ContextStore | None = None,
        session_policy: SessionPolicy | None = None,
        clock: Callable[[], float] = time.time,
        tracer: Tracer | None = None,
    ) -> None:
        self._token_counter = token_counter
        self._additive_tokens = additive_tokens
        self._sessions: dict[tuple[str, str], list[_StoredMessage]] = {}
        self._critical_manifests: dict[tuple[str, str], dict[str, str]] = {}
        self._retention_policy = retention_policy or RetentionPolicy()
        self._store = store
        self._operations = Operations(tracer)
        self._instrumented = tracer is not None
        self._lifecycle: Sessions | None = None
        if session_policy is not None:
            if store is not None and not isinstance(store, SQLiteContextStore):
                raise ValueError("Session policies require memory or SQLite storage")
            self._lifecycle = Sessions(session_policy, store, clock, self._operations)
        self._lock = RLock()
        self._revisions: dict[tuple[str, str], str] = {}

        self._report_sessions()

    def _report_sessions(self) -> None:
        if self._instrumented:
            with suppress(Exception):
                self._operations.emit("sessions.active", self.session_count)

    @property
    def uses_persistent_store(self) -> bool:
        return self._store is not None

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            if isinstance(self._store, SQLiteContextStore):
                with self._store.transaction():
                    yield
            else:
                yield

    @property
    def session_count(self) -> int:
        with self._lock:
            if isinstance(self._store, SQLiteContextStore):
                return self._store.count_sessions()
            return len(self._sessions)

    def start_cleanup(self) -> None:
        if self._lifecycle is not None:
            self._lifecycle.start(self.cleanup_sessions)

    async def aclose(self) -> None:
        if self._lifecycle is not None:
            await self._lifecycle.close()

    @property
    def tracks_idle_sessions(self) -> bool:
        return (
            self._lifecycle is not None and self._lifecycle.policy.idle_timeout_seconds is not None
        )

    def _protect(self, key: tuple[str, str], lease: str, timeout: float) -> None:
        if self._lifecycle is not None:
            with self._transaction():
                self._require_session(*key)
                self._lifecycle.acquire(key, lease, timeout)

    def _release(self, key: tuple[str, str], lease: str) -> None:
        if self._lifecycle is not None:
            with self._transaction():
                self._lifecycle.release(key, lease)

    def _forget(self, key: tuple[str, str]) -> None:
        self._revisions.pop(key, None)
        self._sessions.pop(key, None)
        self._critical_manifests.pop(key, None)
        if self._lifecycle is not None:
            self._lifecycle.activity.pop(key, None)
            self._lifecycle.leases.pop(key, None)

    def _expire_idle(self) -> int:
        if self._lifecycle is None:
            return 0
        keys = self._lifecycle.expired()
        for key in keys:
            self._forget(key)
        if keys:
            self._operations.emit("sessions.expired", len(keys))
        return len(keys)

    def cleanup_sessions(self) -> int:
        with self._transaction():
            count = self._expire_idle()
            if isinstance(self._store, SQLiteContextStore):
                self._sessions.clear()
                self._critical_manifests.clear()
                self._revisions.clear()
        self._report_sessions()
        return count

    def create_session(self, tenant_id: str, session_id: str) -> None:
        with self._transaction():
            key = self._session_key(tenant_id, session_id)
            self._expire_idle()
            if self._load_persisted_session(key):
                raise ContextSessionAlreadyExistsError(
                    f"Session '{session_id}' already exists for tenant '{tenant_id}'"
                )
            if self._lifecycle is not None:
                self._lifecycle.admit(tenant_id)
            self._persist(key, [], {})
            if self._lifecycle is not None:
                self._lifecycle.touch(key, creating=True)
            self._sessions[key] = []
            self._critical_manifests[key] = {}
        self._report_sessions()

    def delete_session(self, tenant_id: str, session_id: str) -> None:
        with self._transaction():
            key = self._session_key(tenant_id, session_id)
            self._require_session(tenant_id, session_id)
            if self._store is not None:
                self._store.delete_session(*key)
            self._forget(key)
        self._operations.emit("sessions.discarded")
        self._report_sessions()

    def append(
        self,
        tenant_id: str,
        session_id: str,
        message: Message,
        *,
        priority: int = 0,
        critical: bool = False,
    ) -> str:
        with self._transaction():
            records = self._require_session(tenant_id, session_id)
            key = self._session_key(tenant_id, session_id)
            manifest = self._manifest_for(key)
            if isinstance(priority, bool) or not isinstance(priority, int):
                raise ValueError("priority must be an integer")
            if not isinstance(critical, bool):
                raise ValueError("critical must be a boolean")

            candidate_manifest = dict(manifest)
            record = self._new_record(
                message,
                priority=priority,
                critical=critical,
                manifest=candidate_manifest,
            )
            candidate_records = [*records, record]
            self._verify_records(candidate_records, candidate_manifest)
            retained_records, omitted_records = self._apply_retention(
                candidate_records,
                candidate_manifest,
            )
            self._verify_records(retained_records, candidate_manifest)
            self._persist(key, retained_records, candidate_manifest)
            self._sessions[key] = retained_records
            self._critical_manifests[key] = candidate_manifest
            for record, reason in omitted_records:
                logger.info(
                    "Discarded context item id=%s reason=%s",
                    record.message_id,
                    reason,
                )
            return record.message_id

    def append_and_compact(
        self,
        tenant_id: str,
        session_id: str,
        messages: tuple[Message, ...],
        *,
        max_tokens: int,
    ) -> ContextWindow:
        with self._transaction():
            turn = self._prepare_turn(tenant_id, session_id, messages, max_tokens=max_tokens)
            self._save_turn(turn, None)
            return turn.window

    def retrieve(
        self,
        tenant_id: str,
        session_id: str,
        query: str,
        *,
        max_tokens: int,
        policy: ContextPolicy | None = None,
    ) -> ContextWindow:
        message = Message(role=MessageRole.USER, content=query)
        return self._prepare_turn(
            tenant_id,
            session_id,
            (message,),
            max_tokens=max_tokens,
            policy=policy or ContextPolicy(),
        ).window

    def _prepare_turn(
        self,
        tenant_id: str,
        session_id: str,
        messages: tuple[Message, ...],
        *,
        max_tokens: int,
        policy: ContextPolicy | None = None,
    ) -> _PendingTurn:
        with self._lock:
            key = self._session_key(tenant_id, session_id)
            records = self._require_session(tenant_id, session_id)
            self._validate_max_tokens(max_tokens)
            original_manifest = dict(self._manifest_for(key))
            revision = self._revisions[key]
            self._verify_records(records, original_manifest)
            candidate_records = list(records)
            candidate_manifest = dict(original_manifest)
            for message in messages:
                candidate_records.append(
                    self._new_record(
                        message,
                        priority=0,
                        critical=message.role is MessageRole.SYSTEM,
                        manifest=candidate_manifest,
                    )
                )

            required = frozenset(r.message_id for r in candidate_records[len(records) :])
            retained_records, retention_discards = self._apply_retention(
                candidate_records,
                candidate_manifest,
                required,
            )
            report = None
            selected_history: tuple[str, ...] = ()
            if policy is None:
                selected_records, selected_tokens = self._select_records(
                    retained_records,
                    candidate_manifest,
                    max_tokens,
                    required,
                )
            else:
                self._verify_records(retained_records, candidate_manifest)
                history_size = len(retained_records) - len(messages)
                indices, selected_tokens, report = retrieve(
                    tuple(self._decode(r) for r in retained_records),
                    [r.message_id for r in retained_records],
                    [r.priority for r in retained_records],
                    {
                        i
                        for i, r in enumerate(retained_records)
                        if r.critical or r.message_id in required
                    },
                    history_size,
                    policy,
                    max_tokens,
                    self._count_tokens,
                    self._additive_tokens,
                )
                selected_records = [retained_records[i] for i in indices]
                selected_history = tuple(
                    retained_records[i].message_id for i in indices if i < history_size
                )
                self._operations.emit("context.selected_tokens", selected_tokens)
                if report.expanded:
                    self._operations.emit("context.expansions")
                if report.quality.relevance_coverage is not None:
                    self._operations.emit(
                        "context.relevance_coverage", report.quality.relevance_coverage
                    )
            self._verify_records(records, original_manifest)
            selected_ids = {record.message_id for record in selected_records}
            retention_reasons = {record.message_id: reason for record, reason in retention_discards}
            omitted_records = [
                (record, retention_reasons.get(record.message_id, "token_budget"))
                for record in candidate_records
                if record.message_id not in selected_ids
            ]
            window = ContextWindow(
                tenant_id=tenant_id,
                session_id=session_id,
                messages=tuple(self._decode(record) for record in selected_records),
                token_count=selected_tokens,
                omitted_message_ids=tuple(record.message_id for record, _ in omitted_records),
                integrity_verified=True,
                retrieval=report,
                selected_message_ids=selected_history,
            )
            if policy is not None:
                return _PendingTurn(
                    window, revision, retained_records, candidate_manifest, retention_discards
                )
            return _PendingTurn(
                window, revision, selected_records, candidate_manifest, omitted_records
            )

    def _finish_turn(self, turn: _PendingTurn, content: str) -> None:
        with self._transaction():
            key = turn.window.tenant_id, turn.window.session_id
            if not self._load_persisted_session(key) or self._revisions[key] != turn.revision:
                raise ContextPersistenceError("Session changed during generation")
            self._save_turn(turn, content)

    def _save_turn(self, turn: _PendingTurn, content: str | None) -> None:
        key = turn.window.tenant_id, turn.window.session_id
        records = turn.records
        omitted = list(turn.omitted)
        if content:
            reply = self._new_record(
                Message(role=MessageRole.ASSISTANT, content=content),
                priority=0,
                critical=False,
                manifest=turn.manifest,
            )
            records, discarded = self._apply_retention([*records, reply], turn.manifest)
            omitted.extend(discarded)
        self._verify_records(records, turn.manifest)
        self._persist(key, records, turn.manifest)
        self._sessions[key] = records
        self._critical_manifests[key] = turn.manifest
        for record, reason in omitted:
            logger.info("Discarded context item id=%s reason=%s", record.message_id, reason)

    def purge_expired(self, tenant_id: str, session_id: str) -> tuple[str, ...]:
        with self._transaction():
            key = self._session_key(tenant_id, session_id)
            records = self._require_session(tenant_id, session_id)
            manifest = dict(self._manifest_for(key))
            self._verify_records(records, manifest)
            expired_records = self._expired_records(records)
            if not expired_records:
                return ()

            expired_ids = {record.message_id for record in expired_records}
            retained_records = [
                record for record in records if record.message_id not in expired_ids
            ]
            self._verify_records(retained_records, manifest)
            self._persist(key, retained_records, manifest)
            self._sessions[key] = retained_records
            self._critical_manifests[key] = manifest
            for record in expired_records:
                logger.info(
                    "Discarded context item id=%s reason=retention_ttl",
                    record.message_id,
                )
            return tuple(record.message_id for record in expired_records)

    def get_messages(self, tenant_id: str, session_id: str) -> tuple[Message, ...]:
        with self._lock:
            records = self._require_session(tenant_id, session_id)
            key = self._session_key(tenant_id, session_id)
            self._verify_records(records, self._manifest_for(key))
            return tuple(self._decode(record) for record in records)

    def verify_integrity(self, tenant_id: str, session_id: str) -> bool:
        with self._lock:
            records = self._require_session(tenant_id, session_id)
            key = self._session_key(tenant_id, session_id)
            self._verify_records(records, self._manifest_for(key))
            return True

    def compact(
        self,
        tenant_id: str,
        session_id: str,
        *,
        max_tokens: int,
    ) -> ContextWindow:
        with self._transaction():
            key = self._session_key(tenant_id, session_id)
            records = self._require_session(tenant_id, session_id)
            self._validate_max_tokens(max_tokens)
            original_records = tuple(records)
            original_manifest = dict(self._manifest_for(key))
            try:
                self._verify_records(records, original_manifest)
                retained_records, retention_discards = self._apply_retention(
                    records,
                    original_manifest,
                )
                selected_records, selected_tokens = self._select_records(
                    retained_records,
                    original_manifest,
                    max_tokens,
                )
                self._verify_records(records, original_manifest)
                selected_ids = {record.message_id for record in selected_records}
                retention_reasons = {
                    record.message_id: reason for record, reason in retention_discards
                }
                omitted_records = [
                    (
                        record,
                        retention_reasons.get(record.message_id, "token_budget"),
                    )
                    for record in records
                    if record.message_id not in selected_ids
                ]
                self._verify_records(selected_records, original_manifest)

                window = ContextWindow(
                    tenant_id=tenant_id,
                    session_id=session_id,
                    messages=tuple(self._decode(record) for record in selected_records),
                    token_count=selected_tokens,
                    omitted_message_ids=tuple(record.message_id for record, _ in omitted_records),
                    integrity_verified=True,
                )
                self._persist(key, selected_records, original_manifest)
            except (MemoryIntegrityError, ContextPersistenceError):
                self._sessions[key] = list(original_records)
                self._critical_manifests[key] = original_manifest
                raise

            self._sessions[key] = selected_records
            for record, reason in omitted_records:
                logger.info(
                    "Discarded context item id=%s reason=%s",
                    record.message_id,
                    reason,
                )
            return window

    @staticmethod
    def _session_key(tenant_id: str, session_id: str) -> tuple[str, str]:
        if not tenant_id or tenant_id != tenant_id.strip():
            raise ValueError("tenant_id must not be empty or have surrounding whitespace")
        if not session_id or session_id != session_id.strip():
            raise ValueError("session_id must not be empty or have surrounding whitespace")
        return tenant_id, session_id

    def _require_session(self, tenant_id: str, session_id: str) -> list[_StoredMessage]:
        key = self._session_key(tenant_id, session_id)
        if self._load_persisted_session(key):
            if self._lifecycle is None or self._lifecycle.touch(key):
                return self._sessions[key]
        raise ContextSessionNotFoundError(
            f"Session '{session_id}' does not exist for tenant '{tenant_id}'"
        )

    @staticmethod
    def _decode(record: _StoredMessage) -> Message:
        return Message.model_validate_json(record.serialized_message)

    def _count_tokens(self, messages: tuple[Message, ...]) -> int:
        token_count = self._token_counter(messages)
        if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0:
            raise ValueError("token_counter must return a non-negative integer")
        return token_count

    @staticmethod
    def _integrity_digest(
        message_id: str,
        serialized_message: str,
        priority: int,
        created_at: float,
    ) -> str:
        payload = (f"{message_id}\0{priority}\0{created_at.hex()}\0{serialized_message}").encode()
        return hashlib.sha256(payload).hexdigest()

    def _manifest_for(self, key: tuple[str, str]) -> dict[str, str]:
        try:
            return self._critical_manifests[key]
        except KeyError as exc:
            raise MemoryIntegrityError("Critical memory manifest is missing") from exc

    @staticmethod
    def _validate_max_tokens(max_tokens: int) -> None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")

    def _new_record(
        self,
        message: Message,
        *,
        priority: int,
        critical: bool,
        manifest: dict[str, str],
    ) -> _StoredMessage:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError("priority must be an integer")
        message_id = uuid4().hex
        serialized_message = message.model_dump_json()
        is_critical = critical or message.role is MessageRole.SYSTEM
        created_at = time.time()
        if not math.isfinite(created_at) or created_at < 0:
            raise ValueError("system clock returned an invalid timestamp")
        digest = (
            self._integrity_digest(
                message_id,
                serialized_message,
                priority,
                created_at,
            )
            if is_critical
            else None
        )
        if digest is not None:
            manifest[message_id] = digest
        return _StoredMessage(
            message_id=message_id,
            serialized_message=serialized_message,
            priority=priority,
            critical=is_critical,
            integrity_digest=digest,
            created_at=created_at,
        )

    def _apply_retention(
        self,
        records: list[_StoredMessage],
        manifest: dict[str, str],
        required: frozenset[str] = frozenset(),
    ) -> tuple[list[_StoredMessage], list[tuple[_StoredMessage, str]]]:
        expired_records = [
            r for r in self._expired_records(records) if r.message_id not in required
        ]
        expired_ids = {record.message_id for record in expired_records}
        active_records = [record for record in records if record.message_id not in expired_ids]
        discard_reasons = {record.message_id: "retention_ttl" for record in expired_records}
        max_messages = self._retention_policy.max_messages
        if max_messages is None or len(active_records) <= max_messages:
            return active_records, [
                (record, discard_reasons[record.message_id])
                for record in records
                if record.message_id in discard_reasons
            ]

        critical_ids = {
            record.message_id
            for record in active_records
            if record.critical or record.message_id in required
        }
        noncritical_records = [
            (index, record)
            for index, record in enumerate(active_records)
            if record.message_id not in critical_ids
        ]
        available_slots = max(0, max_messages - len(critical_ids))
        ranked_records = sorted(
            noncritical_records,
            key=lambda item: (-item[1].priority, -item[0]),
        )
        retained_ids = critical_ids | {
            record.message_id for _, record in ranked_records[:available_slots]
        }
        retained = [record for record in active_records if record.message_id in retained_ids]
        for record in active_records:
            if record.message_id not in retained_ids:
                discard_reasons[record.message_id] = "retention_limit"
        omitted = [
            (record, discard_reasons[record.message_id])
            for record in records
            if record.message_id in discard_reasons
        ]
        self._verify_records(retained, manifest)
        return retained, omitted

    def _expired_records(self, records: list[_StoredMessage]) -> list[_StoredMessage]:
        max_age_seconds = self._retention_policy.max_age_seconds
        if max_age_seconds is None:
            return []
        cutoff = time.time() - max_age_seconds
        return [record for record in records if not record.critical and record.created_at < cutoff]

    def _select_records(
        self,
        records: list[_StoredMessage],
        manifest: dict[str, str],
        max_tokens: int,
        required: frozenset[str] = frozenset(),
    ) -> tuple[list[_StoredMessage], int]:
        self._verify_records(records, manifest)
        critical_records = [
            record for record in records if record.critical or record.message_id in required
        ]
        selected_ids = {record.message_id for record in critical_records}
        decoded = tuple(self._decode(record) for record in records)
        indices = [i for i, r in enumerate(records) if r.message_id in selected_ids]
        messages = tuple(decoded[i] for i in indices)
        selected_tokens = self._count_tokens(messages)
        self._verify_records(records, manifest)
        if selected_tokens > max_tokens:
            label = "Current and critical messages" if required else "Critical messages"
            raise ContextBudgetExceededError(
                f"{label} require {selected_tokens} tokens, exceeding the {max_tokens}-token budget"
            )

        ranked_records = sorted(
            enumerate(records),
            key=lambda item: (-item[1].priority, -item[0]),
        )
        for index, record in ranked_records:
            if record.message_id in selected_ids:
                continue
            if self._additive_tokens:
                candidate_tokens = selected_tokens + self._count_tokens((decoded[index],))
            else:
                pos = bisect_left(indices, index)
                candidate = messages[:pos] + (decoded[index],) + messages[pos:]
                candidate_tokens = self._count_tokens(candidate)
                if candidate_tokens <= max_tokens:
                    indices.insert(pos, index)
                    messages = candidate
            if candidate_tokens <= max_tokens:
                selected_ids.add(record.message_id)
                selected_tokens = candidate_tokens

        selected_records = [record for record in records if record.message_id in selected_ids]
        self._verify_records(selected_records, manifest)
        return selected_records, selected_tokens

    def _persist(
        self,
        key: tuple[str, str],
        records: list[_StoredMessage],
        manifest: dict[str, str],
    ) -> None:
        revision = uuid4().hex
        if self._store is None:
            self._revisions[key] = revision
            return
        state = json.dumps(
            {
                "revision": revision,
                "manifest": manifest,
                "records": [
                    {
                        "message_id": record.message_id,
                        "serialized_message": record.serialized_message,
                        "priority": record.priority,
                        "critical": record.critical,
                        "integrity_digest": record.integrity_digest,
                        "created_at": record.created_at,
                    }
                    for record in records
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self._store.save_session(*key, state)
        self._revisions[key] = revision

    def _load_persisted_session(self, key: tuple[str, str]) -> bool:
        if self._store is None:
            return key in self._sessions
        state = self._store.load_session(*key)
        if state is None:
            self._revisions.pop(key, None)
            self._sessions.pop(key, None)
            self._critical_manifests.pop(key, None)
            return False
        records, manifest, revision = self._deserialize_state(state)
        self._revisions[key] = revision
        self._verify_records(records, manifest)
        self._sessions[key] = records
        self._critical_manifests[key] = manifest
        return True

    @staticmethod
    def _deserialize_state(state: str) -> tuple[list[_StoredMessage], dict[str, str], str]:
        try:
            payload = json.loads(state)
        except json.JSONDecodeError as exc:
            raise MemoryIntegrityError("Persisted context state is malformed") from exc
        if not isinstance(payload, dict):
            raise MemoryIntegrityError("Persisted context state is inconsistent")
        raw_records = payload.get("records")
        raw_manifest = payload.get("manifest")
        if not isinstance(raw_records, list) or not isinstance(raw_manifest, dict):
            raise MemoryIntegrityError("Persisted context state is inconsistent")

        records: list[_StoredMessage] = []
        for raw_record in raw_records:
            if not isinstance(raw_record, dict):
                raise MemoryIntegrityError("Persisted context record is inconsistent")
            message_id = raw_record.get("message_id")
            serialized_message = raw_record.get("serialized_message")
            priority = raw_record.get("priority")
            critical = raw_record.get("critical")
            digest = raw_record.get("integrity_digest")
            created_at = raw_record.get("created_at")
            if (
                not isinstance(message_id, str)
                or not isinstance(serialized_message, str)
                or isinstance(priority, bool)
                or not isinstance(priority, int)
                or not isinstance(critical, bool)
                or (digest is not None and not isinstance(digest, str))
                or isinstance(created_at, bool)
                or not isinstance(created_at, (int, float))
                or not math.isfinite(created_at)
                or created_at < 0
            ):
                raise MemoryIntegrityError("Persisted context record is inconsistent")
            records.append(
                _StoredMessage(
                    message_id=message_id,
                    serialized_message=serialized_message,
                    priority=priority,
                    critical=critical,
                    integrity_digest=digest,
                    created_at=float(created_at),
                )
            )
        if not all(
            isinstance(message_id, str) and isinstance(digest, str)
            for message_id, digest in raw_manifest.items()
        ):
            raise MemoryIntegrityError("Persisted critical manifest is inconsistent")
        manifest = {
            message_id: digest
            for message_id, digest in raw_manifest.items()
            if isinstance(message_id, str) and isinstance(digest, str)
        }
        revision = payload.get("revision")
        if revision is None:
            revision = hashlib.sha256(state.encode()).hexdigest()
        if not isinstance(revision, str):
            raise MemoryIntegrityError("Invalid session revision")
        return records, manifest, revision

    @classmethod
    def _verify_records(
        cls,
        records: list[_StoredMessage],
        manifest: dict[str, str],
    ) -> None:
        record_ids = [record.message_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise MemoryIntegrityError("Memory contains duplicate item identifiers")

        for record in records:
            try:
                Message.model_validate_json(record.serialized_message)
            except ValidationError as exc:
                raise MemoryIntegrityError(
                    f"Memory item '{record.message_id}' is malformed"
                ) from exc

        critical_records = {record.message_id: record for record in records if record.critical}
        if critical_records.keys() != manifest.keys():
            raise MemoryIntegrityError("Critical memory items are missing or inconsistent")

        for message_id, expected_digest in manifest.items():
            record = critical_records[message_id]
            actual_digest = cls._integrity_digest(
                record.message_id,
                record.serialized_message,
                record.priority,
                record.created_at,
            )
            if (
                record.integrity_digest is None
                or not hmac.compare_digest(record.integrity_digest, actual_digest)
                or not hmac.compare_digest(expected_digest, actual_digest)
            ):
                raise MemoryIntegrityError(
                    f"Critical message '{message_id}' failed integrity verification"
                )
