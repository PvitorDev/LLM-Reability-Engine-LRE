import hashlib
import hmac
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from lre.core.exceptions import (
    ContextBudgetExceededError,
    ContextSessionAlreadyExistsError,
    ContextSessionNotFoundError,
    MemoryIntegrityError,
)
from lre.core.models import Message, MessageRole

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


@dataclass(frozen=True, slots=True)
class _StoredMessage:
    message_id: str
    serialized_message: str
    priority: int
    critical: bool
    integrity_digest: str | None


class ContextManager:
    def __init__(self, token_counter: TokenCounter) -> None:
        self._token_counter = token_counter
        self._sessions: dict[tuple[str, str], list[_StoredMessage]] = {}
        self._critical_manifests: dict[tuple[str, str], dict[str, str]] = {}

    def create_session(self, tenant_id: str, session_id: str) -> None:
        key = self._session_key(tenant_id, session_id)
        if key in self._sessions:
            raise ContextSessionAlreadyExistsError(
                f"Session '{session_id}' already exists for tenant '{tenant_id}'"
            )
        self._sessions[key] = []
        self._critical_manifests[key] = {}

    def delete_session(self, tenant_id: str, session_id: str) -> None:
        key = self._session_key(tenant_id, session_id)
        self._require_session(tenant_id, session_id)
        del self._sessions[key]
        del self._critical_manifests[key]

    def append(
        self,
        tenant_id: str,
        session_id: str,
        message: Message,
        *,
        priority: int = 0,
        critical: bool = False,
    ) -> str:
        records = self._require_session(tenant_id, session_id)
        key = self._session_key(tenant_id, session_id)
        manifest = self._manifest_for(key)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError("priority must be an integer")

        serialized_message = message.model_dump_json()
        message_id = uuid4().hex
        is_critical = critical or message.role is MessageRole.SYSTEM
        digest = (
            self._integrity_digest(message_id, serialized_message, priority)
            if is_critical
            else None
        )
        records.append(
            _StoredMessage(
                message_id=message_id,
                serialized_message=serialized_message,
                priority=priority,
                critical=is_critical,
                integrity_digest=digest,
            )
        )
        if digest is not None:
            manifest[message_id] = digest
        return message_id

    def get_messages(self, tenant_id: str, session_id: str) -> tuple[Message, ...]:
        records = self._require_session(tenant_id, session_id)
        key = self._session_key(tenant_id, session_id)
        self._verify_records(records, self._manifest_for(key))
        return tuple(self._decode(record) for record in records)

    def verify_integrity(self, tenant_id: str, session_id: str) -> bool:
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
        key = self._session_key(tenant_id, session_id)
        records = self._require_session(tenant_id, session_id)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        original_records = tuple(records)
        manifest = self._manifest_for(key)
        original_manifest = dict(manifest)
        try:
            self._verify_records(records, original_manifest)

            critical_records = [record for record in records if record.critical]
            selected_ids = {record.message_id for record in critical_records}
            selected_tokens = self._count_tokens(critical_records)
            self._verify_records(records, original_manifest)
            if selected_tokens > max_tokens:
                raise ContextBudgetExceededError(
                    f"Critical messages require {selected_tokens} tokens, "
                    f"exceeding the {max_tokens}-token budget"
                )

            ranked_records = sorted(
                enumerate(records),
                key=lambda item: (-item[1].priority, -item[0]),
            )
            for _, record in ranked_records:
                if record.critical:
                    continue
                candidate_ids = selected_ids | {record.message_id}
                candidate_records = [
                    candidate
                    for candidate in records
                    if candidate.message_id in candidate_ids
                ]
                candidate_tokens = self._count_tokens(candidate_records)
                if candidate_tokens <= max_tokens:
                    selected_ids.add(record.message_id)
                    selected_tokens = candidate_tokens

            selected_records = [
                record for record in records if record.message_id in selected_ids
            ]
            omitted_records = [
                record for record in records if record.message_id not in selected_ids
            ]
            self._verify_records(selected_records, original_manifest)

            window = ContextWindow(
                tenant_id=tenant_id,
                session_id=session_id,
                messages=tuple(self._decode(record) for record in selected_records),
                token_count=selected_tokens,
                omitted_message_ids=tuple(
                    record.message_id for record in omitted_records
                ),
                integrity_verified=True,
            )
        except MemoryIntegrityError:
            self._sessions[key] = list(original_records)
            self._critical_manifests[key] = original_manifest
            raise

        self._sessions[key] = selected_records
        for record in omitted_records:
            logger.info(
                "Discarded context item id=%s reason=token_budget",
                record.message_id,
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
        try:
            return self._sessions[key]
        except KeyError as exc:
            raise ContextSessionNotFoundError(
                f"Session '{session_id}' does not exist for tenant '{tenant_id}'"
            ) from exc

    @staticmethod
    def _decode(record: _StoredMessage) -> Message:
        return Message.model_validate_json(record.serialized_message)

    def _count_tokens(self, records: list[_StoredMessage]) -> int:
        messages = tuple(self._decode(record) for record in records)
        token_count = self._token_counter(messages)
        if (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 0
        ):
            raise ValueError("token_counter must return a non-negative integer")
        return token_count

    @staticmethod
    def _integrity_digest(
        message_id: str,
        serialized_message: str,
        priority: int,
    ) -> str:
        payload = f"{message_id}\0{priority}\0{serialized_message}".encode()
        return hashlib.sha256(payload).hexdigest()

    def _manifest_for(self, key: tuple[str, str]) -> dict[str, str]:
        try:
            return self._critical_manifests[key]
        except KeyError as exc:
            raise MemoryIntegrityError("Critical memory manifest is missing") from exc

    @classmethod
    def _verify_records(
        cls,
        records: list[_StoredMessage],
        manifest: dict[str, str],
    ) -> None:
        record_ids = [record.message_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise MemoryIntegrityError("Memory contains duplicate item identifiers")

        critical_records = {
            record.message_id: record for record in records if record.critical
        }
        if critical_records.keys() != manifest.keys():
            raise MemoryIntegrityError("Critical memory items are missing or inconsistent")

        for message_id, expected_digest in manifest.items():
            record = critical_records[message_id]
            actual_digest = cls._integrity_digest(
                record.message_id,
                record.serialized_message,
                record.priority,
            )
            if (
                record.integrity_digest is None
                or not hmac.compare_digest(record.integrity_digest, actual_digest)
                or not hmac.compare_digest(expected_digest, actual_digest)
            ):
                raise MemoryIntegrityError(
                    f"Critical message '{message_id}' failed integrity verification"
                )
