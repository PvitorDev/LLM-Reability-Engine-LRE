from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from decimal import Decimal
from threading import RLock
from typing import Any, NoReturn
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from lre.core.exceptions import (
    ExecutionInterruptedError,
    GuardrailConfigurationError,
    GuardrailViolationError,
    ToolCallValidationError,
)
from lre.core.models import GenerateRequest, Usage
from lre.cost import calculate_usage_cost
from lre.guardrails.models import GuardrailPolicy, ToolCall, ToolDefinition
from lre.routing.models import ModelProfile

logger = logging.getLogger(__name__)


class ExecutionGuardrails:
    def __init__(self, policy: GuardrailPolicy | None = None) -> None:
        self.policy = policy or GuardrailPolicy()

    def begin(self) -> GuardrailExecution:
        return GuardrailExecution(self.policy)


class GuardrailExecution:
    def __init__(self, policy: GuardrailPolicy) -> None:
        self.policy = policy
        self.execution_id = str(uuid4())
        self._lock = RLock()
        self._iterations = 0
        self._calls = 0
        self._tool_calls = 0
        self._total_tokens = 0
        self._has_complete_token_usage = True
        self._estimated_cost_usd = Decimal(0)
        self._reserved_tokens = 0
        self._reserved_cost = Decimal(0)
        self._has_cost_estimate = False
        self._has_complete_cost_estimate = True
        self._request_fingerprints: set[str] = set()
        self._tool_call_fingerprints: set[str] = set()
        self._active_tasks: dict[asyncio.Task[Any], asyncio.AbstractEventLoop] = {}
        self._interrupted = False
        self._interrupt_reason = ""

    @property
    def total_tokens(self) -> int | None:
        return self._total_tokens if self._has_complete_token_usage else None

    @property
    def estimated_cost_usd(self) -> float | None:
        if not self._has_cost_estimate or not self._has_complete_cost_estimate:
            return None
        return float(self._estimated_cost_usd)

    def start_iteration(self, request: GenerateRequest) -> GenerateRequest:
        fingerprint = hashlib.sha256(request.model_dump_json().encode("utf-8")).hexdigest()
        with self._lock:
            self._ensure_active()
            if self._iterations >= self.policy.max_iterations:
                self._block("max_iterations", "Execution iteration limit exceeded")
            if fingerprint in self._request_fingerprints:
                self._block("repeated_request", "Repeated execution request detected")
            if not self._has_complete_token_usage:
                self._block(
                    "usage_unavailable",
                    "Provider token usage is incomplete; token limits cannot be enforced",
                )
            if (
                self.policy.max_cost_usd is not None
                and self._has_cost_estimate
                and not self._has_complete_cost_estimate
            ):
                self._block(
                    "usage_unavailable",
                    "Provider token usage is incomplete; cost limits cannot be enforced",
                )

            remaining_tokens = self.policy.max_total_tokens - self._total_tokens
            if remaining_tokens <= 0:
                self._block("max_total_tokens", "Execution token limit exceeded")

            requested_output = request.max_tokens
            if requested_output is not None and requested_output > self.policy.max_output_tokens:
                self._block("max_output_tokens", "Requested output exceeds the token limit")
            if requested_output is not None and requested_output > remaining_tokens:
                self._block(
                    "max_total_tokens",
                    "Requested output exceeds the remaining token budget",
                )

            self._iterations += 1
            self._request_fingerprints.add(fingerprint)
            if requested_output is None:
                return request.model_copy(
                    update={
                        "max_tokens": min(
                            self.policy.max_output_tokens,
                            remaining_tokens,
                        )
                    }
                )
            return request

    def remaining_budget(self) -> tuple[int, Decimal | None]:
        with self._lock:
            tokens = self.policy.max_total_tokens - self._total_tokens - self._reserved_tokens
            limit = self.policy.max_cost_usd
            if limit is None:
                return tokens, None
            return tokens, Decimal(str(limit)) - self._estimated_cost_usd - self._reserved_cost

    def reserve_call(
        self, request: GenerateRequest, profile: ModelProfile | None, inputs: int
    ) -> tuple[GenerateRequest, tuple[int, Decimal]]:
        """Keep uncertain attempts reserved until the execution ends."""
        if type(inputs) is not int or inputs < 0:
            raise GuardrailConfigurationError("Invalid input token count")
        with self._lock:
            self._ensure_active()
            if not self._has_complete_token_usage:
                self._block("usage_unavailable", "Incomplete usage")
            available = self.policy.max_total_tokens - self._total_tokens - self._reserved_tokens
            output = min(request.max_tokens or self.policy.max_output_tokens, available - inputs)
            if output < 1:
                self._block("max_total_tokens", "Insufficient tokens for input and output")
            cost = Decimal(0)
            limit = self.policy.max_cost_usd
            if limit is not None:
                if profile is None:
                    raise GuardrailConfigurationError("Cost limits require a profile")
                remaining = Decimal(str(limit)) - self._estimated_cost_usd - self._reserved_cost
                input_rate = Decimal(str(profile.input_cost_per_million))
                output_rate = Decimal(str(profile.output_cost_per_million))
                balance = remaining * 1_000_000 - input_rate * inputs
                if balance < output_rate:
                    self._block("max_cost_usd", "Insufficient cost budget")
                if output_rate and balance < output * output_rate:
                    output = int(balance // output_rate)
                cost = (inputs * input_rate + output * output_rate) / 1_000_000
            self.before_provider_call()
            self._reserved_tokens += inputs + output
            self._reserved_cost += cost
            return request.model_copy(update={"max_tokens": output}), (inputs + output, cost)

    def before_provider_call(self) -> None:
        with self._lock:
            self._ensure_active()
            if self._calls >= self.policy.max_calls:
                self._block("max_calls", "Provider call limit exceeded")
            self._calls += 1

    def register_task(self, task: asyncio.Task[Any]) -> None:
        with self._lock:
            self._ensure_active()
            self._active_tasks[task] = task.get_loop()

    def unregister_task(self, task: asyncio.Task[Any]) -> None:
        with self._lock:
            self._active_tasks.pop(task, None)

    def require_cost_tracking(self, profile: ModelProfile | None) -> None:
        if self.policy.max_cost_usd is not None and profile is None:
            raise GuardrailConfigurationError(
                "A configured model profile is required to enforce the cost limit"
            )

    def block(
        self,
        code: str,
        message: str,
        *,
        error_type: type[GuardrailViolationError] = GuardrailViolationError,
    ) -> NoReturn:
        self._block(code, message, error_type=error_type)

    def record_usage(
        self,
        usage: Usage,
        profile: ModelProfile | None,
        reservation: tuple[int, Decimal] = (0, Decimal(0)),
    ) -> None:
        with self._lock:
            self._ensure_active()
            self._reserved_tokens -= reservation[0]
            self._reserved_cost -= reservation[1]
            known_tokens = tuple(
                count for count in (usage.input_tokens, usage.output_tokens) if count is not None
            )
            if len(known_tokens) != 2:
                self._has_complete_token_usage = False
            self._total_tokens += sum(known_tokens)
            if self._total_tokens > self.policy.max_total_tokens:
                self._block("max_total_tokens", "Execution token limit exceeded")
            if (
                usage.output_tokens is not None
                and usage.output_tokens > self.policy.max_output_tokens
            ):
                self._block("max_output_tokens", "Execution output token limit exceeded")

            if profile is not None:
                self._has_cost_estimate = True
                input_cost, output_cost = calculate_usage_cost(usage, profile)
                if input_cost is None or output_cost is None:
                    self._has_complete_cost_estimate = False
                if input_cost is not None:
                    self._estimated_cost_usd += input_cost
                if output_cost is not None:
                    self._estimated_cost_usd += output_cost
                limit = self.policy.max_cost_usd
                if limit is not None and not self._has_complete_cost_estimate:
                    self._block("usage_unavailable", "Incomplete usage for cost limit")
                if limit is not None and self._estimated_cost_usd > Decimal(str(limit)):
                    self._block("max_cost_usd", "Execution cost limit exceeded")

    def validate_tool_call(
        self,
        call: ToolCall,
        tools: list[ToolDefinition] | tuple[ToolDefinition, ...],
    ) -> BaseModel:
        with self._lock:
            self._ensure_active()
            if self._tool_calls >= self.policy.max_tool_calls:
                self._block("max_tool_calls", "Tool call limit exceeded")
            fingerprint = hashlib.sha256(
                json.dumps(
                    call.model_dump(mode="json"),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if fingerprint in self._tool_call_fingerprints:
                self._block(
                    "repeated_tool_call",
                    "Repeated tool call detected",
                    error_type=ToolCallValidationError,
                )
            self._tool_calls += 1
            self._tool_call_fingerprints.add(fingerprint)

        definitions = {tool.name: tool for tool in tools}
        if len(definitions) != len(tools):
            raise GuardrailConfigurationError("Tool names must be unique")

        definition = definitions.get(call.name)
        if definition is None:
            self._block(
                "unknown_tool",
                f"Tool '{call.name}' is not declared",
                error_type=ToolCallValidationError,
            )

        try:
            return definition.arguments_model.model_validate(call.arguments)
        except ValidationError:
            self._block(
                "invalid_tool_arguments",
                f"Arguments for tool '{call.name}' are invalid",
                error_type=ToolCallValidationError,
            )

    def interrupt(self, reason: str = "Execution interrupted") -> None:
        with self._lock:
            if self._interrupted:
                return
            self._interrupted = True
            self._interrupt_reason = reason
        self._cancel_active_tasks()
        logger.warning(
            "guardrails.blocked execution_id=%s code=interrupted",
            self.execution_id,
        )

    def _ensure_active(self) -> None:
        if self._interrupted:
            self._block(
                "interrupted",
                f"Execution has been interrupted: {self._interrupt_reason}",
                error_type=ExecutionInterruptedError,
            )

    def _cancel_active_tasks(self) -> None:
        with self._lock:
            active_tasks = tuple(self._active_tasks.items())
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        for task, loop in active_tasks:
            if task is current_task or loop.is_closed():
                continue
            loop.call_soon_threadsafe(task.cancel)

    def _block(
        self,
        code: str,
        message: str,
        *,
        error_type: type[GuardrailViolationError] = GuardrailViolationError,
    ) -> NoReturn:
        with self._lock:
            if not self._interrupted:
                self._interrupt_reason = message
            self._interrupted = True
        self._cancel_active_tasks()
        logger.warning(
            "guardrails.blocked execution_id=%s code=%s",
            self.execution_id,
            code,
        )
        raise error_type(message, code=code, execution_id=self.execution_id)
