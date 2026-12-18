import pytest
from pydantic import BaseModel, Field

from lre.core.exceptions import (
    ExecutionInterruptedError,
    GuardrailViolationError,
    ToolCallValidationError,
)
from lre.core.models import GenerateRequest, Message, MessageRole, Usage
from lre.guardrails import ExecutionGuardrails, GuardrailPolicy, ToolCall, ToolDefinition
from lre.routing import ModelProfile


class SearchArguments(BaseModel):
    query: str = Field(min_length=2)


def _request(content: str = "Hello") -> GenerateRequest:
    return GenerateRequest(
        messages=[Message(role=MessageRole.USER, content=content)],
    )


def test_execution_rejects_a_repeated_request() -> None:
    execution = ExecutionGuardrails().begin()

    execution.start_iteration(_request())
    with pytest.raises(GuardrailViolationError) as error:
        execution.start_iteration(_request())

    assert error.value.code == "repeated_request"


def test_execution_enforces_iteration_and_provider_call_limits() -> None:
    policy = GuardrailPolicy(max_iterations=1, max_calls=1)

    call_execution = ExecutionGuardrails(policy).begin()
    call_execution.start_iteration(_request())
    call_execution.before_provider_call()
    with pytest.raises(GuardrailViolationError) as call_error:
        call_execution.before_provider_call()

    iteration_execution = ExecutionGuardrails(policy).begin()
    iteration_execution.start_iteration(_request())
    with pytest.raises(GuardrailViolationError) as iteration_error:
        iteration_execution.start_iteration(_request("Different request"))

    assert call_error.value.code == "max_calls"
    assert iteration_error.value.code == "max_iterations"


def test_execution_enforces_token_and_cost_budgets() -> None:
    token_execution = ExecutionGuardrails(
        GuardrailPolicy(max_total_tokens=2)
    ).begin()
    token_execution.start_iteration(_request())
    with pytest.raises(GuardrailViolationError) as token_error:
        token_execution.record_usage(Usage(input_tokens=2, output_tokens=1), None)

    cost_execution = ExecutionGuardrails(
        GuardrailPolicy(max_cost_usd=0.000001)
    ).begin()
    cost_execution.start_iteration(_request())
    profile = ModelProfile(
        provider="test",
        model="model",
        pricing_version="test-v1",
        input_cost_per_million=1,
        output_cost_per_million=1,
        expected_latency_ms=100,
    )
    cost_execution.require_cost_tracking(profile)
    with pytest.raises(GuardrailViolationError) as cost_error:
        cost_execution.record_usage(Usage(input_tokens=1, output_tokens=1), profile)

    assert token_error.value.code == "max_total_tokens"
    assert cost_error.value.code == "max_cost_usd"


def test_execution_enforces_output_token_limit() -> None:
    execution = ExecutionGuardrails(
        GuardrailPolicy(max_output_tokens=2, max_total_tokens=10)
    ).begin()
    execution.start_iteration(_request())

    with pytest.raises(GuardrailViolationError) as error:
        execution.record_usage(Usage(input_tokens=1, output_tokens=3), None)

    assert error.value.code == "max_output_tokens"


def test_execution_preserves_unknown_usage_and_blocks_further_iterations() -> None:
    execution = ExecutionGuardrails().begin()
    execution.start_iteration(_request())
    execution.record_usage(Usage(), None)

    assert execution.total_tokens is None

    with pytest.raises(GuardrailViolationError) as error:
        execution.start_iteration(_request("A later request"))

    assert error.value.code == "usage_unavailable"


def test_tool_call_arguments_are_validated_against_declared_model() -> None:
    execution = ExecutionGuardrails().begin()
    tools = [ToolDefinition(name="search", arguments_model=SearchArguments)]

    arguments = execution.validate_tool_call(
        ToolCall(name="search", arguments={"query": "reliability"}),
        tools,
    )

    assert isinstance(arguments, SearchArguments)
    assert arguments.query == "reliability"


def test_execution_rejects_repeated_tool_calls() -> None:
    execution = ExecutionGuardrails().begin()
    call = ToolCall(name="search", arguments={"query": "reliability"})
    tools = [ToolDefinition(name="search", arguments_model=SearchArguments)]
    execution.validate_tool_call(call, tools)

    with pytest.raises(ToolCallValidationError) as error:
        execution.validate_tool_call(
            ToolCall(name="search", arguments={"query": "reliability"}),
            tools,
        )

    assert error.value.code == "repeated_tool_call"


@pytest.mark.parametrize(
    ("call", "expected_code"),
    [
        (ToolCall(name="missing", arguments={}), "unknown_tool"),
        (ToolCall(name="search", arguments={"query": "x"}), "invalid_tool_arguments"),
    ],
)
def test_tool_call_rejects_unknown_tools_and_invalid_arguments(
    call: ToolCall,
    expected_code: str,
) -> None:
    execution = ExecutionGuardrails().begin()
    tools = [ToolDefinition(name="search", arguments_model=SearchArguments)]

    with pytest.raises(ToolCallValidationError) as error:
        execution.validate_tool_call(call, tools)

    assert error.value.code == expected_code


def test_interrupted_execution_rejects_further_work() -> None:
    execution = ExecutionGuardrails().begin()
    execution.interrupt("cancelled by caller")

    with pytest.raises(ExecutionInterruptedError):
        execution.start_iteration(_request())
