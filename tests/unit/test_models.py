import pytest
from pydantic import ValidationError

from lre.core.models import GenerateRequest, Message, MessageRole


def test_generate_request_accepts_valid_messages() -> None:
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Explain reliability")],
    )

    assert request.messages[0].role == MessageRole.USER


def test_generate_request_rejects_empty_messages() -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(messages=[])


def test_generate_request_rejects_empty_content() -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(
            messages=[Message(role=MessageRole.USER, content="")],
        )


def test_generate_request_rejects_invalid_temperature() -> None:
    with pytest.raises(ValidationError):
        GenerateRequest(
            messages=[Message(role=MessageRole.USER, content="Hello")],
            temperature=3.0,
        )
