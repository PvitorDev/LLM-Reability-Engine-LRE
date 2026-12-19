from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_shell_entrypoint_has_linux_line_endings() -> None:
    script = (ROOT / "docker/entrypoint.sh").read_bytes()
    assert script.startswith(b"#!/bin/sh\n") and b"\r" not in script
    assert "*.sh text eol=lf" in (ROOT / ".gitattributes").read_text()


def test_compose_passes_provider_and_admission_settings() -> None:
    compose = (ROOT / "docker-compose.yml").read_text()
    for key in (
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "PROVIDER_TIMEOUT_SECONDS",
        "PROVIDER_MAX_RESPONSE_BYTES",
        "MAX_REQUEST_BYTES",
        "MAX_CONCURRENT_REQUESTS",
        "QUEUE_TIMEOUT_SECONDS",
        "MAX_QUEUED_REQUESTS",
        "REQUEST_TIMEOUT_SECONDS",
        "CORS_ALLOWED_ORIGINS",
        "CIRCUIT_BREAKER",
        "OTEL_ENABLED",
    ):
        assert f"LRE_{key}: " in compose and "${LRE_" + key + ":-" in compose


def test_image_packages_license_before_installation() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "LICENSE" in dockerfile.split("RUN python -m pip install")[0]
    assert "metadata.distribution" in dockerfile and "licenses/LICENSE" in dockerfile
