from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_shell_entrypoint_has_linux_line_endings() -> None:
    script = (ROOT / "docker/entrypoint.sh").read_bytes()
    assert script.startswith(b"#!/bin/sh\n") and b"\r" not in script
    assert "*.sh text eol=lf" in (ROOT / ".gitattributes").read_text()
