import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_ci_and_container_use_pinned_inputs() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    image = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM python:3\.13-slim@sha256:[0-9a-f]{64}$", image, re.M)
    actions = re.findall(r"uses: (\S+)", workflow)
    assert actions and all(re.search(r"@[a-f0-9]{40}$", action) for action in actions)
    for content in (workflow, image):
        assert "PIP_CONSTRAINT" in content and "constraints.txt" in content
    pins = (ROOT / "constraints.txt").read_text().splitlines()
    assert pins and all("==" in line for line in pins if line and not line.startswith("#"))
    assert any(line.startswith("hatchling==") for line in pins)
    config = (ROOT / ".github/dependabot.yml").read_text()
    assert all(ecosystem in config for ecosystem in ("github-actions", "docker", "pip"))
