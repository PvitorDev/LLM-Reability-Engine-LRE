import httpx
import pytest
from scripts.benchmark import recovery, session_check
from scripts.validation import configure

from lre.config.settings import LRESettings


async def test_local_behaviour(pytestconfig):
    if not pytestconfig.getoption("--live") or pytestconfig.getoption("--provider") not in (
        None,
        "ollama",
    ):
        pytest.skip("requires local validation")
    target = configure("ollama", LRESettings(), live=True, external=False)
    if target.skip:
        pytest.skip(target.skip)
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        assert await recovery(target, client) == (1, 2)
        assert await session_check(target, client)
