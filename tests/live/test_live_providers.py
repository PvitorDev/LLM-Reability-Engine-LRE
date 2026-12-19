import httpx
import pytest
from scripts.validation import NAMES, configure, validate

from lre.config.settings import LRESettings


@pytest.mark.parametrize("name", NAMES)
async def test_provider(name, pytestconfig):
    selected = pytestconfig.getoption("--provider")
    if selected and name != selected:
        pytest.skip("not selected")
    if not pytestconfig.getoption("--live"):
        pytest.skip("requires --live")
    target = configure(
        name, LRESettings(), live=True, external=pytestconfig.getoption("--external")
    )
    if target.skip:
        pytest.skip(target.skip)
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        result = await validate(target, client)
    assert result.status == "PASSED", result
