import pytest

from lre.core.exceptions import ContextError
from lre.retrieval.dependencies import groups


def test_south_route_transitive():
    result = groups(
        ["A rota Sul usa D17", "D17 fica em Londrina e D21 em Curitiba", "d21 fechado", "Outro"],
        ["a", "b", "c", "d"],
    )
    assert result[0] == result[1] == result[2] == (0, 1, 2)
    assert result[3] == (3,)


def test_manual_links_and_cycles():
    result = groups(
        ["D17", "D17", "Z"], ["a", "b", "c"], links=(("a", "c"), ("c", "a")), infer=False
    )
    assert result == ((0, 2), (1,), (0, 2))
    with pytest.raises(ContextError):
        groups(["ok"], ["a"], links=(("a", "expired"),))
