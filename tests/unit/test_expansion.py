import pytest

from lre.core.exceptions import ContextBudgetExceededError
from lre.retrieval.expansion import choose


def test_expands_to_fit_chain_without_partial_records():
    components = ((0, 1), (0, 1), (2,), (3,))
    result = choose(components, {0, 3}, (0, 1, 2), len, initial=2, maximum=4)
    assert result.indices == (0, 1, 3)
    assert result.expanded and result.budget == 3
    with pytest.raises(ContextBudgetExceededError):
        choose(components, {0, 3}, (0, 1, 2), len, initial=2, maximum=2)
    result = choose(components, {3}, (0, 1, 2), len, initial=2, maximum=4)
    assert result.indices == (2, 3)


def test_counts_whole_window_before_accepting():
    result = choose(((0,), (1,), (2,)), {2}, (1, 0), lambda x: len(x) ** 2, initial=5, maximum=7)
    assert result.indices == (1, 2)
    assert result.used == 4 and not result.expanded
