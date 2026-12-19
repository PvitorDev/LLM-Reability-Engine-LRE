from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass

from lre.core.exceptions import ContextBudgetExceededError
from lre.retrieval.dependencies import Groups


@dataclass(frozen=True)
class Selection:
    indices: tuple[int, ...]
    budget: int
    used: int
    expanded: bool


def choose(
    components: Groups,
    required: Set[int],
    order: Sequence[int],
    count: Callable[[tuple[int, ...]], int],
    *,
    initial: int,
    maximum: int,
    additive: bool = False,
) -> Selection:
    if not 0 < initial <= maximum:
        raise ValueError("Initial budget must fit the hard limit")
    selected: set[int] = set()
    for i in required:
        if i not in selected:
            selected.update(components[i])
    used = count(tuple(sorted(selected)))
    if used > maximum:
        raise ContextBudgetExceededError("Required context and dependencies exceed the hard limit")
    budget = max(initial, used)
    visited: set[int] = set()
    for i in order:
        if i in selected or i in visited:
            continue
        group = components[i]
        visited.update(group)
        tokens = used + count(group) if additive else count(tuple(sorted(selected.union(group))))
        if tokens <= budget:
            selected.update(group)
            used = tokens
    indices = tuple(sorted(selected))
    if additive and count(indices) != used:
        raise ValueError("Declared additive token counter is inconsistent")
    return Selection(indices, budget, used, budget > initial)
