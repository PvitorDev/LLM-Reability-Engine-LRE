from collections.abc import Sequence, Set
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from lre.retrieval.dependencies import Groups


class ContextQuality(BaseModel):
    model_config = ConfigDict(frozen=True)
    relevance_coverage: float | None
    missing_required: int
    partial_groups: int

    @property
    def valid(self) -> bool:
        return not self.missing_required and not self.partial_groups


def evaluate(
    selected: Set[int], required: Set[int], relevant: Sequence[int], components: Groups
) -> ContextQuality:
    seen = set()
    partial = 0
    for group in components:
        if group[0] in seen:
            continue
        seen.add(group[0])
        if 0 < sum(i in selected for i in group) < len(group):
            partial += 1
    return ContextQuality(
        relevance_coverage=sum(i in selected for i in relevant) / len(relevant)
        if relevant
        else None,
        missing_required=len(required - selected),
        partial_groups=partial,
    )


@dataclass(frozen=True)
class Fact:
    expected: str
    source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.expected.strip() or not self.source_ids or not all(self.source_ids):
            raise ValueError("Facts require an answer and source IDs")


type Verdict = Literal["correct", "abstained", "missed", "unsupported", "incorrect"]


def grade_answer(
    fact: Fact, selected_ids: Set[str], answer: str, *, abstention: str = "SEM_DADOS"
) -> Verdict:
    available = set(fact.source_ids) <= selected_ids
    actual = answer.strip().casefold()
    if actual == abstention.strip().casefold():
        return "missed" if available else "abstained"
    if not available:
        return "unsupported"
    return "correct" if actual == fact.expected.strip().casefold() else "incorrect"
