import pytest

from lre.retrieval.quality import Fact, evaluate, grade_answer


def test_coverage_distinguishes_partial_chain():
    report = evaluate({1, 2}, {2}, (0, 1), ((0, 1), (0, 1), (2,)))
    assert report.relevance_coverage == 0.5
    assert report.missing_required == 0 and report.partial_groups == 1
    assert not report.valid
    assert evaluate({0, 1, 2}, {2}, (0, 1), ((0, 1), (0, 1), (2,))).valid


@pytest.mark.parametrize(
    ("answer", "ids", "status"),
    [
        ("Londrina", {"route", "map"}, "correct"),
        ("Curitiba", {"map"}, "unsupported"),
        ("Londrina", {"map"}, "unsupported"),
        ("SEM_DADOS", {"map"}, "abstained"),
        ("SEM_DADOS", {"route", "map"}, "missed"),
        ("Curitiba", {"route", "map"}, "incorrect"),
    ],
)
def test_fact_grading(answer, ids, status):
    assert grade_answer(Fact("LONDRINA", ("route", "map")), ids, answer) == status
