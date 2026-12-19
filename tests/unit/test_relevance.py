import pytest

from lre.retrieval.relevance import rank


def test_rarity_accents_chronology():
    rows = ["A autorizacao da doca e AZUL", "A doca foi alterada", "Docas fechadas", "Outra coisa"]
    assert rank(rows, "Qual a autorização da doca?")[0] == 0
    assert list(rank(["status azul", "status verde"], "status")) == [1, 0]
    assert not rank(rows, "apólice de seguro?")


def test_rank_custom_and_invalid_scores():
    assert list(
        rank(["red", "blue"], "azul", scorer=lambda query, text: float(text == "blue"))
    ) == [1]
    with pytest.raises(ValueError):
        rank(["x"], "z", scorer=lambda q, s: float("nan"))
