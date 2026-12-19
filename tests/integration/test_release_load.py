import pytest
from scripts.release_load import exercise, overhead, percentile


def test_tail_uses_nearest_rank():
    assert percentile(list(range(100)), 95) == 94
    with pytest.raises(ValueError):
        percentile([], 99)


async def test_bounded_load():
    row = await exercise(6, 3, 2, 8, 0.005)
    assert row["ok"] == 18 and row["rejected"] == 0
    assert row["peak"] == 2 and row["active_after"] == 0
    assert row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]


async def test_overload_is_accounted_for():
    row = await exercise(10, 1, 2, 1, 0.03)
    assert row["ok"] == 3 and row["rejected"] == 7
    assert row["peak"] == 2 and row["active_after"] == 0 and row["recovered"]


async def test_overhead():
    row = await overhead(500, 4)
    assert row["units"] == 500 and row["samples"] == 4


async def test_long_lived_application():
    from scripts.release_load import memory_probe

    result = await memory_probe(2, 1)
    assert len(result["retained_python_bytes"]) == 2
    assert result["requests"] == 50
    assert result["peak_python_bytes"] >= max(result["retained_python_bytes"])
