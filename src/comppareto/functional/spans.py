"""Separate common teacher-forced prefixes from variable noun phrases."""
from __future__ import annotations


def split(prefix: list[int], tokens: list[int]) -> list[int]:
    assert 0 < len(prefix) < len(tokens) and tokens[:len(prefix)] == prefix
    return tokens[len(prefix):]


def verify_spans(layout: dict) -> None:
    c, q = layout["C"], layout["Q"]
    assert len(c["prefix"]) < len(q["prefix"])
    for k in range(32):
        assert split(c["prefix"], c["tokens"][k]) == split(q["prefix"], q["tokens"][k])
    for k in range(0,32,2):
        assert c["tokens"][k] != c["tokens"][k+1]


def compare_shared(cells: list[list[float]], start: int) -> float:
    """Cell order is target-major. Corresponding conditioning images match."""
    assert len(cells) == 4 and 0 < start < min(map(len,cells))
    return max(abs(cells[j][k]-cells[j+2][k]) for j in range(2) for k in range(start))
