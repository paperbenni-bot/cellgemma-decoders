from __future__ import annotations

import json
from pathlib import Path

import pytest

from cellgemma_stack.cache import ResumableJSONLCache, atomic_write_json


def _rec(cid: str, draw: int, text: str = "x") -> dict[str, object]:
    return {"condition_id": cid, "draw_index": draw, "text": text}


def test_append_resume_and_fsync(tmp_path: Path) -> None:
    p = tmp_path / "gen.jsonl"
    with ResumableJSONLCache(p) as cache:
        assert len(cache) == 0
        assert cache.append(_rec("c1", 0, "a")) is True
        assert cache.append(_rec("c1", 1, "b")) is True
        assert cache.append(_rec("c1", 0, "a")) is False
        assert len(cache) == 2
    assert p.read_text().count("\n") == 2
    with ResumableJSONLCache(p) as cache2:
        assert len(cache2) == 2
        assert cache2.get(("c1", 1)) == _rec("c1", 1, "b")
        assert cache2.append(_rec("c2", 0, "c")) is True
        assert len(cache2) == 3


def test_conflicting_duplicate_raises(tmp_path: Path) -> None:
    p = tmp_path / "gen.jsonl"
    with ResumableJSONLCache(p) as cache:
        cache.append(_rec("c1", 0, "a"))
        with pytest.raises(ValueError):
            cache.append(_rec("c1", 0, "different"))


def test_partial_trailing_line_is_repaired(tmp_path: Path) -> None:
    p = tmp_path / "gen.jsonl"
    with ResumableJSONLCache(p) as cache:
        cache.append(_rec("c1", 0))
        cache.append(_rec("c1", 1))
    with p.open("ab") as f:
        f.write(b'{"condition_id": "c1", "draw_index": 2, "te')
    with ResumableJSONLCache(p) as repaired:
        assert len(repaired) == 2
        assert repaired.append(_rec("c1", 2)) is True
        assert len(repaired) == 3
    lines = p.read_text().splitlines()
    assert len(lines) == 3
    assert all(json.loads(line)["condition_id"] == "c1" for line in lines)


def test_valid_trailing_line_without_newline_is_repaired(tmp_path: Path) -> None:
    p = tmp_path / "gen.jsonl"
    p.write_text(json.dumps(_rec("c1", 0)))
    with ResumableJSONLCache(p) as cache:
        assert len(cache) == 1
        assert p.read_bytes().endswith(b"\n")
        cache.append(_rec("c1", 1))
    assert len(p.read_text().splitlines()) == 2


def test_corrupt_middle_line_raises(tmp_path: Path) -> None:
    p = tmp_path / "gen.jsonl"
    p.write_text(
        json.dumps(_rec("c1", 0)) + "\nnot-json\n" + json.dumps(_rec("c1", 2)) + "\n"
    )
    with pytest.raises(ValueError):
        ResumableJSONLCache(p)


def test_lock_prevents_second_writer(tmp_path: Path) -> None:
    p = tmp_path / "gen.jsonl"
    with ResumableJSONLCache(p), pytest.raises(RuntimeError):
        ResumableJSONLCache(p)


def test_atomic_write_json(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "status.json"
    atomic_write_json(p, {"a": 1, "b": [2, 3]})
    assert json.loads(p.read_text()) == {"a": 1, "b": [2, 3]}
    atomic_write_json(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2}
