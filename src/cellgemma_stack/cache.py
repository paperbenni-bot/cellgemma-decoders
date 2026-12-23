"""Crash-safe, resumable JSONL cache with per-record fsync and trailing-line repair."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Self


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


class ResumableJSONLCache:
    """Append-only JSONL store keyed by ``key_fields`` with exclusive writer lock.

    Each appended record is serialized to one line and fsync'd immediately. On open,
    a partially written final line (no newline / truncated JSON) is repaired by
    truncating back to the last complete valid line; corruption before the tail raises.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        key_fields: Sequence[str] = ("condition_id", "draw_index"),
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key_fields = tuple(key_fields)
        self.lock_path = Path(str(self.path) + ".lock")
        self._lock_file = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_file.close()
            raise RuntimeError(
                f"Cache is locked by another writer: {self.lock_path}"
            ) from exc
        self._records: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._load_and_repair()

    def _record_key(self, record: dict[str, Any]) -> tuple[Any, ...]:
        try:
            key = tuple(record[k] for k in self.key_fields)
        except KeyError as exc:
            raise ValueError(
                f"Record missing key field {exc} (key_fields={self.key_fields})"
            ) from exc
        if any(v is None for v in key):
            raise ValueError(f"Record has null key field: {key}")
        return key

    def _load_and_repair(self) -> None:
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        if not raw:
            return
        records: dict[tuple[Any, ...], dict[str, Any]] = {}
        good_offset = 0
        needs_newline = False
        lines = raw.split(b"\n")
        for idx, line in enumerate(lines):
            is_tail_without_newline = idx == len(lines) - 1
            if is_tail_without_newline and line == b"":
                break  # normal trailing newline
            line_bytes = line if is_tail_without_newline else line + b"\n"
            if not line.strip():
                good_offset += len(line_bytes)
                continue
            try:
                record = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if not is_tail_without_newline:
                    raise ValueError(
                        f"Corrupt record at line {idx + 1} of {self.path}: {exc}"
                    ) from exc
                # Partial final line without newline: drop it by truncating at good_offset.
                break
            if not isinstance(record, dict):
                raise TypeError(
                    f"Non-object JSON record at line {idx + 1} of {self.path}"
                )
            key = self._record_key(record)
            if key in records:
                raise ValueError(f"Duplicate cache key {key} in {self.path}")
            records[key] = record
            good_offset += len(line_bytes)
            if is_tail_without_newline:
                needs_newline = True
        if good_offset != len(raw) or needs_newline:
            with self.path.open("r+b") as f:
                f.truncate(good_offset)
                if needs_newline:
                    f.seek(good_offset)
                    f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, key: tuple[Any, ...]) -> bool:
        return key in self._records

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        return self._records.get(key)

    def records(self) -> Iterator[dict[str, Any]]:
        yield from self._records.values()

    def keys(self) -> list[tuple[Any, ...]]:
        return list(self._records.keys())

    def append(self, record: dict[str, Any]) -> bool:
        """Durably append ``record``. Returns False if an identical key already exists."""
        key = self._record_key(record)
        if key in self._records:
            existing = self._records[key]
            if existing == record:
                return False
            # Idempotent resume can hit benign differences? Require exact equality for safety.
            raise ValueError(f"Conflicting record for key {key} in {self.path}")
        payload = (
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        existed_before = self.path.exists() and self.path.stat().st_size > 0
        with self.path.open("ab") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if not existed_before:
            _fsync_dir(self.path.parent)
        self._records[key] = record
        return True

    def close(self) -> None:
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
