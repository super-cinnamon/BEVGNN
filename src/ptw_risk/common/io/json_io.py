"""
json_io.py

Read and write JSON and JSON-lines files (optionally gzip-compressed, by `.gz` suffix).

Inputs : paths, Python objects
Outputs: files on disk / parsed objects
Used by: generation/recorder.py, export/, audit/
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def open_text(path: str | Path, mode: str):
    """Open a text file, transparently gunzipping when the name ends in `.gz`."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_json(path: str | Path) -> Any:
    """Parse a JSON file."""
    with open_text(path, "r") as handle:
        return json.load(handle)


def write_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    """Write `obj` as JSON, creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open_text(path, "w") as handle:
        json.dump(obj, handle, indent=indent)


def iter_jsonl(path: str | Path) -> Iterator[Any]:
    """Yield one parsed object per non-empty line."""
    with open_text(path, "r") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[Any]:
    """Read a whole JSON-lines file into a list."""
    return list(iter_jsonl(path))


def write_jsonl(rows: Iterable[Any], path: str | Path) -> None:
    """Write one JSON object per line, creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open_text(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
