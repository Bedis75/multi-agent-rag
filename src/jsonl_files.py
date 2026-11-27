"""Read and write JSON Lines files (one JSON object per line)."""

import json
from pathlib import Path


def write_jsonl(rows: list[dict], file_path: Path) -> None:
    """Write a list of dictionaries to a JSONL file, creating its folder if needed."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(file_path: Path) -> list[dict]:
    """Read a JSONL file and return its rows as dictionaries."""
    rows = []
    with open(file_path, encoding="utf-8") as input_file:
        for line in input_file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(row: dict, file_path: Path) -> None:
    """Add one dictionary as a new line at the end of a JSONL file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(data: dict, file_path: Path) -> None:
    """Write one dictionary to a pretty-printed JSON file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as output_file:
        json.dump(data, output_file, ensure_ascii=False, indent=2)
