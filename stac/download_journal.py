from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any


def _make_run_hash(run_params: dict[str, Any]) -> str:
    payload = json.dumps(run_params, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class DownloadJournal:
    """
    Tracks per-file download completion for a specific parameterised run.

    Journal file: {output_dir}/.stac_journal/{run_hash}.jsonl
    Same (bbox, dates, collections, assets) → same hash → resume.
    Different parameters → different hash → fresh journal.
    """

    def __init__(self, output_dir: str | Path, run_params: dict[str, Any]) -> None:
        journal_dir = Path(output_dir) / ".stac_journal"
        journal_dir.mkdir(parents=True, exist_ok=True)

        run_hash = _make_run_hash(run_params)
        self.path = journal_dir / f"{run_hash}.jsonl"
        self._completed: set[str] = set()
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    if entry.get("status") == "completed":
                        self._completed.add(entry["key"])
                except json.JSONDecodeError:
                    continue

    def is_completed(self, key: str) -> bool:
        return key in self._completed

    def mark_completed(self, key: str, output_path: str) -> None:
        with self._lock:
            self._completed.add(key)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"status": "completed", "key": key, "output_path": output_path})
                    + "\n"
                )

    @property
    def completed_count(self) -> int:
        return len(self._completed)

    @staticmethod
    def cleanup_partial_files(output_dir: str | Path) -> int:
        """Delete *.part files left by interrupted downloads. Returns count deleted."""
        count = 0
        for part_file in Path(output_dir).rglob("*.part"):
            try:
                part_file.unlink()
                count += 1
            except OSError:
                pass
        return count
