from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def create_run_id() -> str:
    """
    Create a unique ID for each search run.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_json(data: dict[str, Any], output_path: str | Path) -> None:
    """
    Save the latest availability result as JSON.

    This overwrites the file and is useful when you only want the latest run.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def append_jsonl(data: dict[str, Any], output_path: str | Path, run_id: str) -> None:
    """
    Append one full availability result to a JSONL history file.

    Each line is one complete run.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    history_record = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **data,
    }

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(history_record, ensure_ascii=False))
        file.write("\n")


def save_summary_csv(summary: list[dict[str, Any]], output_path: str | Path) -> None:
    """
    Save the compact summary as CSV.

    This overwrites the file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = build_summary_rows(summary=summary)
    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(path, index=False, encoding="utf-8")


def append_summary_csv(
    summary: list[dict[str, Any]],
    output_path: str | Path,
    run_id: str,
    request: dict[str, Any],
) -> None:
    """
    Append summary rows to a CSV history file.

    Adds run_id and request metadata so previous searches are preserved.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = build_summary_rows(summary=summary)

    for row in rows:
        row["run_id"] = run_id
        row["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        row["request_bbox"] = json.dumps(request.get("bbox", []))
        row["request_start_date"] = request.get("start_date")
        row["request_end_date"] = request.get("end_date")
        row["request_collections"] = ",".join(request.get("collections", []))
        row["request_requested_assets"] = ",".join(request.get("requested_assets", []))

    dataframe = pd.DataFrame(rows)

    write_header = not path.exists()

    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8",
        mode="a",
        header=write_header,
    )


def build_summary_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Convert summary dictionaries into flat CSV rows.
    """
    rows = []

    for row in summary:
        rows.append(
            {
                "mission": row.get("mission"),
                "product": row.get("product"),
                "date": row.get("date"),
                "item_count": row.get("item_count"),
                "available_assets": ",".join(row.get("available_assets", [])),
                "requested_assets": ",".join(row.get("requested_assets", [])),
                "available_requested_assets": ",".join(
                    row.get("available_requested_assets", [])
                ),
                "unavailable_requested_assets": ",".join(
                    row.get("unavailable_requested_assets", [])
                ),
                "requested_processing_assets": ",".join(
                    row.get("requested_processing_assets", [])
                ),
                "available_processing_assets": ",".join(
                    row.get("available_processing_assets", [])
                ),
                "unavailable_processing_assets": ",".join(
                    row.get("unavailable_processing_assets", [])
                ),
            }
        )

    return rows