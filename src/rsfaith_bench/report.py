from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from .utils import load_jsonl


GROUP_FIELDS_BY_NAME = {
    "overall": ("model_name",),
    "level": ("model_name", "level"),
    "subcategory": ("model_name", "level", "subcategory"),
}
SUMMARY_FIELDS = (
    "n",
    "AA",
    "FA",
    "C-CUR",
    "M-CUR",
    "CP",
    "gap",
    "faithful_share",
    "CTR",
    "coverage",
    "avg_claims",
    "supported_pct",
    "contradicted_pct",
    "uncertain_pct",
    "unmapped_pct",
    "missing_predictions",
)


def summarize_records(records: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[tuple(str(row.get(field) or "") for field in group_fields)].append(row)
    return [
        {**dict(zip(group_fields, key)), **_summarize(rows)}
        for key, rows in sorted(groups.items())
    ]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    metrics = [row.get("metrics", {}) for row in rows]

    def share(name: str) -> float:
        return 100.0 * sum(bool(m.get(name)) for m in metrics) / n if n else 0.0

    def total(name: str) -> int:
        return sum(int(m.get(name) or 0) for m in metrics)

    aa, fa, cc, mc = share("aa"), share("fa"), share("C-CUR"), share("M-CUR")
    supported, contradicted, uncertain, unmapped = (
        total("num_supported"),
        total("num_contradicted"),
        total("num_uncertain"),
        total("num_unmapped"),
    )
    labeled = supported + contradicted + uncertain
    candidates = labeled + unmapped
    return {
        "n": n,
        "AA": round(aa, 2),
        "FA": round(fa, 2),
        "C-CUR": round(cc, 2),
        "M-CUR": round(mc, 2),
        "CP": round(100.0 * supported / (supported + contradicted), 2) if supported + contradicted else None,
        "gap": round(aa - fa, 2),
        "faithful_share": round(100.0 * fa / aa, 2) if aa else None,
        "CTR": round(cc / (cc + mc), 3) if cc + mc else None,
        "coverage": round((supported + contradicted) / labeled, 3) if labeled else None,
        "avg_claims": round(labeled / n, 2) if n else None,
        "supported_pct": round(100.0 * supported / labeled, 2) if labeled else None,
        "contradicted_pct": round(100.0 * contradicted / labeled, 2) if labeled else None,
        "uncertain_pct": round(100.0 * uncertain / labeled, 2) if labeled else None,
        "unmapped_pct": round(100.0 * unmapped / candidates, 2) if candidates else None,
        "missing_predictions": sum(bool(row.get("missing_prediction")) for row in rows),
    }


def write_summary_csv(records: list[dict[str, Any]], path: str | Path, group_fields: tuple[str, ...]) -> None:
    rows = summarize_records(records, group_fields)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*group_fields, *SUMMARY_FIELDS])
        writer.writeheader()
        writer.writerows(rows)


def group_fields_for_name(name: str) -> tuple[str, ...]:
    try:
        return GROUP_FIELDS_BY_NAME[name]
    except KeyError as exc:
        choices = ", ".join(sorted(GROUP_FIELDS_BY_NAME))
        raise ValueError(f"unknown summary group {name!r}; choose one of: {choices}") from exc


def summarize_jsonl(eval_jsonl: str | Path, group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    return summarize_records(load_jsonl(eval_jsonl), group_fields)
