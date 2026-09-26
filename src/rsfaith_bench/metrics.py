from __future__ import annotations


def compute_metrics(
    *,
    answer_correct: bool,
    num_supported: int = 0,
    num_contradicted: int = 0,
    num_uncertain: int = 0,
    num_unmapped: int = 0,
    contract_filled: bool = False,
) -> dict[str, float | bool | int | None]:
    """Compute item outcomes and claim counts."""
    correct = bool(answer_correct)
    faithful = correct and contract_filled and num_contradicted == 0
    contradiction_bearing = correct and num_contradicted > 0
    missing_support = correct and not faithful and not contradiction_bearing
    decided = num_supported + num_contradicted
    return {
        "aa": correct,
        "fa": faithful,
        "C-CUR": contradiction_bearing,
        "M-CUR": missing_support,
        "contract_filled": bool(contract_filled),
        "num_supported": num_supported,
        "num_contradicted": num_contradicted,
        "num_uncertain": num_uncertain,
        "num_unmapped": num_unmapped,
        "num_claims": num_supported + num_contradicted + num_uncertain,
        "num_candidate_claims": num_supported + num_contradicted + num_uncertain + num_unmapped,
        "cp": float(num_supported) / float(decided) if decided else None,
    }
