from __future__ import annotations

from typing import Any

from .answer import answer_correct, gold_answer, normalize_answer, prediction_text, split_response
from .data import item_id, load_scene_graph
from .metrics import compute_metrics
from .ontology import Ontology, load_ontology
from .verifier import CONTRADICT, SUPPORT, UNCERTAIN, verify_item


def evaluate_item(
    item: dict[str, Any],
    prediction: dict[str, Any],
    *,
    claim_record: dict[str, Any] | None = None,
    ontology: Ontology | None = None,
    variant: str = "A",
    missing_prediction: bool = False,
) -> dict[str, Any]:
    """Parse the answer, verify claims, and compute item metrics."""
    ontology = ontology or load_ontology()
    parsed = split_response(prediction_text(prediction), variant)
    stated = prediction.get("final_answer") or parsed["final_answer"]
    correct = answer_correct(item, stated)
    claims = _claims_from_records(prediction, claim_record)

    results, unmapped, filled, contract = verify_item(item, load_scene_graph(item), claims, ontology)
    metrics = compute_metrics(
        answer_correct=correct,
        num_supported=sum(r.label == SUPPORT for r in results),
        num_contradicted=sum(r.label == CONTRADICT for r in results),
        num_uncertain=sum(r.label == UNCERTAIN for r in results),
        num_unmapped=len(unmapped),
        contract_filled=filled,
    )
    return {
        "question_id": item_id(item),
        "scene_id": item.get("scene_id"),
        "level": item.get("level"),
        "subcategory": item.get("subcategory"),
        "model_name": prediction.get("model_name") or (claim_record or {}).get("model_name") or "",
        "missing_prediction": missing_prediction,
        "question": item.get("question"),
        "gold_answer": gold_answer(item),
        "stated_answer": stated,
        "predicted_answer": normalize_answer(item, stated),
        "answer_correct": correct,
        "metrics": metrics,
        "contract": contract.to_dict(),
        "parsed_response": parsed,
        "claims": claims,
        "verification": [row.to_dict() for row in results],
        "unmapped_claims": [row.to_dict() for row in unmapped],
    }


def _claims_from_records(prediction: dict[str, Any], claim_record: dict[str, Any] | None) -> list[Any]:
    for source in (claim_record or {}, prediction):
        for key in ("claims", "normalized_claims"):
            claims = source.get(key)
            if isinstance(claims, list):
                return list(claims)
    return []
