#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter

from tqdm.auto import tqdm

from rsfaith_bench.data import index_by_id, item_id, load_items
from rsfaith_bench.evaluate import evaluate_item
from rsfaith_bench.ontology import load_ontology
from rsfaith_bench.prompts import RESPONSE_PROMPTS
from rsfaith_bench.utils import dump_jsonl, read_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RSFaith-Bench predictions.")
    parser.add_argument("--data", default="RSFaith-Bench_subset", help="Dataset root.")
    parser.add_argument("--pred", required=True, help="Predictions of one model (JSON/JSONL).")
    parser.add_argument("--claims", default=None, help="Extracted claims (JSON/JSONL); optional if predictions carry claims.")
    parser.add_argument("--output", required=True, help="Item-level evaluation JSONL.")
    parser.add_argument("--ontology", default=None, help="Benchmark ontology (default: src/rsfaith_bench/ontology.yaml).")
    parser.add_argument("--prompt-variant", choices=sorted(RESPONSE_PROMPTS), default="A")
    parser.add_argument("--model-name", default=None, help="Name for questions without a prediction.")
    args = parser.parse_args()

    ontology = load_ontology(args.ontology)
    items = load_items(args.data)
    prediction_rows = read_records(args.pred)
    predictions = index_by_id(prediction_rows)
    claims = index_by_id(read_records(args.claims)) if args.claims else {}
    names = Counter(str(row.get("model_name") or "") for row in prediction_rows)
    if len([name for name in names if name]) > 1:
        raise SystemExit(f"--pred mixes models {sorted(names)}; evaluate one model per file")
    model_name = args.model_name or next((name for name in names if name), "")

    if not items:
        raise SystemExit("no questions found in --data")
    ids = [item_id(row) for row in prediction_rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate question IDs in --pred")
    missing_claims = [key for key, row in predictions.items()
                      if key in {item_id(it) for it in items}
                      and not any(isinstance(source.get("claims"), list) or
                                  isinstance(source.get("normalized_claims"), list)
                                  for source in (row, claims.get(key, {})))]
    if missing_claims:
        raise SystemExit(f"{len(missing_claims)} predictions lack extracted claims; retry extraction first")

    rows = []
    missing = 0
    for item in tqdm(items, desc="evaluate"):
        key = item_id(item)
        prediction = predictions.get(key)
        if prediction is None:
            missing += 1
            prediction = {"question_id": key, "model_name": model_name, "response": ""}
        rows.append(
            evaluate_item(
                item,
                prediction,
                claim_record=claims.get(key),
                ontology=ontology,
                variant=args.prompt_variant,
                missing_prediction=key not in predictions,
            )
        )
    unknown = set(predictions) - {item_id(item) for item in items}
    if missing:
        print(f"warning: {missing} questions have no prediction and are scored as unanswered")
    if unknown:
        print(f"warning: {len(unknown)} predictions do not match any question in --data")
    dump_jsonl(rows, args.output)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
