#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tqdm.auto import tqdm

from rsfaith_bench.answer import prediction_text
from rsfaith_bench.claims import ExtractionConfig, extract_claims_for_response
from rsfaith_bench.ontology import load_ontology
from rsfaith_bench.prompts import RESPONSE_PROMPTS
from rsfaith_bench.utils import append_jsonl, load_jsonl, read_records


def env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    return default


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract visual spans and schema claims from model responses.")
    parser.add_argument("--responses", required=True, help="Model responses (JSON/JSONL, one model per file).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", default=env("EXTRACTOR_BASE_URL", "OPENAI_BASE_URL", default="http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=env("EXTRACTOR_API_KEY", "OPENAI_API_KEY", default="EMPTY"))
    parser.add_argument("--model", default=env("EXTRACTOR_MODEL", default="Qwen/Qwen3-32B"))
    parser.add_argument("--ontology", default=None, help="Benchmark ontology (default: src/rsfaith_bench/ontology.yaml).")
    parser.add_argument("--prompt-variant", choices=sorted(RESPONSE_PROMPTS), default="A",
                        help="Prompt variant the responses were generated with (decides where the evidence is).")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--extra-body", default=None,
                        help='JSON merged into each request, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'.')
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Skip responses already present in --output.")
    args = parser.parse_args()

    output = Path(args.output)
    done: set[str] = set()
    if output.exists():
        if not args.resume:
            raise SystemExit(f"{output} exists; pass --resume to continue it or choose another path")
        done = {str(row.get("question_id")) for row in load_jsonl(output)}

    label_space = load_ontology(args.ontology).label_space()
    config = ExtractionConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        extra_body=json.loads(args.extra_body) if args.extra_body else {},
    )
    responses = read_records(args.responses)
    if args.limit:
        responses = responses[: args.limit]
    failures: list[str] = []
    for response in tqdm(responses, desc="extract"):
        qid = str(response.get("question_id") or "")
        if not qid or qid in done:
            continue
        try:
            record = extract_claims_for_response(response, prediction_text(response), config, label_space, args.prompt_variant)
        except RuntimeError as exc:
            failures.append(f"{qid}: {exc}")
            continue
        append_jsonl(record, output)
    print(f"wrote claims to {output}")
    if failures:
        print(f"{len(failures)} extractions failed; rerun with --resume to retry them:")
        for line in failures[:20]:
            print(f"- {line}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
