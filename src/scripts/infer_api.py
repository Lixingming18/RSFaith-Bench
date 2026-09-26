#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import requests
from tqdm.auto import tqdm

from rsfaith_bench.data import item_id, item_paths, load_items
from rsfaith_bench.prompts import RESPONSE_PROMPTS, build_message_content
from rsfaith_bench.utils import append_jsonl, load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RSFaith-Bench with an OpenAI-compatible vision API.")
    parser.add_argument("--data", default="RSFaith-Bench_subset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))
    parser.add_argument("--model-name", default=None, help="Name stored with each response (defaults to --model).")
    parser.add_argument("--prompt-variant", choices=sorted(RESPONSE_PROMPTS), default="A",
                        help="A: evidence-first; B: answer-first; C: open-format.")
    parser.add_argument("--no-image", action="store_true", help="Visual-dependence control: same prompt, no image.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--extra-body", default=None, help="JSON object merged into the request body.")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Skip questions already present in --output.")
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("missing --api-key or OPENAI_API_KEY")
    if not args.model:
        raise SystemExit("missing --model or OPENAI_MODEL")
    extra_body = json.loads(args.extra_body) if args.extra_body else {}

    output = Path(args.output)
    done: set[str] = set()
    if output.exists():
        if not args.resume:
            raise SystemExit(f"{output} exists; pass --resume to continue it or choose another path")
        done = {str(row.get("question_id")) for row in load_jsonl(output)}

    items = load_items(args.data)
    if args.limit:
        items = items[: args.limit]
    failures: list[str] = []
    for item in tqdm(items, desc="infer"):
        qid = item_id(item)
        if qid in done:
            continue
        try:
            response = call_api(item, args, extra_body)
        except RuntimeError as exc:
            failures.append(f"{qid}: {exc}")
            continue
        append_jsonl(
            {
                "question_id": qid,
                "model_name": args.model_name or args.model,
                "prompt_variant": args.prompt_variant,
                "with_image": not args.no_image,
                "response": response,
            },
            output,
        )
    print(f"wrote responses to {output}")
    if failures:
        print(f"{len(failures)} requests failed; rerun with --resume to retry them:")
        for line in failures[:20]:
            print(f"- {line}")
        raise SystemExit(1)


def call_api(item: dict[str, Any], args: argparse.Namespace, extra_body: dict[str, Any]) -> str:
    images: list[dict[str, Any]] = []
    if not args.no_image:
        paths = item_paths(item)
        images.append(image_block(paths.image_t1))
        if paths.image_t2 is not None:
            images.append(image_block(paths.image_t2))
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": build_message_content(item, images, args.prompt_variant)}],
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    payload.update(extra_body)
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = requests.post(
                f"{args.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=args.timeout,
            )
            response.raise_for_status()
            return str(response.json()["choices"][0]["message"]["content"] or "")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"API inference failed: {last_error}") from last_error


def image_block(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


if __name__ == "__main__":
    main()
