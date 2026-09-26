from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .answer import split_response
from .prompts import build_claim_prompt, build_span_prompt


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


@dataclass(frozen=True)
class ExtractionConfig:
    base_url: str
    model: str
    api_key: str
    timeout: int = 120
    max_tokens: int | None = None
    temperature: float | None = 0.0
    max_retries: int = 3
    extra_body: dict[str, Any] = field(default_factory=dict)


def extract_claims(evidence_text: str, config: ExtractionConfig, label_space: dict[str, Any]) -> dict[str, Any]:
    """Extract atomic visual claims from an evidence text."""
    sentences = split_sentences(evidence_text)
    visual_spans: list[dict[str, Any]] = []
    span_outputs: list[dict[str, Any]] = []
    for index, focus in enumerate(sentences):
        prompt = build_span_prompt(
            previous_sentence=sentences[index - 1] if index > 0 else "",
            focused_sentence=focus,
            next_sentence=sentences[index + 1] if index + 1 < len(sentences) else "",
        )
        raw = chat_completion(config, prompt)
        spans = parse_spans(raw)
        span_outputs.append({"sentence_index": index, "focus": focus, "raw": raw, "spans": spans})
        for span in spans:
            if span["label"] == "visual_perception" and span["resolved_span"]:
                visual_spans.append({"sentence_index": index, **span})

    claims: list[dict[str, Any]] = []
    claim_outputs: list[dict[str, Any]] = []
    for span in visual_spans:
        raw = chat_completion(config, build_claim_prompt(span["resolved_span"], label_space))
        span_claims = parse_claims(raw)
        claim_outputs.append({"span": span["resolved_span"], "raw": raw, "claims": span_claims})
        claims.extend(span_claims)
    return {
        "visual_spans": visual_spans,
        "raw_span_outputs": span_outputs,
        "raw_claim_outputs": claim_outputs,
        "claims": claims,
    }


def extract_claims_for_response(
    response: dict[str, Any],
    response_text: str,
    config: ExtractionConfig,
    label_space: dict[str, Any],
    variant: str = "A",
) -> dict[str, Any]:
    parsed = split_response(response_text, variant)
    record = extract_claims(parsed["evidence_text"], config, label_space)
    return {
        "question_id": str(response.get("question_id") or ""),
        "model_name": str(response.get("model_name") or ""),
        "extractor_model": config.model,
        "evidence_text": parsed["evidence_text"],
        **record,
    }


def split_sentences(text: str) -> list[str]:
    value = re.sub(r"\s+", " ", str(text or "").strip())
    if not value:
        return []
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(value) if part.strip()]


def chat_completion(config: ExtractionConfig, prompt: str) -> str:
    payload: dict[str, Any] = {"model": config.model, "messages": [{"role": "user", "content": prompt}]}
    if config.temperature is not None:
        payload["temperature"] = config.temperature
    if config.max_tokens is not None:
        payload["max_tokens"] = config.max_tokens
    payload.update(config.extra_body)
    last_error: Exception | None = None
    for attempt in range(1, config.max_retries + 1):
        try:
            response = requests.post(
                f"{config.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=config.timeout,
            )
            response.raise_for_status()
            return str(response.json()["choices"][0]["message"]["content"] or "")
        except Exception as exc:  # noqa: BLE001 - retried, then surfaced to the caller
            last_error = exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"claim extraction failed: {last_error}") from last_error


def parse_json_payload(text: str) -> Any:
    cleaned = THINK_RE.sub("", str(text or "")).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for pattern in (r"\[.*\]", r"\{.*\}"):
        match = re.search(pattern, cleaned, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
    return []


def parse_spans(text: str) -> list[dict[str, str]]:
    payload = parse_json_payload(text)
    spans = payload.get("spans", []) if isinstance(payload, dict) else payload
    if not isinstance(spans, list):
        return []
    rows = []
    for span in spans:
        if not isinstance(span, dict):
            continue
        raw_span = str(span.get("span") or "").strip()
        label = str(span.get("label") or "").strip().lower().replace("-", "_").replace(" ", "_")
        rows.append({
            "span": raw_span,
            "resolved_span": str(span.get("resolved_span") or raw_span).strip(),
            "label": label if label in {"visual_perception", "analytical"} else "analytical",
        })
    return rows


def parse_claims(text: str) -> list[dict[str, Any]]:
    """Claims as emitted by the extractor; the verifier maps them onto the schema."""
    payload = parse_json_payload(text)
    claims = payload.get("claims", []) if isinstance(payload, dict) else payload
    return [claim for claim in claims if isinstance(claim, dict)] if isinstance(claims, list) else []
