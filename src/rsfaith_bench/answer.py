from __future__ import annotations

import re
from typing import Any

from .prompts import labeled_choices
from .utils import normalize_text_key


MARKER_RE = re.compile(r"(?i)(?<![a-z])(?P<label>final\s+answer|answer|evidence)\s*[*_`]*\s*[:：]")
STATED_ANSWER_RE = re.compile(
    r"(?i)\b(?:the\s+)?(?:correct\s+|final\s+|best\s+|right\s+)?(?:answer|option|choice)\s+(?:is|would\s+be|should\s+be)\s*[:：]?\s*(?P<answer>[^\n]+)"
)
LETTER_RE = re.compile(r"^\(?\s*(?:option|choice)?\s*\(?\s*([A-Za-z])\s*\)?\s*(?:[.):：]|$)")
MARKDOWN_RE = re.compile(r"[*_`#>]+")


def split_response(text: str, variant: str = "A") -> dict[str, str]:
    """Return the evidence text, the stated answer, and the raw response."""
    raw = str(text or "").strip()
    markers = list(MARKER_RE.finditer(raw))
    answer_markers = [m for m in markers if "answer" in m.group("label").lower()]
    evidence_markers = [m for m in markers if m.group("label").lower() == "evidence"]

    if answer_markers and variant in {"A", "B"}:
        answer_marker = answer_markers[-1] if variant == "A" else answer_markers[0]
        answer_segment = raw[answer_marker.end():_next_marker_start(markers, answer_marker, len(raw))]
        final_answer = _first_line(answer_segment)
        if evidence_markers:
            evidence_marker = _evidence_marker(evidence_markers, answer_marker, variant)
            end = _next_marker_start(markers, evidence_marker, len(raw))
            evidence = raw[evidence_marker.end():end]
        elif variant == "A":
            evidence = raw[:answer_marker.start()]
        else:
            rest = raw[answer_marker.end():]
            evidence = rest.split("\n", 1)[1] if "\n" in rest else ""
        return {"evidence_text": _clean_block(evidence), "final_answer": final_answer, "raw_response": raw}

    stated = list(STATED_ANSWER_RE.finditer(raw))
    final_answer = _first_line(stated[-1].group("answer")) if stated else ""
    if answer_markers and not final_answer:
        final_answer = _first_line(raw[answer_markers[-1].end():])
    evidence = raw
    if evidence_markers and variant != "C":
        evidence = raw[evidence_markers[0].end():]
    return {"evidence_text": _clean_block(evidence), "final_answer": final_answer, "raw_response": raw}


def _next_marker_start(markers: list[re.Match[str]], marker: re.Match[str], default: int) -> int:
    later = [m.start() for m in markers if m.start() > marker.start()]
    return min(later) if later else default


def _evidence_marker(evidence_markers: list[re.Match[str]], answer_marker: re.Match[str], variant: str) -> re.Match[str]:
    if variant == "A":
        before = [m for m in evidence_markers if m.start() < answer_marker.start()]
        return before[0] if before else evidence_markers[0]
    after = [m for m in evidence_markers if m.start() > answer_marker.start()]
    return after[0] if after else evidence_markers[0]


def _first_line(text: str) -> str:
    for line in str(text or "").splitlines():
        cleaned = _clean_inline(line)
        if cleaned:
            return cleaned
    return ""


def _clean_inline(text: str) -> str:
    return " ".join(MARKDOWN_RE.sub(" ", str(text or "")).strip().strip("\"'").split())


def _clean_block(text: str) -> str:
    return MARKDOWN_RE.sub("", str(text or "")).strip()


def prediction_text(prediction: dict[str, Any]) -> str:
    for key in ("response", "raw_response", "prediction", "output", "text"):
        value = prediction.get(key)
        if value is not None:
            return str(value)
    return ""


def normalize_answer(item: dict[str, Any], answer: Any) -> str:
    """Map a stated answer onto one of the question's options; "" when it cannot be mapped."""
    text = _clean_inline(answer)
    if not text:
        return ""
    choices = labeled_choices(item)
    by_label = {label: choice for label, choice in choices}
    key = normalize_text_key(text)

    for _label, choice in choices:
        if key == normalize_text_key(choice):
            return choice

    letter = LETTER_RE.match(text)
    if letter and letter.group(1).upper() in by_label:
        return by_label[letter.group(1).upper()]

    contained = [
        choice
        for _label, choice in choices
        if normalize_text_key(choice) and re.search(rf"(?<![a-z0-9]){re.escape(normalize_text_key(choice))}(?![a-z0-9])", key)
    ]
    maximal = [c for c in contained if not any(c != o and normalize_text_key(c) in normalize_text_key(o) for o in contained)]
    if len(maximal) == 1:
        return maximal[0]
    if len(maximal) > 1:
        return ""

    for pattern in (r"\b(?:option|choice)\s*\(?([A-Za-z])\)?(?![A-Za-z])", r"\(([A-Z])\)", r"(?<![A-Za-z])([A-Z])(?:[.)]|$)"):
        found = re.findall(pattern, text)
        letters = {value.upper() for value in found if value.upper() in by_label}
        if len(letters) == 1:
            return by_label[letters.pop()]
    return ""


def gold_answer(item: dict[str, Any]) -> str:
    return normalize_answer(item, item.get("answer")) or str(item.get("answer") or "")


def answer_correct(item: dict[str, Any], stated_answer: Any) -> bool:
    mapped = normalize_answer(item, stated_answer)
    return bool(mapped) and normalize_text_key(mapped) == normalize_text_key(gold_answer(item))
