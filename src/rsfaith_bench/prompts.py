from __future__ import annotations

import json
from typing import Any


# Model response prompts. "{question}" is the question with its lettered options and
# "[image]" marks where the image (or the bi-temporal pair) is placed.
RESPONSE_PROMPTS: dict[str, str] = {
    # Variant A: evidence-first.
    "A": (
        "Question: {question}\n"
        "Image: [image]\n"
        "\n"
        "Look at the image carefully. First describe the visual evidence you observe in the image that is relevant "
        "to this question. Based on this evidence, then state your answer. Begin with \"Evidence:\" and end with "
        "\"Answer:\"."
    ),
    # Variant B: answer-first.
    "B": (
        "Question: {question}\n"
        "Provide your answer to the question, followed by the visual evidence from the image that supports your "
        "answer. Begin the answer with \"Answer:\" and the evidence with \"Evidence:\"."
    ),
    # Variant C: open-format.
    "C": (
        "Question: {question}\n"
        "Answer the question based on the image and explain your reasoning."
    ),
}
IMAGE_PLACEHOLDER = "[image]"


SPAN_IDENTIFICATION_PROMPT = """You are separating visual perception from analytical reasoning for schema-constrained claim extraction.

Task: Given a model rationale, process one focused sentence at a time. The input contains the previous sentence, the focused sentence, and the next sentence. Segment only the text inside <FOCUS>...</FOCUS> into short meaningful spans and label each span as visual_perception or analytical.

Label definitions:
- visual_perception: a statement about what is directly visible in the image, or directly comparable between earlier and later images. This includes object presence or absence, count, attribute, location, spatial relation, subtype/category classification grounded in visible appearance, and temporal visual change.
- analytical: interpretation, explanation, causal reasoning, answer selection, uncertainty, meta reasoning, or content that is not itself a direct visual statement.

Instructions:
- Only label and extract spans from text inside <FOCUS>...</FOCUS>. Use the surrounding context only to resolve pronouns, ellipsis, and time anchors.
- If a pronoun or phrase such as "it", "they", "one", "the other", or "this area" has a clear referent, rewrite it in resolved_span. Otherwise keep the original text and label it as analytical.
- Split mixed content whenever possible, but keep each span schema-complete. Preserve time anchors, negation, and scope-limiting clauses with the visual fact they modify.
- If visual cues identify an object's visible subtype or category, extract the subtype/category statement as visual_perception even when introduced by words such as "indicates", "suggests", "appears to be", "characteristic of", or "therefore".
- Do not include answer-selection phrases such as "therefore the answer is B" as visual evidence.

Output format: Return JSON only:
[{"span":"...", "resolved_span":"...",
  "label":"visual_perception|analytical"}]

Example 1:
Input:
  Context before: There is a ship next to the harbor.
  <FOCUS> It is located on the left side of the image, so option B is correct. </FOCUS>
  Context after:
Output:
[
  {"span":"It is located on the left side of the image",
   "resolved_span":
     "The ship is located on the left side of the image",
   "label":"visual_perception"},
  {"span":"so option B is correct",
   "resolved_span":"so option B is correct",
   "label":"analytical"}
]

Example 2:
Input:
  Context before: The deck is covered with pipes and manifolds.
  <FOCUS>This deck structure is characteristic of a liquid cargo ship, so the answer is A.</FOCUS>
  Context after:
Output:
[
  {"span":
     "This deck structure is characteristic of a liquid cargo ship",
   "resolved_span":"The ship is a liquid cargo ship",
   "label":"visual_perception"},
  {"span":"so the answer is A",
   "resolved_span":"so the answer is A",
   "label":"analytical"}
]"""


CLAIM_EXTRACTION_PROMPT = """You are extracting atomic visual claims under a strict target schema.

Task: Convert each visual span into normalized atomic visual claims of types: Existence, Counting, Attribute, Relation, Location.

Rules:
- Each claim contains exactly one directly visually verifiable fact; split multiple facts into separate claims.
- Exclude reasoning, interpretation, uncertainty, and subjective language.
- Use only labels from the provided label space; subject and object are singular canonical nouns.
- Use t1 for the single or earlier image and t2 for the later image; decompose paired-image statements into separate time-anchored claims.
- Do not invent entities, times, relations, attributes, or locations; return [] if a statement cannot be normalized.
- Negative Existence applies only to image-global absence; encode regional absence as a negative Location claim.
- Do not convert vague quantities (e.g., "several", "many", "multiple") into exact counts.
- Encode relative spatial phrases (e.g., "to the right of X") as Relation claims, not Location.
- Encode subtype statements as Attribute claims with attribute="subtype".

Schema: Return a JSON array only.
Existence:        {"type":"Existence","time":"t1|t2","subject":"...",
                   "value":true|false}
Counting (exact): {"type":"Counting","time":"t1|t2","subject":"...",
                   "quantity_kind":"exact","quantity":number}
Counting (cmp):   {"type":"Counting","time":"t1|t2","subject":"...",
                   "quantity_kind":"bound",
                   "quantity_operator":"gt|lt","object":"..."}
Attribute:        {"type":"Attribute","time":"t1|t2","subject":"...",
                   "attribute":"...","value":"..."}
Relation:         {"type":"Relation","time":"t1|t2","subject":"...",
                   "relation":"...","object":"...","value":true}
Pair transfer:    {"type":"Relation","time":"pair","subject":"...",
                   "relation":"transferred_to","object":"...",
                   "value":true}
Location:         {"type":"Location","time":"t1|t2","subject":"...",
                   "location":"...","value":true|false}

Example:
Input:  The ship in the center-left is a dry cargo ship.
Output: [
  {"type":"Existence","time":"t1","subject":"ship","value":true},
  {"type":"Location","time":"t1","subject":"ship",
   "location":"center-left","value":true},
  {"type":"Attribute","time":"t1","subject":"ship",
   "attribute":"subtype","value":"dry_cargo_ship"}
]"""


def labeled_choices(item: dict[str, Any]) -> list[tuple[str, str]]:
    choices = item.get("choices") if isinstance(item.get("choices"), list) else []
    return [(chr(ord("A") + index), str(choice)) for index, choice in enumerate(choices)]


def build_question_text(item: dict[str, Any]) -> str:
    """The question followed by its lettered answer options."""
    lines = [str(item["question"]).strip()]
    lines.extend(f"{label}. {choice}" for label, choice in labeled_choices(item))
    return "\n".join(lines)


def build_prompt(item: dict[str, Any], variant: str = "A") -> str:
    """Prompt text with the [image] placeholder of variant A left in place."""
    return RESPONSE_PROMPTS[variant].format(question=build_question_text(item))


def build_message_content(item: dict[str, Any], image_blocks: list[dict[str, Any]], variant: str = "A") -> list[dict[str, Any]]:
    """Insert image blocks at the placeholder, or before text when absent."""
    text = build_prompt(item, variant)
    if IMAGE_PLACEHOLDER not in text:
        return [*image_blocks, {"type": "text", "text": text}]
    before, after = text.split(IMAGE_PLACEHOLDER, 1)
    return [{"type": "text", "text": before}, *image_blocks, {"type": "text", "text": after}]


def build_span_prompt(*, previous_sentence: str, focused_sentence: str, next_sentence: str) -> str:
    return (
        f"{SPAN_IDENTIFICATION_PROMPT}\n\n"
        "Input:\n"
        f"  Context before: {previous_sentence}\n"
        f"  <FOCUS>{focused_sentence}</FOCUS>\n"
        f"  Context after: {next_sentence}\n"
        "Output:"
    )


def build_claim_prompt(visual_span: str, label_space: dict[str, Any]) -> str:
    return (
        f"{CLAIM_EXTRACTION_PROMPT}\n\n"
        "Provided label space:\n"
        f"{json.dumps(label_space, ensure_ascii=False)}\n\n"
        f"Input: {visual_span}\n"
        "Output:"
    )
