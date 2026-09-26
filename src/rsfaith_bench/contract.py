from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .ontology import Ontology
from .utils import normalize_label


@dataclass(frozen=True)
class Contract:
    program: dict[str, Any]
    required: tuple[dict[str, Any], ...]
    given: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (slot_id, reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "required_slot_ids": [str(slot.get("slot_id") or "") for slot in self.required],
            "given_slots": [{"slot_id": slot_id, "reason": reason} for slot_id, reason in self.given],
        }


def slot_outputs(slot: dict[str, Any]) -> dict[str, Any]:
    outputs = slot.get("outputs")
    return outputs if isinstance(outputs, dict) else {}


def slot_constraints(slot: dict[str, Any]) -> dict[str, Any]:
    constraints = slot.get("constraints")
    return constraints if isinstance(constraints, dict) else {}


def slot_time(slot: dict[str, Any]) -> str:
    scope = slot.get("scope") if isinstance(slot.get("scope"), dict) else {}
    return str(scope.get("time") or "t1")


def slot_required(slot: dict[str, Any]) -> bool:
    return bool(slot.get("sr_required", True))


def build_contract(item: dict[str, Any], ontology: Ontology) -> Contract:
    program = item.get("program") if isinstance(item.get("program"), dict) else {}
    slots = [slot for slot in program.get("slots", []) if isinstance(slot, dict) and slot_required(slot)]
    given: dict[int, str] = {}

    counted = _counted_scopes(program, slots)
    for index, slot in enumerate(slots):
        if _subsumed_by_count(slot, counted):
            given[index] = "subsumed_by_count"
        elif _fixed_by_question(slot, str(item.get("question") or ""), ontology):
            given[index] = "fixed_by_question"

    return Contract(
        program=program,
        required=tuple(slot for index, slot in enumerate(slots) if index not in given),
        given=tuple((str(slots[index].get("slot_id") or ""), reason) for index, reason in sorted(given.items())),
    )


def _counted_scopes(program: dict[str, Any], slots: list[dict[str, Any]]) -> set[tuple[str, str]]:
    answer_fn = program.get("answer_fn") if isinstance(program.get("answer_fn"), dict) else {}
    if answer_fn.get("claim_type") != "Counting" or answer_fn.get("op") not in {"slot_value", "slot_value_text"}:
        return set()
    scopes = set()
    for slot in slots:
        if slot.get("claim_type") == "Counting" and "quantity" in slot_outputs(slot).values():
            subject = str(slot_constraints(slot).get("subject") or "")
            if "::" not in subject:
                scopes.add((normalize_label(subject), slot_time(slot)))
    return scopes


def _subsumed_by_count(slot: dict[str, Any], counted: set[tuple[str, str]]) -> bool:
    if slot.get("claim_type") != "Existence" or slot_outputs(slot):
        return False
    constraints = slot_constraints(slot)
    if constraints.get("value", True) is not True:
        return False
    return (normalize_label(constraints.get("subject")), slot_time(slot)) in counted


def _fixed_by_question(slot: dict[str, Any], question: str, ontology: Ontology) -> bool:
    if slot.get("claim_type") != "Location" or slot_outputs(slot):
        return False
    constraints = slot_constraints(slot)
    if constraints.get("polarity", True) is False or "value" not in constraints:
        return False
    text = f" {normalize_label(question)} "
    region = ontology.canonical_location(constraints["value"])
    subject = ontology.canonical_object(constraints.get("subject"))
    if region is None or subject is None:
        return False
    region_forms = _surface_forms(region, ontology.location_lookup)
    subject_forms = _surface_forms(subject, ontology.object_lookup) | _surface_forms(
        str(constraints.get("subject")), ontology.object_lookup
    )
    return any(f" {form} " in text for form in region_forms) and any(f" {form} " in text for form in subject_forms)


def _surface_forms(canonical: str, lookup: dict[str, str]) -> set[str]:
    forms = {normalize_label(canonical)}
    forms.update(key for key, value in lookup.items() if value == canonical)
    return {form for form in forms if form}
