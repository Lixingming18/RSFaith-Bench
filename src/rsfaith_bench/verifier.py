from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Iterator

from .answer import gold_answer, normalize_answer
from .contract import Contract, build_contract, slot_constraints, slot_outputs, slot_time
from .ontology import Ontology, parse_point
from .program import GRID_REGIONS, execute_answer_fn
from .utils import normalize_label, normalize_text_key


SUPPORT, CONTRADICT, UNCERTAIN = "support", "contradict", "uncertain"
CLAIM_TYPES = ("Existence", "Counting", "Attribute", "Location", "Relation")
TRANSFER = "transferred_to"
DIRECTIONAL = ("left_of", "right_of", "above", "below")
TOPOLOGICAL = ("inside", "contains", "overlap")
INVERSE = {
    "left_of": "right_of",
    "right_of": "left_of",
    "above": "below",
    "below": "above",
    "inside": "contains",
    "contains": "inside",
}
SYMMETRIC = frozenset({"adjacent_to", "border", "close_to", "cross", "near", "overlap", "parallel_to"})
CELL_KEYS = {normalize_label(cell): cell for cell in GRID_REGIONS}
_MISSING = object()

# Results

@dataclass(frozen=True)
class Claim:
    """A claim mapped onto the benchmark label space."""

    index: int
    claim_type: str
    time: str
    subject: str
    subject_region: str | None = None
    polarity: bool = True
    quantity: int | None = None
    bound: str | None = None
    object: str | None = None
    object_region: str | None = None
    predicate: str | None = None
    attribute: str | None = None
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {"claim_type": self.claim_type, "time": self.time, "subject": self.subject}
        for key in ("subject_region", "quantity", "bound", "object", "object_region", "predicate", "attribute"):
            value = getattr(self, key)
            if value is not None:
                row[key] = value
        if self.claim_type == "Location":
            row["location"] = self.value
        elif self.value is not None:
            row["value"] = self.value
        if self.claim_type in {"Existence", "Location", "Relation"}:
            row["polarity"] = self.polarity
        return row


@dataclass(frozen=True)
class VerificationResult:
    claim: dict[str, Any]
    label: str
    reason: str
    evidence: dict[str, Any]
    normalized: Claim | None = None

    def to_dict(self) -> dict[str, Any]:
        row = {"claim": self.claim, "label": self.label, "reason": self.reason, "evidence": self.evidence}
        if self.normalized is not None:
            row["normalized"] = self.normalized.to_dict()
        return row


@dataclass(frozen=True)
class UnmappedClaim:
    claim: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"claim": self.claim, "reason": self.reason}

# Normalization onto the benchmark label space

def normalize_claim(raw: Any, index: int, ontology: Ontology) -> Claim | str:
    """Map a raw claim onto the schema and label space, or return why it cannot be mapped."""
    if not isinstance(raw, dict):
        return "claim is not a JSON object"
    type_text = str(raw.get("claim_type") or raw.get("type") or "").strip()
    claim_type = {name.lower(): name for name in CLAIM_TYPES}.get(type_text.lower())
    if claim_type is None:
        return f"claim type is outside the schema: {type_text or '<missing>'}"
    time = str(raw.get("time") or "t1").strip().lower()
    if time not in {"t1", "t2", "pair"}:
        return f"unknown time anchor: {time}"

    subject = _scoped_category(raw.get("subject"), ontology, allow_region=claim_type == "Counting")
    if isinstance(subject, str):
        return subject
    base, region = subject
    claim = Claim(index=index, claim_type=claim_type, time=time, subject=base, subject_region=region)

    if claim_type == "Relation":
        predicate = ontology.canonical_relation(raw.get("predicate") or raw.get("relation"))
        if predicate is None:
            return f"unknown relation label: {raw.get('predicate') or raw.get('relation')}"
        obj = _scoped_category(raw.get("object"), ontology, allow_region=False, field_name="object")
        if isinstance(obj, str):
            return obj
        polarity = _as_bool(raw.get("value", True))
        if polarity is None:
            return f"relation value must be true or false: {raw.get('value')!r}"
        if predicate == TRANSFER:
            time = "pair"
        elif time == "pair":
            return "only transferred_to relations use the pair time anchor"
        return replace(claim, time=time, predicate=predicate, object=obj[0], polarity=polarity)

    if time == "pair":
        return "only transferred_to relations use the pair time anchor"

    if claim_type == "Existence":
        polarity = _as_bool(raw.get("value", True))
        if polarity is None:
            return f"existence value must be true or false: {raw.get('value')!r}"
        return replace(claim, polarity=polarity)

    if claim_type == "Counting":
        kind = normalize_label(raw.get("quantity_kind") or "exact")
        if kind == "exact":
            quantity = _as_count(raw.get("quantity", raw.get("value")))
            if quantity is None:
                return f"exact count is not a non-negative integer: {raw.get('quantity', raw.get('value'))!r}"
            return replace(claim, quantity=quantity)
        if kind == "bound":
            operator = normalize_label(raw.get("quantity_operator"))
            if operator not in {"gt", "lt"}:
                return f"unknown count comparison operator: {raw.get('quantity_operator') or '<missing>'}"
            obj = _scoped_category(raw.get("object"), ontology, allow_region=True, field_name="object")
            if isinstance(obj, str):
                return obj
            return replace(claim, bound=operator, object=obj[0], object_region=obj[1])
        return f"counting quantity_kind is outside the schema: {raw.get('quantity_kind')!r}"

    if claim_type == "Attribute":
        name = ontology.canonical_attribute(raw.get("attribute") or raw.get("name"))
        if name is None:
            return f"unknown attribute label: {raw.get('attribute') or raw.get('name')}"
        value = _attribute_value(name, raw.get("value"), ontology)
        if isinstance(value, str) and value.startswith("!"):
            return value[1:]
        return replace(claim, attribute=name, value=value)

    # Location
    location_raw = raw.get("location") if "location" in raw else raw.get("value")
    if isinstance(location_raw, bool) or location_raw is None:
        return "missing location label"
    location = ontology.canonical_location(location_raw)
    if location is None:
        return f"unknown location label: {location_raw}"
    if "polarity" in raw:
        polarity = _as_bool(raw.get("polarity"))
    elif "location" in raw:
        polarity = _as_bool(raw.get("value", True))
    else:
        polarity = True
    if polarity is None:
        return "location value must be true or false"
    return replace(claim, value=location, polarity=polarity)


def _scoped_category(value: Any, ontology: Ontology, *, allow_region: bool, field_name: str = "subject") -> tuple[str, str | None] | str:
    text = str(value or "").strip()
    if not text:
        return f"missing {field_name}"
    base_text, _, region_text = text.partition("::")
    base = ontology.canonical_object(base_text)
    if base is None:
        return f"unknown {field_name} label: {base_text}"
    if not region_text:
        return base, None
    if not allow_region:
        return f"regional scope is defined only for counting claims: {text}"
    region = ontology.canonical_location(region_text)
    if region is None or ontology.location_cells(region) is None:
        return f"unknown location label: {region_text}"
    return base, region


def _attribute_value(name: str, value: Any, ontology: Ontology) -> Any:
    if value is None or isinstance(value, bool):
        return "!missing attribute value"
    if name == "subtype":
        subtype = ontology.canonical_object(value)
        return subtype if subtype is not None else f"!unknown subtype value: {value}"
    if name == "center":
        point = parse_point(value)
        return point if point is not None else f"!center is not a point: {value!r}"
    if name == "aggregate_area":
        number = _as_number(value)
        return number if number is not None else f"!aggregate_area is not a number: {value!r}"
    if name in ontology.value_lookup:
        canonical = ontology.canonical_value(name, value)
        return canonical if canonical is not None else f"!unknown {name} value: {value}"
    text = str(value).strip()
    return text if text else "!missing attribute value"


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes", "1"}:
        return True
    if text in {"false", "no", "0"}:
        return False
    return None


def _as_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    number = _as_number(value)
    if number is None or number < 0 or number != int(number):
        return None
    return int(number)


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(str(value).replace(",", "").strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None

# Closed scopes

class SlotScopes:
    def __init__(self, program: dict[str, Any], ontology: Ontology) -> None:
        self.categories: list[tuple[str, str, frozenset[str] | None]] = []
        self.attributes: set[tuple[str, str, str]] = set()
        self.relations: list[tuple[str | None, str | None, str | None, str]] = []
        for slot in program.get("slots", []) if isinstance(program, dict) else []:
            if not isinstance(slot, dict) or not _complete_scope(slot):
                continue
            constraints = slot_constraints(slot)
            time = slot_time(slot)
            claim_type = str(slot.get("claim_type") or "")
            subject = _scoped_category(constraints.get("subject"), ontology, allow_region=True)
            subject = subject if not isinstance(subject, str) else None
            if claim_type in {"Existence", "Counting", "Location"} and subject is not None:
                cells = ontology.location_cells(subject[1]) if subject[1] else None
                self.categories.append((subject[0], time, cells))
            elif claim_type == "Attribute" and subject is not None:
                name = ontology.canonical_attribute(constraints.get("name") or constraints.get("attribute"))
                if name:
                    self.attributes.add((subject[0], time, name))
            elif claim_type == "Relation":
                predicate = ontology.canonical_relation(constraints.get("predicate")) if constraints.get("predicate") else None
                obj = _scoped_category(constraints.get("object"), ontology, allow_region=False) if constraints.get("object") else None
                self.relations.append((
                    subject[0] if subject else None,
                    predicate,
                    obj[0] if obj and not isinstance(obj, str) else None,
                    time,
                ))

    def closes_category(self, category: str, time: str, cells: frozenset[str] | None = None) -> bool:
        for scope_category, scope_time, scope_cells in self.categories:
            if scope_category != category or scope_time != time:
                continue
            if scope_cells is None or (cells is not None and cells <= scope_cells):
                return True
        return False

    def closes_attribute(self, category: str, time: str, name: str) -> bool:
        return (category, time, name) in self.attributes

    def closes_relation(self, subject: str, predicate: str, obj: str, time: str) -> bool:
        views = [(subject, predicate, obj)]
        if predicate in INVERSE:
            views.append((obj, INVERSE[predicate], subject))
        if predicate in SYMMETRIC:
            views.append((obj, predicate, subject))
        for scope_subject, scope_predicate, scope_object, scope_time in self.relations:
            if scope_time != time:
                continue
            for s, p, o in views:
                if scope_predicate not in (None, p):
                    continue
                if scope_subject not in (None, s) or scope_object not in (None, o):
                    continue
                return True
        return False


def _complete_scope(slot: dict[str, Any]) -> bool:
    value = slot.get("complete_scope", True)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"false", "0", "no"}

# Fact layer

class SceneFacts:
    """Index over one grounded scene graph G and its fact layer F(G)."""

    def __init__(self, scene_graph: dict[str, Any], ontology: Ontology, scopes: SlotScopes) -> None:
        self.ontology = ontology
        self.scopes = scopes
        self.nodes: dict[str, dict[str, Any]] = {}
        self.by_time: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.node_categories: dict[str, frozenset[str]] = {}
        for node in scene_graph.get("nodes", []):
            if not isinstance(node, dict):
                continue
            node_id = str(node.get("node_id"))
            self.nodes[node_id] = node
            self.by_time[str(node.get("time") or "t1")].append(node)
            self.node_categories[node_id] = self._categories_of(node)

        self.edges: dict[str, dict[str, Any]] = {}
        self.edge_index: dict[tuple[str, str, str], str] = {}
        for edge in scene_graph.get("edges", []):
            if not isinstance(edge, dict):
                continue
            relation = ontology.canonical_relation(edge.get("relation_type"))
            edge_id = str(edge.get("edge_id"))
            self.edges[edge_id] = edge
            if relation:
                self.edge_index.setdefault((str(edge.get("source")), str(edge.get("target")), relation), edge_id)

        inventory = scene_graph.get("global_inventory") if isinstance(scene_graph.get("global_inventory"), dict) else {}
        semantic = inventory.get("semantic_inventory") if isinstance(inventory.get("semantic_inventory"), dict) else {}
        self.areas: dict[str, dict[str, float]] = {}
        for time, table in (semantic.get("semantic_areas") or {}).items():
            if not isinstance(table, dict):
                continue
            self.areas[str(time)] = {}
            for label, entry in table.items():
                category = ontology.canonical_object(label)
                area = entry.get("aggregate_area") if isinstance(entry, dict) else entry
                if category is not None and _as_number(area) is not None:
                    self.areas[str(time)][category] = float(area)
        self.transfers: dict[tuple[str, str], float] = {}
        transfers = semantic.get("transfers")
        self.has_transfers = isinstance(transfers, dict)
        for source, targets in (transfers or {}).items():
            for target, value in (targets or {}).items() if isinstance(targets, dict) else []:
                a, b = ontology.canonical_object(source), ontology.canonical_object(target)
                if a and b and _as_number(value) is not None:
                    self.transfers[(a, b)] = float(value)
        self.semantic_scene = bool(self.areas) or any(n.get("node_type") == "region" for n in self.nodes.values())

    # categories
    def _categories_of(self, node: dict[str, Any]) -> frozenset[str]:
        labels = set()
        for key in ("canonical_leaf", "canonical_root"):
            canonical = self.ontology.canonical_object(node.get(key))
            if canonical is not None:
                labels.update(self.ontology.lineage(canonical))
        return frozenset(labels)

    def members(self, time: str, category: str) -> list[dict[str, Any]]:
        kinds = {"region"} if self.semantic_scene else {"object"}
        return [
            node
            for node in self.by_time.get(time, [])
            if node.get("node_type") in kinds and category in self.node_categories[str(node.get("node_id"))]
        ]

    def present(self, time: str, category: str) -> bool:
        if self.semantic_scene and self.areas.get(time, {}).get(category, 0) > 0:
            return True
        return bool(self.members(time, category))

    def closed(self, time: str, category: str, cells: frozenset[str] | None = None) -> bool:
        return self.present(time, category) or self.scopes.closes_category(category, time, cells)

    # geometry
    @staticmethod
    def cell(node: dict[str, Any]) -> str | None:
        geometry = node.get("geometry") if isinstance(node.get("geometry"), dict) else {}
        return CELL_KEYS.get(normalize_label(geometry.get("region_bin_3x3")))

    @staticmethod
    def cells_touched(node: dict[str, Any]) -> set[str]:
        geometry = node.get("geometry") if isinstance(node.get("geometry"), dict) else {}
        cells = {CELL_KEYS.get(normalize_label(part.get("region_bin_3x3"))) for part in geometry.get("components") or [] if isinstance(part, dict)}
        cells.add(SceneFacts.cell(node))
        return {cell for cell in cells if cell}

    @staticmethod
    def bbox(node: dict[str, Any]) -> list[float] | None:
        geometry = node.get("geometry") if isinstance(node.get("geometry"), dict) else {}
        box = geometry.get("bbox")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                return [float(v) for v in box]
            except (TypeError, ValueError):
                return None
        return None

    def edge_between(self, source: str, target: str, predicate: str) -> str | None:
        edge_id = self.edge_index.get((source, target, predicate))
        if edge_id:
            return edge_id
        if predicate in INVERSE:
            edge_id = self.edge_index.get((target, source, INVERSE[predicate]))
            if edge_id:
                return edge_id
        if predicate in SYMMETRIC:
            return self.edge_index.get((target, source, predicate))
        return None

# Verification

class Verifier:
    def __init__(self, item: dict[str, Any], scene_graph: dict[str, Any], ontology: Ontology) -> None:
        self.item = item
        self.ontology = ontology
        self.program = item.get("program") if isinstance(item.get("program"), dict) else {}
        self.scopes = SlotScopes(self.program, ontology)
        self.facts = SceneFacts(scene_graph, ontology, self.scopes)

    def verify_claims(self, claims: list[Any]) -> tuple[list[VerificationResult], list[UnmappedClaim]]:
        results: list[VerificationResult] = []
        unmapped: list[UnmappedClaim] = []
        for index, raw in enumerate(claims):
            normalized = normalize_claim(raw, index, self.ontology)
            if isinstance(normalized, str):
                unmapped.append(UnmappedClaim(raw, normalized))
                continue
            label, reason, evidence = self.verify(normalized)
            results.append(VerificationResult(raw, label, reason, evidence, normalized))
        return results, unmapped

    def verify(self, claim: Claim) -> tuple[str, str, dict[str, Any]]:
        handler = {
            "Existence": self._existence,
            "Counting": self._counting,
            "Attribute": self._attribute,
            "Location": self._location,
            "Relation": self._relation,
        }[claim.claim_type]
        return handler(claim)

    # Existence
    def _existence(self, claim: Claim):
        facts = self.facts
        nodes = facts.members(claim.time, claim.subject)
        present = facts.present(claim.time, claim.subject)
        closed = facts.closed(claim.time, claim.subject)
        evidence = {"node_ids": _ids(nodes)}
        if claim.polarity:
            if present:
                return SUPPORT, "category present", evidence
            if closed:
                return CONTRADICT, "category absent inside a closed scope", evidence
            return UNCERTAIN, "category absent and its scope is not closed", evidence
        if present:
            return CONTRADICT, "category present", evidence
        if closed:
            return SUPPORT, "category absent inside a closed scope", {"node_ids": []}
        return UNCERTAIN, "absence outside a closed scope", {"node_ids": []}

    # Counting
    def _count_scope(self, time: str, category: str, region: str | None):
        """Nodes counted in a scope, or the reason the count is undecidable."""
        facts = self.facts
        if facts.semantic_scene:
            return None, "category is not annotated as instances"
        cells = self.ontology.location_cells(region) if region else None
        members = facts.members(time, category)
        if cells is not None and any(facts.cell(node) is None for node in members):
            return None, "count scope has unlocated objects"
        if not facts.closed(time, category, cells):
            return None, "count scope is not closed"
        return [node for node in members if cells is None or facts.cell(node) in cells], ""

    def _counting(self, claim: Claim):
        counted, reason = self._count_scope(claim.time, claim.subject, claim.subject_region)
        if counted is None:
            return UNCERTAIN, reason, {}
        if claim.bound is None:
            evidence = {"node_ids": _ids(counted), "actual_count": len(counted)}
            if len(counted) == claim.quantity:
                return SUPPORT, f"count {len(counted)} matches", evidence
            return CONTRADICT, f"count {claim.quantity} differs from annotated {len(counted)}", evidence
        other, reason = self._count_scope(claim.time, str(claim.object), claim.object_region)
        if other is None:
            return UNCERTAIN, reason, {}
        holds = len(counted) > len(other) if claim.bound == "gt" else len(counted) < len(other)
        evidence = {"subject_count": len(counted), "object_count": len(other), "node_ids": _ids(counted)}
        return (SUPPORT if holds else CONTRADICT), f"{len(counted)} {claim.bound} {len(other)} is {holds}", evidence

    # Location
    def _location(self, claim: Claim):
        facts = self.facts
        cells = self.ontology.location_cells(claim.value)
        if cells is None:
            return UNCERTAIN, f"anchor '{claim.value}' is not stable", {}
        members = facts.members(claim.time, claim.subject)
        if facts.semantic_scene:
            hits = [node for node in members if facts.cells_touched(node) & cells]
            evidence = {"node_ids": _ids(hits)}
            if claim.polarity:
                return (SUPPORT, "labeled region lies in the anchor", evidence) if hits else (UNCERTAIN, "land-cover labels are not complete for locations", evidence)
            return (CONTRADICT, "labeled region lies in the anchor", evidence) if hits else (UNCERTAIN, "land-cover labels are not complete for locations", {})
        hits = [node for node in members if facts.cell(node) in cells]
        readable = all(facts.cell(node) is not None for node in members)
        closed = facts.closed(claim.time, claim.subject) and readable
        evidence = {"node_ids": _ids(hits), "candidate_node_ids": _ids(members)}
        if claim.polarity:
            if hits:
                return SUPPORT, "an instance lies in the anchor", evidence
            if closed:
                return CONTRADICT, "no instance lies in the anchor", evidence
            return UNCERTAIN, "location outside a closed scope", evidence
        if hits:
            return CONTRADICT, "an instance lies in the anchor", evidence
        if closed:
            return SUPPORT, "no instance lies in the anchor", {"node_ids": [], "candidate_node_ids": _ids(members)}
        return UNCERTAIN, "regional absence outside a closed scope", {}

    # Attribute
    def _attribute(self, claim: Claim):
        facts = self.facts
        name = str(claim.attribute)
        if name == "aggregate_area":
            return self._aggregate_area(claim)
        if name == "change_state":
            members = [
                node
                for node in facts.by_time.get("pair", []) + facts.by_time.get(claim.time, [])
                if claim.subject in facts.node_categories[str(node.get("node_id"))]
            ]
        elif facts.semantic_scene:
            return UNCERTAIN, f"attribute channel '{name}' is not annotated for land cover", {}
        else:
            members = facts.members(claim.time, claim.subject)
        truths = [(node, self._attribute_truth(node, name, claim.value)) for node in members]
        matched = [node for node, truth in truths if truth is True]
        evidence = {"node_ids": _ids(matched), "candidate_node_ids": _ids(members)}
        if matched:
            return SUPPORT, f"attribute {name} matched", evidence
        closed = facts.closed(claim.time, claim.subject) or self.scopes.closes_attribute(claim.subject, claim.time, name)
        if truths and closed and all(truth is False for _node, truth in truths):
            return CONTRADICT, f"every annotated {claim.subject} disagrees on {name}", evidence
        if not truths:
            return UNCERTAIN, "referred entity is not resolved", evidence
        return UNCERTAIN, f"attribute channel '{name}' is not decided", evidence

    def _attribute_truth(self, node: dict[str, Any], name: str, value: Any) -> bool | None:
        attributes = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if name == "subtype":
            return self._subtype_truth(node, str(value))
        if name == "center":
            box = self.facts.bbox(node)
            if box is None or not isinstance(value, list):
                return None
            x, y = value
            return box[0] <= x <= box[2] and box[1] <= y <= box[3]
        if name not in attributes:
            return None
        observed = attributes[name]
        if name in self.ontology.value_lookup:
            observed = self.ontology.canonical_value(name, observed) or normalize_label(observed)
        return normalize_label(observed) == normalize_label(value)

    def _subtype_truth(self, node: dict[str, Any], value: str) -> bool | None:
        leaf = self.ontology.canonical_object(node.get("canonical_leaf")) or self.ontology.canonical_object(node.get("canonical_root"))
        if leaf is None:
            return None
        if value in self.ontology.lineage(leaf):
            return True
        if leaf in self.ontology.lineage(value):
            return None  # the annotation is coarser than the claimed subtype
        return False

    def _aggregate_area(self, claim: Claim):
        facts = self.facts
        if not facts.semantic_scene:
            return UNCERTAIN, "aggregate_area is annotated only for land cover", {}
        observed = facts.areas.get(claim.time, {}).get(claim.subject)
        if observed is None:
            if facts.closed(claim.time, claim.subject) or self.scopes.closes_attribute(claim.subject, claim.time, "aggregate_area"):
                observed = 0.0
            else:
                return UNCERTAIN, "aggregate_area outside a closed scope", {}
        nodes = _ids(facts.members(claim.time, claim.subject))
        if abs(float(claim.value) - observed) <= 1e-6:
            return SUPPORT, f"aggregate_area {observed:g} matches", {"node_ids": nodes, "actual": observed}
        return CONTRADICT, f"aggregate_area {claim.value:g} differs from annotated {observed:g}", {"node_ids": nodes, "actual": observed}

    # Relation
    def _relation(self, claim: Claim):
        facts = self.facts
        predicate = str(claim.predicate)
        if predicate == TRANSFER:
            if not facts.has_transfers:
                return UNCERTAIN, "no labeled transitions", {}
            holds = facts.transfers.get((claim.subject, str(claim.object)), 0.0) > 0
            if holds == claim.polarity:
                return SUPPORT, f"transition recorded={holds}", {}
            return CONTRADICT, f"transition recorded={holds}", {}

        subjects = facts.members(claim.time, claim.subject)
        objects = facts.members(claim.time, str(claim.object))
        geometric = predicate in DIRECTIONAL or predicate in TOPOLOGICAL
        both_closed = facts.closed(claim.time, claim.subject) and facts.closed(claim.time, str(claim.object))
        if geometric:
            closed = both_closed and not facts.semantic_scene
        else:
            closed = both_closed and self.scopes.closes_relation(claim.subject, predicate, str(claim.object), claim.time)

        truths = []
        for s in subjects:
            for o in objects:
                if s is o:
                    continue
                truths.append(((str(s.get("node_id")), str(o.get("node_id"))), self._relation_truth(s, o, predicate, closed)))
        holding = [pair for pair, truth in truths if truth is True]
        evidence = {
            "pairs": [list(pair) for pair in holding],
            "edge_ids": sorted({e for s, o in holding if (e := facts.edge_between(s, o, predicate))}),
            "node_ids": sorted({node for pair in holding for node in pair}),
        }
        all_false = closed and all(truth is False for _pair, truth in truths)
        if claim.polarity:
            if holding:
                return SUPPORT, f"{predicate} holds for a candidate pair", evidence
            if all_false:
                return CONTRADICT, f"{predicate} holds for no candidate pair", evidence
            return UNCERTAIN, "relation is not decided", evidence
        if holding:
            return CONTRADICT, f"{predicate} holds for a candidate pair", evidence
        if all_false:
            return SUPPORT, f"{predicate} holds for no candidate pair", {"pairs": [], "edge_ids": [], "node_ids": []}
        return UNCERTAIN, "relation is not decided", {}

    def _relation_truth(self, s: dict[str, Any], o: dict[str, Any], predicate: str, closed: bool) -> bool | None:
        facts = self.facts
        sid, oid = str(s.get("node_id")), str(o.get("node_id"))
        if facts.edge_between(sid, oid, predicate):
            return True
        if predicate in DIRECTIONAL:
            opposite = INVERSE[predicate]
            if facts.edge_between(sid, oid, opposite):
                return False
            a, b = facts.bbox(s), facts.bbox(o)
            if a is None or b is None:
                return None
            if _separated(a, b, predicate):
                return True
            if _separated(a, b, opposite):
                return False
            return None
        if predicate in TOPOLOGICAL:
            a, b = facts.bbox(s), facts.bbox(o)
            if a is not None and b is not None and _disjoint(a, b):
                return False
            return None
        return False if closed else None


def _separated(a: list[float], b: list[float], predicate: str) -> bool:
    """Box a lies entirely on the given side of box b."""
    if predicate == "left_of":
        return a[2] <= b[0]
    if predicate == "right_of":
        return a[0] >= b[2]
    if predicate == "above":
        return a[3] <= b[1]
    return a[1] >= b[3]


def _disjoint(a: list[float], b: list[float]) -> bool:
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def _ids(nodes: list[dict[str, Any]]) -> list[str]:
    return [str(node.get("node_id")) for node in nodes]

# Slot filling

@dataclass(frozen=True)
class Fact:
    claim: Claim
    nodes: frozenset[str]
    pairs: frozenset[tuple[str, str]] = field(default_factory=frozenset)


def supported_facts(results: list[VerificationResult]) -> list[Fact]:
    facts: list[Fact] = []
    for result in results:
        if result.label != SUPPORT or result.normalized is None:
            continue
        claim = result.normalized
        nodes = frozenset(str(n) for n in result.evidence.get("node_ids", []))
        pairs = frozenset(tuple(pair) for pair in result.evidence.get("pairs", []))
        facts.append(Fact(claim, nodes, pairs))
        if claim.claim_type == "Relation" and claim.predicate != TRANSFER:
            inverse = INVERSE.get(str(claim.predicate)) or (claim.predicate if claim.predicate in SYMMETRIC else None)
            if inverse:
                swapped = replace(claim, subject=str(claim.object), object=claim.subject, predicate=inverse)
                facts.append(Fact(swapped, nodes, frozenset((o, s) for s, o in pairs)))
    return facts


class SlotFiller:
    def __init__(self, item: dict[str, Any], verifier: Verifier, contract: Contract) -> None:
        self.item = item
        self.verifier = verifier
        self.ontology = verifier.ontology
        self.contract = contract
        self.program = contract.program

    def supports_gold_answer(self, results: list[VerificationResult]) -> bool:
        slots = list(self.contract.required)
        if not slots:
            return False
        facts = supported_facts(results)
        candidates = []
        for slot in slots:
            options = [fact for fact in facts if self._matches(fact, slot)]
            options.extend(self._composed_counts(facts, slot))
            if not options:
                return False
            candidates.append(options)
        gold = gold_answer(self.item)
        for assignment in self._assignments(slots, candidates, 0, {}):
            if _answer_equal(self.item, execute_answer_fn(self.program, assignment), gold):
                return True
        return False

    def _assignments(self, slots, candidates, index, current) -> Iterator[dict[str, Any]]:
        if index == len(slots):
            yield dict(current)
            return
        slot = slots[index]
        for fact in candidates[index]:
            candidate = dict(current)
            if self._bind_outputs(candidate, fact, slot):
                yield from self._assignments(slots, candidates, index + 1, candidate)

    # matching
    def _matches(self, fact: Fact, slot: dict[str, Any]) -> bool:
        claim = fact.claim
        claim_type = str(slot.get("claim_type") or "")
        if claim.claim_type != claim_type or claim.time != slot_time(slot):
            return False
        constraints = slot_constraints(slot)
        ontology = self.ontology

        if "subject" in constraints:
            expected = _scoped_category(constraints.get("subject"), ontology, allow_region=True)
            if isinstance(expected, str):
                return False
            if claim_type == "Counting":
                if (claim.subject, claim.subject_region) != expected or claim.bound is not None:
                    return False
            elif not self._compatible(claim.subject, expected[0]):
                return False
        if "object" in constraints:
            expected = _scoped_category(constraints.get("object"), ontology, allow_region=False)
            if isinstance(expected, str) or claim.object is None or not self._compatible(claim.object, expected[0]):
                return False
        if "predicate" in constraints and claim.predicate != ontology.canonical_relation(constraints["predicate"]):
            return False
        if "name" in constraints and claim.attribute != ontology.canonical_attribute(constraints["name"]):
            return False
        if "quantity" in constraints and claim.quantity != _as_count(constraints["quantity"]):
            return False
        if "value" in constraints and not self._value_matches(claim, constraints["value"]):
            return False
        if claim_type == "Location" and "value" in constraints and claim.polarity is not bool(constraints.get("polarity", True)):
            return False
        return self._denotation_matches(fact, slot)

    def _compatible(self, label: str, expected: str) -> bool:
        return label == expected or self.ontology.is_same_or_descendant(label, expected)

    def _value_matches(self, claim: Claim, expected: Any) -> bool:
        ontology = self.ontology
        if claim.claim_type in {"Existence", "Relation"}:
            return claim.polarity is _as_bool(expected)
        if claim.claim_type == "Location":
            return claim.value == ontology.canonical_location(expected)
        if claim.claim_type == "Counting":
            return claim.quantity == _as_count(expected)
        if claim.attribute == "subtype":
            return claim.value == ontology.canonical_object(expected)
        if claim.attribute == "aggregate_area":
            number = _as_number(expected)
            return number is not None and abs(float(claim.value) - number) <= 1e-6
        if claim.attribute == "center":
            return claim.value == parse_point(expected)
        canonical = ontology.canonical_value(str(claim.attribute), expected)
        return normalize_label(claim.value) == normalize_label(canonical or expected)

    def _denotation_matches(self, fact: Fact, slot: dict[str, Any]) -> bool:
        refs = slot.get("refs") if isinstance(slot.get("refs"), dict) else {}
        node_refs = {str(node_id) for node_id in refs.get("node_ids", [])}
        if not node_refs <= fact.nodes:
            return False
        for edge_id in refs.get("edge_ids", []):
            edge = self.verifier.facts.edges.get(str(edge_id))
            if edge is None or (str(edge.get("source")), str(edge.get("target"))) not in fact.pairs:
                return False
        return True

    # outputs
    def _bind_outputs(self, assignment: dict[str, Any], fact: Fact, slot: dict[str, Any]) -> bool:
        for var, field_name in self._output_bindings(slot):
            value = self._output_value(fact, slot, var, field_name)
            if value is _MISSING:
                return False
            if var in assignment and not _same_value(assignment[var], value):
                return False
            assignment[var] = value
        return True

    def _output_bindings(self, slot: dict[str, Any]) -> list[tuple[str, str]]:
        bindings = [(str(var), str(field_name)) for var, field_name in slot_outputs(slot).items()]
        answer_fn = self.program.get("answer_fn") if isinstance(self.program.get("answer_fn"), dict) else {}
        if answer_fn.get("op") == "aggregate_pattern" and slot.get("claim_type") == "Counting":
            subject = str(slot_constraints(slot).get("subject") or "")
            if "::" in subject:
                slot_category, region = subject.rsplit("::", 1)
                category = str(answer_fn.get("category") or "")
                if not category or normalize_label(slot_category) == normalize_label(category):
                    var = f"count:{category or slot_category}::{region}"
                    if all(existing != var for existing, _ in bindings):
                        bindings.append((var, "quantity"))
        return bindings

    def _output_value(self, fact: Fact, slot: dict[str, Any], var: str, field_name: str) -> Any:
        claim = fact.claim
        if field_name == "value":
            if claim.claim_type == "Location":
                if claim.polarity:
                    return claim.value
                target = self._answer_target(slot, var, field_name)
                if target is not _MISSING and self.ontology.canonical_location(target) == claim.value:
                    return False
                return _MISSING
            if claim.claim_type in {"Existence", "Relation"}:
                return claim.polarity
            return claim.value
        if field_name == "quantity":
            return claim.quantity
        if field_name == "predicate":
            return claim.predicate
        if field_name in {"subject", "object"}:
            return getattr(claim, field_name)
        if field_name in {"subject_node", "object_node"}:
            pair = self._slot_pair(slot, fact)
            if pair is None:
                return _MISSING
            return pair[0] if field_name == "subject_node" else pair[1]
        return _MISSING

    def _slot_pair(self, slot: dict[str, Any], fact: Fact) -> tuple[str, str] | None:
        refs = slot.get("refs") if isinstance(slot.get("refs"), dict) else {}
        for edge_id in refs.get("edge_ids", []):
            edge = self.verifier.facts.edges.get(str(edge_id))
            if edge is not None:
                return str(edge.get("source")), str(edge.get("target"))
        if len(fact.pairs) == 1:
            return next(iter(fact.pairs))
        return None

    def _answer_target(self, slot: dict[str, Any], var: str, field_name: str) -> Any:
        answer_fn = self.program.get("answer_fn") if isinstance(self.program.get("answer_fn"), dict) else {}
        if answer_fn.get("op") not in {"equals", "equals_label"}:
            return _MISSING
        if str(answer_fn.get("claim_type") or "") != str(slot.get("claim_type") or ""):
            return _MISSING
        if str(answer_fn.get("var") or "") != var or str(answer_fn.get("field") or "") != field_name:
            return _MISSING
        return answer_fn.get("target", _MISSING)

    # composed counts
    def _composed_counts(self, facts: list[Fact], slot: dict[str, Any]) -> list[Fact]:
        """Counts summed over supported exact counts on a disjoint cover of the slot's scope."""
        if slot.get("claim_type") != "Counting":
            return []
        expected = _scoped_category(slot_constraints(slot).get("subject"), self.ontology, allow_region=True)
        if isinstance(expected, str):
            return []
        category, region = expected
        target_cells = self.ontology.location_cells(region) if region else frozenset(GRID_REGIONS)
        if target_cells is None or len(target_cells) < 2:
            return []
        time = slot_time(slot)
        parts: list[tuple[frozenset[str], int, frozenset[str]]] = []
        for fact in facts:
            claim = fact.claim
            if claim.claim_type != "Counting" or claim.bound is not None or claim.time != time:
                continue
            if claim.subject != category or claim.subject_region is None:
                continue
            cells = self.ontology.location_cells(claim.subject_region)
            if cells is None or not cells < target_cells:
                continue
            part = (cells, int(claim.quantity or 0), fact.nodes)
            if part not in parts:
                parts.append(part)

        composed: list[Fact] = []

        def cover(remaining: frozenset[str], total: int, nodes: frozenset[str]) -> None:
            if not remaining:
                composed.append(Fact(Claim(-1, "Counting", time, category, region, quantity=total), nodes))
                return
            cell = min(remaining)  # fixing the first uncovered cell avoids permuted covers
            for cells, count, part_nodes in parts:
                if cell in cells and cells <= remaining and not nodes & part_nodes:
                    cover(remaining - cells, total + count, nodes | part_nodes)

        cover(frozenset(target_cells), 0, frozenset())
        return [fact for fact in composed if self._matches(fact, slot)]


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool):
        return abs(float(left) - float(right)) <= 1e-6
    return normalize_label(left) == normalize_label(right)


def _answer_equal(item: dict[str, Any], left: Any, right: Any) -> bool:
    if left is None:
        return False
    left_key = normalize_text_key(normalize_answer(item, left) or left)
    right_key = normalize_text_key(right)
    return bool(left_key) and (left_key == right_key or left_key.replace(" ", "") == right_key.replace(" ", ""))

# Entry point

def verify_item(
    item: dict[str, Any],
    scene_graph: dict[str, Any],
    claims: list[Any],
    ontology: Ontology,
) -> tuple[list[VerificationResult], list[UnmappedClaim], bool, Contract]:
    """Verify all claims of one response and decide whether they fill the contract."""
    verifier = Verifier(item, scene_graph, ontology)
    results, unmapped = verifier.verify_claims(claims)
    contract = build_contract(item, ontology)
    filled = SlotFiller(item, verifier, contract).supports_gold_answer(results)
    return results, unmapped, filled, contract


def validate_refs(item: dict[str, Any], scene_graph: dict[str, Any]) -> list[str]:
    node_ids = {str(node.get("node_id")) for node in scene_graph.get("nodes", []) if isinstance(node, dict)}
    edge_ids = {str(edge.get("edge_id")) for edge in scene_graph.get("edges", []) if isinstance(edge, dict)}
    errors: list[str] = []
    sources = [(f"support[{i}]", row) for i, row in enumerate(item.get("support", []), start=1)]
    program = item.get("program") if isinstance(item.get("program"), dict) else {}
    sources += [(f"program.slots[{i}]", slot) for i, slot in enumerate(program.get("slots", []), start=1)]
    for source, row in sources:
        refs = row.get("refs", {}) if isinstance(row, dict) else {}
        if not isinstance(refs, dict):
            continue
        errors.extend(f"{source}: missing node {n}" for n in refs.get("node_ids", []) if str(n) not in node_ids)
        errors.extend(f"{source}: missing edge {e}" for e in refs.get("edge_ids", []) if str(e) not in edge_ids)
    return errors
