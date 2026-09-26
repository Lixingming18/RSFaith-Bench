from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .program import BROAD_REGION_GROUPS, GRID_REGIONS
from .utils import normalize_label


DEFAULT_ONTOLOGY_PATH = Path(__file__).with_name("ontology.yaml")
ONTOLOGY_ENV = "RSFAITH_ONTOLOGY"

# Evidence contracts of proximity and projective-ordering questions record object
# centres as `center` attributes (point locations). The verifier accepts them, but
# they are not part of the extractor label space.
CONTRACT_ONLY_ATTRIBUTES = ("center",)

# Location labels resolved to canonical 3x3 cells. Anchors without a fixed cell set
# (for example foreground or background) are mappable but never decide a claim.
NAMED_REGION_GROUPS: dict[str, tuple[str, ...]] = {
    "left_side": BROAD_REGION_GROUPS["broad:left_side"],
    "right_side": BROAD_REGION_GROUPS["broad:right_side"],
    "top": BROAD_REGION_GROUPS["broad:upper_part"],
    "bottom": BROAD_REGION_GROUPS["broad:lower_part"],
}


@dataclass(frozen=True)
class Ontology:
    objects: tuple[str, ...]
    parents: dict[str, str]
    object_lookup: dict[str, str]
    synonyms: dict[str, str]
    relations: tuple[str, ...]
    relation_lookup: dict[str, str]
    locations: tuple[str, ...]
    location_lookup: dict[str, str]
    attributes: tuple[str, ...]
    attribute_lookup: dict[str, str]
    attribute_values: dict[str, tuple[str, ...]]
    value_lookup: dict[str, dict[str, str]]

    # canonicalisation
    def canonical_object(self, label: Any) -> str | None:
        key = normalize_label(label)
        if not key:
            return None
        canonical = self.object_lookup.get(key)
        if canonical is None:
            for singular in _singular_forms(key):
                canonical = self.object_lookup.get(singular)
                if canonical is not None:
                    break
        if canonical is None:
            return None
        return self.synonyms.get(canonical, canonical)

    def canonical_relation(self, label: Any) -> str | None:
        return self.relation_lookup.get(normalize_label(label))

    def canonical_location(self, label: Any) -> str | None:
        key = normalize_label(label)
        if key in self.location_lookup:
            return self.location_lookup[key]
        for name in BROAD_REGION_GROUPS:
            if normalize_label(name) == key:
                return name
        return None

    def canonical_attribute(self, label: Any) -> str | None:
        return self.attribute_lookup.get(normalize_label(label))

    def canonical_value(self, attribute: str, value: Any) -> str | None:
        lookup = self.value_lookup.get(attribute)
        if lookup is None:
            return None
        return lookup.get(normalize_label(value))

    # hierarchy
    def lineage(self, label: str) -> list[str]:
        """The label followed by its ancestors, nearest first."""
        chain = [label]
        seen = {label}
        while chain[-1] in self.parents:
            parent = self.parents[chain[-1]]
            if parent in seen:
                break
            chain.append(parent)
            seen.add(parent)
        return chain

    def is_same_or_descendant(self, label: str, ancestor: str) -> bool:
        return ancestor in self.lineage(label)

    # locations
    def location_cells(self, label: str | None) -> frozenset[str] | None:
        """Cells denoted by a canonical location label; None for unstable anchors."""
        if label is None:
            return None
        if label in GRID_REGIONS:
            return frozenset((label,))
        if label in NAMED_REGION_GROUPS:
            return frozenset(NAMED_REGION_GROUPS[label])
        if label in BROAD_REGION_GROUPS:
            return frozenset(BROAD_REGION_GROUPS[label])
        return None

    # extractor label space
    def label_space(self) -> dict[str, Any]:
        extractor_attributes = [name for name in self.attributes if name not in CONTRACT_ONLY_ATTRIBUTES]
        return {
            "objects": list(self.objects),
            "relations": list(self.relations),
            "locations": list(self.locations),
            "attributes": extractor_attributes,
            "attribute_values": {
                name: list(values)
                for name, values in self.attribute_values.items()
                if values and name in extractor_attributes
            },
        }


def _singular_forms(key: str) -> list[str]:
    forms = []
    if key.endswith("ies"):
        forms.append(key[:-3] + "y")
    if key.endswith("es"):
        forms.append(key[:-2])
    if key.endswith("s"):
        forms.append(key[:-1])
    return forms


def _resolve_ambiguous(candidates: list[str], parents: dict[str, str], key: str) -> str:
    """Prefer the label spelled like the alias, then the most general label."""
    for label in candidates:
        if normalize_label(label) == key:
            return label
    ancestors = []
    for label in candidates:
        chain, current = set(), label
        while current in parents and current not in chain:
            chain.add(current)
            current = parents[current]
        chain.add(current)
        ancestors.append(chain)
    for label in candidates:
        if all(label in lineage for lineage in ancestors):
            return label
    return sorted(candidates)[0]


def _build_lookup(canonicals: list[str], aliases: dict[str, list[str]], parents: dict[str, str] | None = None) -> dict[str, str]:
    options: dict[str, list[str]] = {}
    for canonical in canonicals:
        for surface in [canonical, *(aliases.get(canonical) or [])]:
            key = normalize_label(surface)
            if key and canonical not in options.setdefault(key, []):
                options[key].append(canonical)
    return {
        key: labels[0] if len(labels) == 1 else _resolve_ambiguous(labels, parents or {}, key)
        for key, labels in options.items()
    }


def load_ontology(path: str | Path | None = None) -> Ontology:
    source = Path(path or os.environ.get(ONTOLOGY_ENV) or DEFAULT_ONTOLOGY_PATH).expanduser()
    return _load_ontology_cached(str(source.resolve()))


@lru_cache(maxsize=4)
def _load_ontology_cached(path: str) -> Ontology:
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"ontology not found: {path}; pass --ontology or set {ONTOLOGY_ENV} to src/rsfaith_bench/ontology.yaml"
        )
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    space = payload["label_space"]
    categories = payload.get("categories") or []

    parents = {
        str(row["canonical_leaf"]): str(row["canonical_root"])
        for row in categories
        if row.get("canonical_leaf") != row.get("canonical_root")
    }
    object_aliases: dict[str, list[str]] = {
        str(label): [str(alias) for alias in (aliases or [])]
        for label, aliases in (space.get("object_aliases") or {}).items()
    }
    for row in categories:
        object_aliases.setdefault(str(row["canonical_leaf"]), []).extend(str(a) for a in row.get("aliases") or [])
    objects = [str(label) for label in space["object_labels"]]
    object_lookup = _build_lookup(objects, object_aliases, parents)

    # A leaf listed among its root's aliases names the root category itself.
    synonyms = {}
    for leaf, root in parents.items():
        root_forms = {normalize_label(alias) for alias in object_aliases.get(root, [])}
        if normalize_label(leaf) in root_forms:
            synonyms[leaf] = root

    relations = [str(label) for label in space["relation_labels"]]
    relation_aliases = {str(k): [str(a) for a in (v or [])] for k, v in (space.get("relation_aliases") or {}).items()}
    locations = [str(label) for label in space["location_labels"]]
    location_aliases = {str(k): [str(a) for a in (v or [])] for k, v in (space.get("location_aliases") or {}).items()}

    schema = space.get("attribute_schema") or {}
    attributes = [str(key) for key in schema.get("keys", [])]
    for name in CONTRACT_ONLY_ATTRIBUTES:
        if name not in attributes:
            attributes.append(name)
    key_aliases = {str(k): [str(a) for a in (v or [])] for k, v in (schema.get("key_aliases") or {}).items()}
    attribute_values = {str(k): tuple(str(v) for v in (vals or [])) for k, vals in (schema.get("values_by_key") or {}).items()}
    value_lookup: dict[str, dict[str, str]] = {}
    for name, values in attribute_values.items():
        if not values:
            continue
        value_aliases = (schema.get("value_aliases_by_key") or {}).get(name) or {}
        value_lookup[name] = _build_lookup(list(values), {str(k): [str(a) for a in (v or [])] for k, v in value_aliases.items()})

    return Ontology(
        objects=tuple(objects),
        parents=parents,
        object_lookup=object_lookup,
        synonyms=synonyms,
        relations=tuple(relations),
        relation_lookup=_build_lookup(relations, relation_aliases),
        locations=tuple(locations),
        location_lookup=_build_lookup(locations, location_aliases),
        attributes=tuple(attributes),
        attribute_lookup=_build_lookup(attributes, key_aliases),
        attribute_values=attribute_values,
        value_lookup=value_lookup,
    )


POINT_RE = re.compile(r"^\s*[\[(]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\])]?\s*$")


def parse_point(value: Any) -> list[float] | None:
    """A point written as [x, y], (x, y), or "x, y"."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return [float(value[0]), float(value[1])]
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        match = POINT_RE.match(value)
        if match:
            return [float(match.group(1)), float(match.group(2))]
    return None
