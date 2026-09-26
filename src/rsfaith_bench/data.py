from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .utils import load_json, read_records


# Level directories: the subset uses snake_case names, the full release uses the level
# names ("Perception", "Relational reasoning", "Temporal reasoning").
LEVEL_DIRS: dict[str, tuple[str, ...]] = {
    "perception": ("perception", "Perception"),
    "relational_reasoning": ("relational_reasoning", "Relational reasoning", "Relational Reasoning"),
    "temporal_reasoning": ("temporal_reasoning", "Temporal reasoning", "Temporal Reasoning"),
}
LEVEL_NAMES = {
    "perception": "Perception",
    "relational_reasoning": "Relational reasoning",
    "temporal_reasoning": "Temporal reasoning",
}


@dataclass(frozen=True)
class ItemPaths:
    item_dir: Path
    image_t1: Path
    image_t2: Path | None
    scene_graph: Path


def iter_category_files(data_root: str | Path) -> Iterable[tuple[str, Path]]:
    root = Path(data_root).expanduser()
    seen: set[tuple[int, int]] = set()
    for slug, names in LEVEL_DIRS.items():
        for name in names:
            level_path = root / name
            if not level_path.is_dir():
                continue
            # Case-insensitive file systems resolve "perception" and "Perception" to one directory.
            stat = level_path.stat()
            if (stat.st_dev, stat.st_ino) in seen:
                continue
            seen.add((stat.st_dev, stat.st_ino))
            for subdir in sorted(path for path in level_path.iterdir() if path.is_dir()):
                json_path = subdir / f"{subdir.name}.json"
                if json_path.is_file():
                    yield slug, json_path


def load_items(data_root: str | Path) -> list[dict[str, Any]]:
    root = Path(data_root).expanduser().resolve()
    items = [
        _attach_item_context(row, root, json_path.parent, slug)
        for slug, json_path in iter_category_files(root)
        for row in read_records(json_path)
    ]
    if items:
        return items
    metadata = root / "metadata.jsonl"
    if metadata.is_file():
        return [_item_from_metadata(row, root) for row in read_records(metadata)]
    return []


def _item_from_metadata(row: dict[str, Any], root: Path) -> dict[str, Any]:
    """Rebuild a record from the flat index (root-relative paths, JSON-encoded fields)."""
    item = dict(row)
    for key in ("support", "program"):
        encoded = item.pop(f"{key}_json", None)
        if key not in item and isinstance(encoded, str):
            item[key] = json.loads(encoded)
    if "images" not in item:
        t2 = item.pop("image_t2", None)
        item["images"] = {"mode": "pair" if t2 else "single", "t1": item.pop("image_t1", None), "t2": t2}
    return _attach_item_context(item, root, root, _level_slug(item.get("level")))


def _attach_item_context(row: dict[str, Any], data_root: Path, item_dir: Path, slug: str | None) -> dict[str, Any]:
    item = dict(row)
    slug = slug or _level_slug(item.get("level")) or item_dir.parent.name
    item.setdefault("level", LEVEL_NAMES.get(slug, slug))
    item.setdefault("subcategory", item_dir.name)
    item["_data_root"] = str(data_root)
    item["_item_dir"] = str(item_dir)
    item["_level_slug"] = slug
    return item


def _level_slug(level: Any) -> str | None:
    text = str(level or "").strip().lower()
    for slug in LEVEL_DIRS:
        if text.startswith(slug.split("_")[0]):
            return slug
    return None


def item_paths(item: dict[str, Any]) -> ItemPaths:
    item_dir = Path(str(item["_item_dir"]))
    images = item.get("images") if isinstance(item.get("images"), dict) else {}
    if not images.get("t1"):
        raise ValueError(f"missing t1 image path for {item_id(item)}")
    t2 = images.get("t2")
    return ItemPaths(
        item_dir=item_dir,
        image_t1=item_dir / str(images["t1"]),
        image_t2=(item_dir / str(t2)) if t2 else None,
        scene_graph=item_dir / str(item.get("scene_graph") or ""),
    )


def load_scene_graph(item: dict[str, Any]) -> dict[str, Any]:
    return load_json(item_paths(item).scene_graph)


def item_id(item: dict[str, Any]) -> str:
    return str(item.get("question_id") or item.get("item_id") or "")


def index_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("question_id") or row.get("item_id") or row.get("id") or "")
        if key:
            indexed[key] = row
    return indexed
