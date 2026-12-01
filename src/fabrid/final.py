import csv
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fabrid.labels import EXPORT_FOLDERS, IMAGE_SUFFIXES, read_labels
from fabrid.pilot import export_names, input_dir, label_text
from fabrid.pilotarm import class_lookup
from fabrid.yolo import build_view, verify_view

COLUMNS = ["image", "source", "split", "group", "labels", "note"]
SOURCES = ("new", "old")
EXPECTED = {
    "splits": {"train": 2114, "valid": 474, "test": 493},
    "sources": {"new": 993, "old": 2088},
    "clean": 700,
}
VIEW_PARTS = {"train": "train", "valid": "val"}


@dataclass
class Item:
    name: str
    path: Path
    source: str
    split: str
    group: str
    polygons: list[tuple[int, np.ndarray]] = field(default_factory=list)
    label_path: Path | None = None


def find_root(slug: str, base: str | Path | None = None) -> Path:
    top = input_dir(slug, base)
    found = sorted(path.parent for path in top.rglob("manifest.csv"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one manifest.csv under {top}, found {len(found)}")
    return found[0]


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(COLUMNS)}")
        rows = list(reader)
    table = {}
    for row in rows:
        name = row["image"]
        if name in table:
            raise ValueError(f"{path}: image name {name} repeats")
        if row["split"] not in EXPORT_FOLDERS:
            raise ValueError(f"{path}: {name} has split {row['split']!r}")
        if row["source"] not in SOURCES:
            raise ValueError(f"{path}: {name} has source {row['source']!r}")
        if not row["group"].strip():
            raise ValueError(f"{path}: {name} has no group")
        table[name] = row
    return table


def folder_files(root: Path) -> dict[str, tuple[str, Path, Path]]:
    files = {}
    for split in EXPORT_FOLDERS:
        labels = {path.stem for path in (root / split / "labels").iterdir()}
        stems = set()
        for path in sorted((root / split / "images").iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"{split}/images holds {path.name}, which is not an image")
            if path.name in files:
                raise ValueError(f"image name {path.name} repeats across folders")
            if path.stem in stems:
                raise ValueError(f"{split}: two images share the label name {path.stem}")
            stems.add(path.stem)
            files[path.name] = (split, path, root / split / "labels" / f"{path.stem}.txt")
        if stems != labels:
            apart = sorted(stems ^ labels)
            raise ValueError(f"{split}: images and label files differ, e.g. {apart[:5]}")
    return files


def check_splits(files: dict, manifest: dict) -> None:
    apart = sorted(set(files) ^ set(manifest))
    if apart:
        raise ValueError(f"folders and manifest list different images, e.g. {apart[:5]}")
    moved = sorted(name for name, entry in files.items() if entry[0] != manifest[name]["split"])
    if moved:
        raise ValueError(f"folder and manifest split differ for {moved[:5]}")


def check_groups(manifest: dict) -> None:
    seen = {}
    for row in manifest.values():
        first = seen.setdefault(row["group"], row["split"])
        if first != row["split"]:
            raise ValueError(f"group {row['group']} spans {first} and {row['split']}")


def counts(items: list[Item]) -> dict:
    return {
        "splits": {s: sum(item.split == s for item in items) for s in EXPORT_FOLDERS},
        "sources": {s: sum(item.source == s for item in items) for s in SOURCES},
        "clean": sum(not item.polygons for item in items),
    }


def check_counts(items: list[Item], expected: dict) -> None:
    found = counts(items)
    if found != expected:
        raise ValueError(f"dataset counts {found} differ from the expected {expected}")


def read_polygons(label: Path, lookup: dict[int, int], listed: str) -> list:
    polygons, lines = read_labels(label)
    if len(polygons) != lines:
        raise ValueError(f"{label.name}: {lines - len(polygons)} label lines are not valid")
    if str(lines) != listed:
        raise ValueError(f"{label.name}: {lines} label lines, manifest says {listed}")
    return [(lookup[class_id], points) for class_id, points in polygons]


def load(root: Path, expected: dict | None = None) -> list[Item]:
    lookup = class_lookup(export_names(root))
    manifest = read_manifest(root / "manifest.csv")
    files = folder_files(root)
    check_splits(files, manifest)
    check_groups(manifest)
    items = []
    for name in sorted(files):
        split, path, label = files[name]
        row = manifest[name]
        polygons = read_polygons(label, lookup, row["labels"])
        items.append(Item(name, path, row["source"], split, row["group"], polygons))
    check_counts(items, expected or EXPECTED)
    return items


def part(items: list[Item], split: str) -> list[Item]:
    return [item for item in items if item.split == split]


def groups_of(items: list[Item]) -> np.ndarray:
    return np.array([item.group for item in items])


def split_mapping(items: list[Item]) -> dict[str, str]:
    return {item.name: VIEW_PARTS.get(item.split, item.split) for item in items}


def training_mapping(items: list[Item]) -> dict[str, str]:
    return {item.name: VIEW_PARTS[item.split] for item in items if item.split in VIEW_PARTS}


def unlabelled(items: list[Item]) -> list[SimpleNamespace]:
    return [SimpleNamespace(name=item.name, path=item.path, polygons=[]) for item in items]


def views_dir() -> Path:
    return Path(os.environ.get("FABRID_VIEWS", "/tmp/fabrid_views")) / "final"


def training_view(items: list[Item], view_dir: Path) -> Path:
    mapping = training_mapping(items)
    data_yaml = build_view(items, mapping, view_dir)
    for item in items:
        if item.name in mapping:
            label = view_dir / mapping[item.name] / "labels" / f"{Path(item.name).stem}.txt"
            label.write_text(label_text(item.polygons), encoding="utf-8")
    verify_view(view_dir, mapping, split_mapping(items))
    return data_yaml


def report(root: Path, items: list[Item]) -> None:
    print(f"dataset {root}: {len(items)} images, {counts(items)['clean']} clean")
    for split in EXPORT_FOLDERS:
        members = part(items, split)
        sources = Counter(item.source for item in members)
        print(
            f"{split}: {len(members)} images ({sources['new']} new, {sources['old']} old) in "
            f"{len({item.group for item in members})} groups"
        )
