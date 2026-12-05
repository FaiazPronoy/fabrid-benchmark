import csv
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from conftest import write_image
from fabrid import evaluate, final, finalarm, pilotarm

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NAMES = ["hole", "missing yarn", "needle mark", "stain"]
ARMS = ("yolov8m", "yolov8m_aug", "yolo11m", "maskrcnn_r50", "maskrcnn_r50_aug", "fabrimssa_net")
SIZES = {"train": 12, "valid": 12, "test": 18}
SCORING = {"iou": 0.5, "tolerance_px": 2, "cldice_tol_px": 1}
SHAPES = ("0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4", "0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9")
START = datetime(2026, 5, 1, 9, 0, 0)


def load_yaml(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def write_manifest(root: Path, rows: list[dict]) -> None:
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, final.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(root: Path) -> list[dict]:
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def image_name(source: str, index: int) -> str:
    if source == "new":
        return f"new-{index}-Custom-_JPG.rf.{index:04x}.jpg"
    stamp = START + timedelta(seconds=2 * index)
    return f"IMG_{stamp:%Y%m%d_%H%M%S}_jpg.rf.{index:04x}.jpg"


def make_root(base: Path) -> Path:
    root = base / "fabrid-final" / "FabriD_final" / "FabriD_final"
    rows, index = [], 0
    for split, size in SIZES.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for position in range(size):
            source = "new" if position % 2 else "old"
            name = image_name(source, index)
            lines = [] if position % 6 == 5 else [f"{position % 4} {SHAPES[0]}"]
            if lines:
                lines.append(f"{(position + 1) % 4} {SHAPES[1]}")
            write_image(root / split / "images" / name, index)
            label = root / split / "labels" / f"{Path(name).stem}.txt"
            label.write_text("\n".join(lines), encoding="utf-8")
            group = f"{source}{split}{position // 4}"
            rows.append(dict(zip(final.COLUMNS, (name, source, split, group), strict=False)))
            rows[-1].update(labels=len(lines), note="")
            index += 1
    data = {"path": ".", "train": "train/images", "val": "valid/images", "names": NAMES}
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    write_manifest(root, rows)
    return root


def expected(root: Path) -> dict:
    rows = read_rows(root)
    return {
        "splits": {s: sum(r["split"] == s for r in rows) for s in SIZES},
        "sources": {s: sum(r["source"] == s for r in rows) for s in final.SOURCES},
        "clean": sum(r["labels"] == "0" for r in rows),
    }


def prepare(tmp_path: Path, monkeypatch) -> Path:
    made = make_root(tmp_path / "input")
    monkeypatch.setattr(final, "EXPECTED", expected(made))
    monkeypatch.setenv("FABRID_INPUT", str(tmp_path / "input"))
    monkeypatch.setenv("FABRID_REPO", str(tmp_path / "repo"))
    monkeypatch.setenv("FABRID_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("FABRID_VIEWS", str(tmp_path / "views"))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return made


def move(root: Path, row: dict, target: str) -> None:
    for kind, name in (("images", row["image"]), ("labels", f"{Path(row['image']).stem}.txt")):
        (root / row["split"] / kind / name).rename(root / target / kind / name)


def guesses(items, keep: int, count: int | None = None, score: float = 0.9) -> list[dict]:
    found = []
    for position, item in enumerate(items):
        if position % keep:
            continue
        instances, _ = evaluate.ground_truth(item, 32, 32)
        for instance in instances[:count]:
            top, bottom, left, right = instance.box
            box = (left, top, right, bottom)
            found.append(pilotarm.entry(item.name, instance.class_id, score, box, instance.mask))
    return found


def arm_config(arm: str) -> dict:
    return {"step": "final", "name": arm, "trainer": "yolo", "data": "fabrid-final"} | {
        "model": arm,
        "seed": 0,
        "hours_limit": 1,
        "publish": False,
        **SCORING,
    }


def run_arm(
    arm: str, root: Path, monkeypatch, valid_keep: int, test_keep: int, config=None
) -> Path:
    config = config or arm_config(arm)
    items = {item.name: item for item in final.load(root)}

    def predict(images):
        assert all(image.polygons == [] for image in images)
        full = [items[image.name] for image in images]
        return guesses(full, valid_keep if full[0].split == "valid" else test_keep)

    def trainer(given, data, deadline, run_dir):
        weights = root.parent / f"{given['name']}.weights"
        weights.write_bytes(f"{given['name']} {given['seed']}".encode())
        return finalarm.Trained(weights, predict, {"best_epoch": 3})

    monkeypatch.setitem(finalarm.TRAINERS, config["trainer"], trainer)
    finalarm.run(config)
    return Path(finalarm.runio.repo_root()) / "results" / config["step"] / config["name"]


def flat_keys(value, prefix=""):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from flat_keys(inner, f"{prefix}/{key}")
    else:
        yield prefix


def evaluation_config(tmp_path: Path) -> dict:
    roots = [str(tmp_path / "repo"), str(tmp_path / "runs")]
    linked = str(CONFIGS / "final" / "linked.yaml")
    return {**load_yaml("final/evaluate.yaml"), "roots": roots, "resamples": 50, "linked": linked}


QUALITY = {"yolov8m_aug": (1, 3), "yolo11m": (4, 1), "fabrimssa_net": (2, 1)}


def all_arms(root: Path, monkeypatch) -> None:
    for arm in ARMS:
        run_arm(arm, root, monkeypatch, *QUALITY.get(arm, (3, 2)))
