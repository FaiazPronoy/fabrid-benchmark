import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from conftest import write_image
from fabrid import evaluate, final, finalarm, finalscore, labels, pilotarm, sessions
from fabrid.labels import CLASSES

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NAMES = ["hole", "missing yarn", "needle mark", "stain"]
ARMS = ("yolov8m", "yolov8m_aug", "yolo11m", "maskrcnn_r50", "maskrcnn_r50_aug", "fabrimssa_net")
SIZES = {"train": 12, "valid": 12, "test": 18}
SCORING = {"iou": 0.5, "tolerance_px": 2, "cldice_tol_px": 1}
SHAPES = ("0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4", "0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9")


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


def make_root(base: Path) -> Path:
    root = base / "fabrid-final" / "FabriD_final" / "FabriD_final"
    rows, index = [], 0
    for split, size in SIZES.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for position in range(size):
            source = "new" if position % 2 else "old"
            name = f"{source}-{index}-Custom-_JPG.rf.{index:04x}.jpg"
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


@pytest.fixture
def root(tmp_path, monkeypatch):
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


def test_class_names_map_to_repository_order(root):
    assert pilotarm.class_lookup(NAMES) == {0: 1, 1: 2, 2: 0, 3: 3}
    items = final.load(root)
    raw = {item.name: int(item.polygons[0][0]) for item in items if item.polygons}
    for split, name in ((i.split, i.name) for i in items if i.polygons):
        text = (root / split / "labels" / f"{Path(name).stem}.txt").read_text(encoding="utf-8")
        assert CLASSES[raw[name]] == NAMES[int(text.split()[0])]
    data = {"names": ["hole", "missing yarn", "needle mark", "crease"]}
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown class"):
        final.load(root)


def test_expected_counts_are_the_published_ones():
    assert final.EXPECTED["splits"] == {"train": 2114, "valid": 474, "test": 493}
    assert final.EXPECTED["sources"] == {"new": 993, "old": 2088}
    assert final.EXPECTED["clean"] == 700


def test_root_is_found_by_its_manifest(root, tmp_path):
    assert final.find_root("fabrid-final") == root
    twin = tmp_path / "input" / "fabrid-final" / "other"
    twin.mkdir()
    (twin / "manifest.csv").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="found 2"):
        final.find_root("fabrid-final")


def test_loader_fails_on_a_wrong_count(root):
    rows = read_rows(root)
    gone = rows.pop()
    (root / gone["split"] / "images" / gone["image"]).unlink()
    (root / gone["split"] / "labels" / f"{Path(gone['image']).stem}.txt").unlink()
    write_manifest(root, rows)
    with pytest.raises(ValueError, match="differ from the expected"):
        final.load(root)


def test_loader_fails_on_a_wrong_clean_count(root):
    wrong = {**final.EXPECTED, "clean": final.EXPECTED["clean"] + 1}
    with pytest.raises(ValueError, match="differ from the expected"):
        final.load(root, wrong)


def test_loader_fails_on_folder_and_manifest_mismatch(root):
    row = read_rows(root)[0]
    move(root, row, "valid")
    with pytest.raises(ValueError, match="folder and manifest split differ"):
        final.load(root)


def test_loader_fails_on_a_group_crossing_splits(root):
    rows = read_rows(root)
    rows[-1]["group"] = rows[0]["group"]
    write_manifest(root, rows)
    with pytest.raises(ValueError, match="spans train and test"):
        final.load(root)


def test_loader_fails_on_a_repeated_image_name(root):
    rows = read_rows(root)
    write_manifest(root, [*rows, rows[0]])
    with pytest.raises(ValueError, match="repeats"):
        final.load(root)
    write_manifest(root, rows)
    row = rows[0]
    write_image(root / "test" / "images" / row["image"], 1)
    label = root / "test" / "labels" / f"{Path(row['image']).stem}.txt"
    label.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="repeats across folders"):
        final.load(root)


def test_loader_fails_on_a_missing_or_invalid_label(root):
    row = read_rows(root)[0]
    label = root / row["split"] / "labels" / f"{Path(row['image']).stem}.txt"
    label.write_text("0 0.1 0.1 0.2 0.2\n" + label.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="not valid"):
        final.load(root)
    label.unlink()
    with pytest.raises(ValueError, match="images and label files differ"):
        final.load(root)


def test_loader_never_reads_time_stamps_or_sessions(root, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("file names must not be parsed")

    monkeypatch.setattr(labels, "parse_timestamp", refuse)
    monkeypatch.setattr(sessions, "assign_sessions", refuse)
    items = final.load(root)
    listed = {row["image"]: row["group"] for row in read_rows(root)}
    assert {item.name: item.group for item in items} == listed


def test_training_view_holds_train_and_valid_only(root, tmp_path):
    items = final.load(root)
    data_yaml = final.training_view(items, tmp_path / "view")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert Path(data["path"]).is_absolute() and "test" not in data
    assert data["names"] == dict(enumerate(CLASSES))
    held = {p.name for part in ("train", "val") for p in (tmp_path / "view" / part).rglob("*.jpg")}
    assert held == {i.name for i in items if i.split != "test"}
    assert not (tmp_path / "view" / "test").exists()
    for item in items:
        if item.split == "valid":
            text = (tmp_path / "view" / "val" / "labels" / f"{Path(item.name).stem}.txt").read_text(
                encoding="utf-8"
            )
            assert [int(t.split()[0]) for t in text.splitlines()] == [c for c, _ in item.polygons]


def test_bootstrap_draws_groups_and_not_images(root):
    test = final.part(final.load(root), "test")
    groups = final.groups_of(test)
    weights = np.array(evaluate.draws(groups, 500, 0, finalscore.STREAM))
    for group in set(groups.tolist()):
        members = weights[:, groups == group]
        assert (members == members[:, :1]).all()
    first = [int(np.flatnonzero(groups == g)[0]) for g in sorted(set(groups.tolist()))]
    assert (weights[:, first].sum(axis=1) == len(first)).all()
    by_image = np.array(evaluate.draws(np.arange(len(test)), 500, 0, finalscore.STREAM))
    pair = np.flatnonzero(groups == groups[0])[:2]
    assert (by_image[:, pair[0]] != by_image[:, pair[1]]).any()


def guesses(items, keep: int, count: int | None = None) -> list[dict]:
    found = []
    for position, item in enumerate(items):
        if position % keep:
            continue
        instances, _ = evaluate.ground_truth(item, 32, 32)
        for instance in instances[:count]:
            top, bottom, left, right = instance.box
            box = (left, top, right, bottom)
            found.append(pilotarm.entry(item.name, instance.class_id, 0.9, box, instance.mask))
    return found


def arm_config(arm: str) -> dict:
    return {"step": "final", "name": arm, "trainer": "yolo", "data": "fabrid-final"} | {
        "model": arm,
        "seed": 0,
        "hours_limit": 1,
        "publish": False,
        **SCORING,
    }


def run_arm(arm: str, root: Path, monkeypatch, valid_keep: int, test_keep: int) -> Path:
    items = {item.name: item for item in final.load(root)}

    def predict(images):
        assert all(image.polygons == [] for image in images)
        full = [items[image.name] for image in images]
        return guesses(full, valid_keep if full[0].split == "valid" else test_keep)

    def trainer(config, given, deadline, run_dir):
        weights = root.parent / f"{arm}.weights"
        weights.write_bytes(arm.encode())
        return finalarm.Trained(weights, predict, {"best_epoch": 3})

    monkeypatch.setitem(finalarm.TRAINERS, "yolo", trainer)
    finalarm.run(arm_config(arm))
    return Path(finalarm.runio.repo_root()) / "results" / "final" / arm


def flat_keys(value, prefix=""):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from flat_keys(inner, f"{prefix}/{key}")
    else:
        yield prefix


def test_training_job_scores_valid_only(root, monkeypatch, capsys):
    scored = []
    original = pilotarm.score

    def spy(items, predictions, config):
        scored.append({item.split for item in items})
        return original(items, predictions, config)

    monkeypatch.setattr(pilotarm, "score", spy)
    folder = run_arm("yolov8m", root, monkeypatch, 2, 1)
    assert scored == [{"valid"}]
    stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert stored["split"] == "valid"
    naming_test = [key for key in flat_keys(stored) if "test" in key]
    assert naming_test == ["/test_predictions_sha256"]
    assert 0 < stored["mask_ap50"]["mean"] < 1
    items = final.load(root)
    valid_names = sorted(i.name for i in items if i.split == "valid")
    test_names = {i.name for i in items if i.split == "test"}
    for path in (folder, folder / "box"):
        assert evaluate.load_scored(path)[1] == valid_names
    for path in folder.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not any(name in text for name in test_names), path
    runs = finalarm.runio.runs_dir("final", "yolov8m")
    raw = json.loads((runs / "test_predictions.json").read_text(encoding="utf-8"))
    assert {entry["file_name"] for entry in raw} <= test_names
    assert (folder / "config.yaml").is_file()
    printed = capsys.readouterr().out
    assert "test mask" not in printed and "test box" not in printed
    assert sum("AP50" in line for line in printed.splitlines()) == 1


def test_training_job_refuses_predictions_outside_its_part(root):
    items = final.load(root)
    valid = final.part(items, "valid")
    with pytest.raises(AssertionError, match="outside the test part"):
        finalarm.check_names(guesses(valid, 1), final.part(items, "test"), "test")


def test_paused_arm_writes_no_metrics(root, monkeypatch):
    monkeypatch.setitem(finalarm.TRAINERS, "yolo", lambda *args: None)
    finalarm.run(arm_config("yolo11m"))
    folder = finalarm.runio.repo_root() / "results" / "final" / "yolo11m"
    assert (folder / "config.yaml").is_file()
    assert not (folder / "metrics.json").exists()


def test_detections_take_the_name_of_their_image(root):
    items = final.part(final.load(root), "test")
    found = finalarm.named([{"image_id": 2, "category_id": 1, "score": 0.5}], items)
    assert found == [{"file_name": items[1].name, "category_id": 1, "score": 0.5}]


@pytest.mark.parametrize("trainer", ["maskrcnn", "augment"])
def test_torch_arms_train_on_train_and_valid_only(root, monkeypatch, trainer):
    items = final.load(root)
    parts = {item.name: item.split for item in items}
    seen = {}

    def train(config, name, train_records, val_records, deadline, run_dir, *rest):
        seen["train"] = {parts[record.name] for record in train_records}
        seen["val"] = {parts[record.name] for record in val_records}
        seen["transform"] = rest[2]
        row = {"epoch": 4, "loss": 0.5, "mask_AP50": 0.2}
        return seen.get("status", "finished"), {
            "best": {"epoch": 2, "mask_AP50": 0.3},
            "history": [row] * 4,
        }

    monkeypatch.setattr(finalarm.maskrcnn, "train", train)
    monkeypatch.setattr(finalarm, "torch_predictor", lambda *args: "predictor")
    name = "maskrcnn_r50_aug" if trainer == "augment" else "maskrcnn_r50"
    config = load_yaml(f"final/{name}.yaml")
    assert config["trainer"] == trainer
    trained = finalarm.TRAINERS[trainer](config, items, None, root)
    assert seen["train"] == {"train"} and seen["val"] == {"valid"}
    assert (seen["transform"] is not None) == (trainer == "augment")
    assert trained.weights.parts[-4:] == ("final", name, "checkpoints", "best.pth")
    assert trained.extra["best_epoch"] == 2 and trained.extra["epochs_run"] == 4
    assert ("remedies" in trained.extra) == (trainer == "augment")
    assert not [key for key in flat_keys(trained.extra) if "test" in key]
    seen["status"] = "paused"
    assert finalarm.TRAINERS[trainer](config, items, None, root) is None


def test_yolo_arm_uses_the_shared_inference_settings(root, monkeypatch):
    items = final.load(root)
    built = {}

    def trained_weights(config, deadline, run_dir, data_yaml):
        built["data"] = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        return root / "best.pt", {"best_epoch": 7, "epochs_run": 9}

    def predict(weights, photos, settings, device):
        return [weights, photos, settings, device]

    monkeypatch.setattr(pilotarm, "trained_weights", trained_weights)
    monkeypatch.setattr(pilotarm, "predict", predict)
    config = load_yaml("final/yolov8m_aug.yaml")
    trained = finalarm.yolo_arm(config, items, None, root)
    assert "test" not in built["data"]
    assert trained.predict([]) == [root / "best.pt", [], config["predict"], 0]
    assert trained.extra["best_epoch"] == 7


def test_prediction_limits_are_set_on_the_model():
    heads = SimpleNamespace(score_thresh=0.05, detections_per_img=300, nms_thresh=0.5)
    settings = {"box_score_thresh": 0.001, "box_detections_per_img": 100}
    finalarm.limit_detections(SimpleNamespace(roi_heads=heads), settings)
    assert vars(heads) == {"score_thresh": 0.001, "detections_per_img": 100, "nms_thresh": 0.5}


@pytest.mark.parametrize("arm", ["maskrcnn_r50", "fabrimssa_net"])
def test_built_models_take_the_prediction_limits(arm):
    torchvision = pytest.importorskip("torchvision")
    pytest.importorskip("torch")
    from fabrid import hybrid

    config = load_yaml(f"final/{arm}.yaml")
    if arm == "fabrimssa_net":
        model = hybrid.build_hybrid(config, pretrained=False)
    else:
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=len(CLASSES) + 1
        )
    assert model.roi_heads.score_thresh == 0.05
    finalarm.limit_detections(model, config["predict"])
    assert model.roi_heads.score_thresh == 0.001
    assert model.roi_heads.detections_per_img == 100


def test_training_keeps_the_default_score_threshold():
    for module in ("maskrcnn", "hybrid"):
        text = (CONFIGS.parent / "src" / "fabrid" / f"{module}.py").read_text(encoding="utf-8")
        assert "score_thresh" not in text and "detections_per_img" not in text


def test_all_arms_share_the_score_floor_and_the_cap():
    found = set()
    for arm in ARMS:
        config = load_yaml(f"final/{arm}.yaml")
        yolo = config["trainer"] == "yolo"
        keys = ("conf", "max_det") if yolo else ("box_score_thresh", "box_detections_per_img")
        found.add(tuple(config["predict"][key] for key in keys))
    assert found == {(0.001, 100)}


def test_torch_predictor_names_every_image(root, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    torch.save(torch.nn.Linear(1, 1).state_dict(), tmp_path / "best.pth")

    def builder(config):
        model = torch.nn.Linear(1, 1)
        model.roi_heads = SimpleNamespace(score_thresh=0.05, detections_per_img=100)
        return model

    def predict(model, loader, device, amp, threshold):
        assert model.roi_heads.score_thresh == 0.001
        return [
            {"image_id": index + 1, "category_id": 1, "score": 0.5, "bbox": [0, 0, 1, 1]}
            for _, _, indices in loader
            for index in indices
        ]

    monkeypatch.setattr(finalarm.maskrcnn, "predict", predict)
    config = {**load_yaml("final/maskrcnn_r50.yaml"), "workers": 0}
    predictor = finalarm.torch_predictor(config, tmp_path / "best.pth", builder, None)
    items = final.unlabelled(final.part(final.load(root), "test"))
    assert [entry["file_name"] for entry in predictor(items)] == [item.name for item in items]


def test_reference_comes_from_valid_scores():
    baselines = ["a", "b", "c"]
    scores = {"a": 0.2, "b": 0.4, "c": 0.4, "candidate": 0.9}
    assert finalscore.choose_reference(scores, baselines) == "b"
    with pytest.raises(ValueError, match="no valid mask AP50"):
        finalscore.choose_reference({"a": 0.2, "b": 0.1}, baselines)


def evaluation_config(tmp_path: Path) -> dict:
    roots = [str(tmp_path / "repo"), str(tmp_path / "runs")]
    return {**load_yaml("final/evaluate.yaml"), "roots": roots, "resamples": 50}


def all_arms(root: Path, monkeypatch) -> None:
    quality = {"yolov8m_aug": (1, 3), "yolo11m": (4, 1), "fabrimssa_net": (2, 1)}
    for arm in ARMS:
        run_arm(arm, root, monkeypatch, *quality.get(arm, (3, 2)))


def test_evaluation_refuses_a_missing_arm(root, tmp_path, monkeypatch):
    config = evaluation_config(tmp_path)
    all_arms(root, monkeypatch)

    def refuse(*args, **kwargs):
        raise AssertionError("the test part must not be scored")

    monkeypatch.setattr(finalscore, "score_test", refuse)
    predictions = tmp_path / "runs" / "final" / "maskrcnn_r50" / "test_predictions.json"
    kept = predictions.read_bytes()
    predictions.unlink()
    with pytest.raises(SystemExit, match="final/maskrcnn_r50/test_predictions.json"):
        finalscore.evaluate(config)
    predictions.write_bytes(kept + b" ")
    with pytest.raises(ValueError, match="is not what its training job wrote"):
        finalscore.evaluate(config)
    predictions.write_bytes(kept)
    (tmp_path / "repo" / "results" / "final" / "yolo11m" / "metrics.json").unlink()
    with pytest.raises(SystemExit, match="results/final/yolo11m/metrics.json"):
        finalscore.evaluate(config)
    assert not (tmp_path / "repo" / "results" / "final" / "evaluation").exists()


def test_predictions_can_come_from_a_shared_dataset(root, tmp_path, monkeypatch):
    config = evaluation_config(tmp_path)
    all_arms(root, monkeypatch)
    shared = tmp_path / "input" / "datasets" / "owner" / "fabrid-final-preds" / "final"
    for arm in ARMS:
        (shared / arm).mkdir(parents=True)
        source = tmp_path / "runs" / "final" / arm / "test_predictions.json"
        source.rename(shared / arm / "test_predictions.json")
    config["roots"] = [str(tmp_path / "repo"), str(tmp_path / "input")]
    found = finalscore.locate_all(config, [Path(path) for path in config["roots"]])
    assert {outputs["predictions"].parents[1] for outputs in found.values()} == {shared}
    assert final.find_root("fabrid-final") == root
    assert (finalscore.evaluate(config) / "metrics.json").is_file()


def test_evaluation_scores_the_test_once(root, tmp_path, monkeypatch):
    config = evaluation_config(tmp_path)
    all_arms(root, monkeypatch)
    order = []
    choose, score = finalscore.choose_reference, finalscore.score_test

    def spy_choose(*args):
        order.append("reference")
        return choose(*args)

    def spy_score(*args):
        order.append("test")
        return score(*args)

    monkeypatch.setattr(finalscore, "choose_reference", spy_choose)
    monkeypatch.setattr(finalscore, "score_test", spy_score)
    run_dir = finalscore.evaluate(config)
    assert order == ["reference", *["test"] * len(ARMS)]
    written = {path.name for path in run_dir.iterdir()}
    assert written == {
        "config.yaml",
        "metrics.json",
        "per_class.csv",
        "per_source.csv",
        "comparisons.csv",
        "comparisons.json",
        "summary.md",
    }
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    reference = metrics["reference_baseline"]
    assert reference["arm"] == "yolov8m_aug" and reference["valid_mask_ap50"] == 1.0
    tests = {arm: metrics["arms"][arm]["mask_ap50"]["mean"]["value"] for arm in ARMS}
    assert tests["yolo11m"] == 1.0 and tests["yolov8m_aug"] < tests["yolov8m"]
    comparisons = json.loads((run_dir / "comparisons.json").read_text(encoding="utf-8"))
    pairs = [(c["role"], c["candidate"], c["baseline"]) for c in comparisons["comparisons"]]
    assert pairs == [
        ("primary", "fabrimssa_net", "yolov8m_aug"),
        ("secondary", "yolov8m_aug", "yolov8m"),
        ("secondary", "maskrcnn_r50_aug", "maskrcnn_r50"),
        ("secondary", "yolo11m", "yolov8m"),
    ]
    primary = comparisons["comparisons"][0]["mask_ap50"]["mean"]
    assert primary["difference"] == pytest.approx(
        tests["fabrimssa_net"] - tests["yolov8m_aug"], abs=1e-5
    )
    same = comparisons["comparisons"][2]
    assert same["mask_ap50"]["mean"]["difference"] == 0.0
    assert same["verdict"] == finalscore.NOT_SHOWN
    with (run_dir / "per_source.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * len(ARMS)
    assert {(row["source"], row["images"]) for row in rows} == {("new", "9"), ("old", "9")}
    with pytest.raises(SystemExit, match="already scored"):
        finalscore.evaluate(config)


def test_pass_rule_needs_lower_end_above_zero():
    assert finalscore.pass_verdict(0.01) == finalscore.BETTER
    for low in (0.0, -0.2, None):
        assert finalscore.pass_verdict(low) == finalscore.NOT_SHOWN


def test_final_configs_keep_the_base_settings():
    replaced = {"step", "arm", "arms", "tag", "gap_seconds", "publish"}
    pilot = load_yaml("pilot/merged.yaml")
    for arm in ARMS:
        config = load_yaml(f"final/{arm}.yaml")
        base = load_yaml(Path(config["base"]).name)
        settings = {key: value for key, value in base.items() if key not in replaced}
        assert {key: config[key] for key in settings} == settings
        added = set(config) - set(settings)
        expected_keys = {"step", "name", "trainer", "base", "data", "publish", *SCORING}
        assert added == expected_keys | {"predict"}
        assert config["name"] == arm and config["seed"] == 0 and config["step"] == "final"
        assert config["trainer"] in finalarm.TRAINERS
        assert {key: config[key] for key in SCORING} == SCORING
        limits = {"box_score_thresh": 0.001, "box_detections_per_img": 100}
        shared = pilot["predict"] if config["trainer"] == "yolo" else limits
        assert config["predict"] == shared
    evaluation = load_yaml("final/evaluate.yaml")
    assert evaluation["arms"] == list(ARMS) and evaluation["baselines"] == list(ARMS[:-1])
    assert evaluation["candidate"] == ARMS[-1]
    assert evaluation["resamples"] == 2000 and evaluation["seed"] == 0
