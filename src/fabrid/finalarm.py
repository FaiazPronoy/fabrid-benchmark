import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from fabrid import augment, final, maskrcnn, pilotarm, runio
from fabrid.evaluate import save_scored
from fabrid.labels import CLASSES
from fabrid.reference import sha256_of
from fabrid.yolo import Deadline, train_overrides

VALID = "valid"
TEST = "test"


@dataclass
class Trained:
    weights: Path
    predict: Callable
    extra: dict


def yolo_arm(config: dict, items, deadline: Deadline, run_dir: Path) -> Trained | None:
    train_overrides(config)
    data_yaml = final.training_view(items, final.views_dir() / config["name"])
    found = pilotarm.trained_weights(config, deadline, run_dir, data_yaml)
    if found is None:
        return None
    weights, extra = found
    predict = partial(
        pilotarm.predict, weights, settings=config["predict"], device=config["device"]
    )
    rule = "Ultralytics best.pt, first epoch with the highest fitness on the valid part"
    return Trained(weights, predict, {"selection": rule, **extra})


def named(detections: list[dict], items) -> list[dict]:
    return [
        {
            "file_name": items[detection["image_id"] - 1].name,
            **{k: v for k, v in detection.items() if k != "image_id"},
        }
        for detection in detections
    ]


def limit_detections(model, settings: dict) -> None:
    model.roi_heads.score_thresh = settings["box_score_thresh"]
    model.roi_heads.detections_per_img = settings["box_detections_per_img"]


def torch_predictor(config: dict, weights: Path, builder, prepare) -> Callable:
    import torch
    from torch.utils.data import DataLoader

    cuda = torch.cuda.is_available()
    device = torch.device(config["device"] if cuda else "cpu")
    amp = bool(config["amp"]) and device.type == "cuda"
    model = builder(config)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    limit_detections(model, config["predict"])
    model.to(device)

    def predict(items) -> list[dict]:
        loader = DataLoader(
            maskrcnn.Samples(items, prepare=prepare),
            batch_size=config["batch"],
            collate_fn=maskrcnn.collate,
            num_workers=config["workers"],
            pin_memory=cuda,
        )
        found = maskrcnn.predict(model, loader, device, amp, config["mask_threshold"])
        return named(found, items)

    return predict


def torch_settings(config: dict, items, train_records):
    if config["trainer"] == "maskrcnn":
        return maskrcnn.build_model, None, None, {}
    if config["trainer"] == "augment":
        transform = augment.build_transform(
            config,
            train_records,
            final.training_mapping(items),
            final.split_mapping(items),
            {item.name: item.group for item in items},
        )
        extra = partial(augment.last_epoch, remedies=config["remedies"])
        return maskrcnn.build_model, None, transform, extra
    from fabrid import hybrid

    unknown = set(config["components"]) ^ set(hybrid.COMPONENTS)
    if unknown:
        raise ValueError(f"components must be exactly {hybrid.COMPONENTS}, got {sorted(unknown)}")
    extra = {
        "components": config["components"],
        "parameters": hybrid.parameter_counts(hybrid.build_hybrid(config, pretrained=False)),
    }
    return hybrid.build_hybrid, hybrid.preparer(config), None, extra


def torch_arm(config: dict, items, deadline: Deadline, run_dir: Path) -> Trained | None:
    name = config["name"]
    train_records, val_records = maskrcnn.split_records(
        items, final.training_mapping(items), final.split_mapping(items)
    )
    builder, prepare, transform, extra = torch_settings(config, items, train_records)
    instances = {
        "train": maskrcnn.instance_counts(train_records),
        VALID: maskrcnn.instance_counts(val_records),
    }
    status, state = maskrcnn.train(
        config, name, train_records, val_records, deadline, run_dir, builder, prepare, transform
    )
    if status == "paused":
        return None
    weights = runio.runs_dir(config["step"], name) / "checkpoints" / "best.pth"
    summary = {
        "selection": "first epoch with the highest pycocotools mask AP50 on the valid part",
        "best_epoch": state["best"]["epoch"],
        "epochs_run": len(state["history"]),
        "selection_value": state["best"]["mask_AP50"],
        "instances": instances,
        **(extra(state) if callable(extra) else extra),
    }
    return Trained(weights, torch_predictor(config, weights, builder, prepare), summary)


TRAINERS = {"yolo": yolo_arm, "maskrcnn": torch_arm, "augment": torch_arm, "hybrid": torch_arm}


def check_names(predictions: list[dict], items, split: str) -> None:
    listed = {item.name for item in items}
    outside = sorted({prediction["file_name"] for prediction in predictions} - listed)
    if outside:
        raise AssertionError(f"predictions for images outside the {split} part: {outside[:5]}")


def predict_part(config: dict, items, split: str, trained: Trained) -> tuple[list[dict], Path]:
    images = final.part(items, split)
    print(f"{config['name']}: predicting {len(images)} {split} images with {trained.weights}")
    predictions = trained.predict(final.unlabelled(images))
    check_names(predictions, images, split)
    path = runio.runs_dir(config["step"], config["name"]) / f"{split}_predictions.json"
    path.write_text(json.dumps(predictions), encoding="utf-8")
    return predictions, path


def finish(config: dict, items, manifest_sha: str, trained: Trained, run_dir: Path) -> dict:
    predictions, _ = predict_part(config, items, VALID, trained)
    _, test_path = predict_part(config, items, TEST, trained)
    names, mask, box, dropped = pilotarm.score(final.part(items, VALID), predictions, config)
    save_scored(run_dir, mask, names)
    (run_dir / "box").mkdir(exist_ok=True)
    save_scored(run_dir / "box", box, names)
    summary = {
        "arm": config["name"],
        "model": config["model"],
        "seed": config["seed"],
        "split": VALID,
        "manifest_sha256": manifest_sha,
        "weights": str(trained.weights),
        "weights_sha256": sha256_of(trained.weights),
        **trained.extra,
        "n_train_images": len(final.part(items, "train")),
        "n_valid_images": len(names),
        "n_valid_predictions": len(predictions),
        "gt_instances": {c: int((mask.gt_class == i).sum()) for i, c in enumerate(CLASSES)},
        "gt_without_pixels": dropped,
        "mask_ap50": pilotarm.point(mask),
        "box_ap50": pilotarm.point(box),
        "test_predictions_sha256": sha256_of(test_path),
        "note": "every score here is of the valid part; test predictions are stored, not scored",
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run(config: dict) -> None:
    name = config["name"]
    done = runio.repo_root() / "results" / config["step"] / name / "metrics.json"
    if done.is_file():
        print(f"{name}: already complete at {done}, skipping")
        return
    deadline = Deadline(config["hours_limit"])
    root = final.find_root(config["data"])
    items = final.load(root)
    final.report(root, items)
    run_dir = runio.start_run(config["step"], name, config)
    trained = TRAINERS[config["trainer"]](config, items, deadline, run_dir)
    if trained is None:
        print(f"{name}: paused, checkpoint in {runio.runs_dir(config['step'], name)}")
        return
    summary = finish(config, items, sha256_of(root / "manifest.csv"), trained, run_dir)
    print(f"{name}: valid mask AP50 {summary['mask_ap50']['mean']}, wrote {run_dir}")
    if config.get("publish", True):
        runio.publish(run_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    run(runio.load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
