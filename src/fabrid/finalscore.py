import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from fabrid import final, finalmetrics, pilotarm, runio
from fabrid.evaluate import (
    SCORED_FILES,
    Scorer,
    bootstrap,
    draws,
    find_file,
    load_scored,
    paired,
    save_scored,
)
from fabrid.finalarm import TEST, VALID, check_names
from fabrid.labels import CLASSES
from fabrid.pilotscore import KINDS, NOT_SHOWN, class_rows, fabric_rows, show
from fabrid.reference import sha256_of
from fabrid.yolo import write_csv

BETTER = "better"
STREAM = "final"
ENDPOINT = "test mask AP50 averaged over the four classes"
RULE = (
    "A candidate counts as better than its baseline only if the lower end of the paired 95 "
    "percent group-bootstrap interval of its test mask AP50 difference is above 0. Anything else "
    "is reported as not shown."
)
INTERVAL = (
    "Intervals are 95% cluster bootstraps over the test groups of manifest.csv, with the same "
    "resamples for every arm and every paired difference."
)
SENSITIVITY = (
    "Sensitivity analysis: the test part with every linked group of configs/final/linked.yaml "
    "removed, on the same resamples with the removed images given weight 0. It does not "
    "replace the single endpoint or its verdict."
)
NO_LINKS = "configs/final/linked.yaml lists no linked group, so nothing is removed."
REFERENCE = (
    "the baseline arm with the highest valid mask AP50, read from the training jobs' metrics.json "
    "before any test score was computed; the first listed arm wins a tie"
)


def locate(step: str, arm: str, roots) -> tuple[dict, list[str]]:
    metrics = find_file(f"results/{step}/{arm}/metrics.json", roots)
    predictions = find_file(f"{step}/{arm}/test_predictions.json", roots)
    missing = []
    if metrics is None:
        missing.append(f"results/{step}/{arm}/metrics.json")
    else:
        needed = ("config.yaml", *SCORED_FILES, *[f"box/{name}" for name in SCORED_FILES])
        absent = [name for name in needed if not (metrics.parent / name).is_file()]
        missing += [f"results/{step}/{arm}/{name}" for name in absent]
    if predictions is None:
        missing.append(f"{step}/{arm}/test_predictions.json")
    return {"folder": metrics and metrics.parent, "predictions": predictions}, missing


def locate_all(config: dict, roots) -> dict[str, dict]:
    found, missing = {}, []
    for arm in config["arms"]:
        found[arm], absent = locate(config["step"], arm, roots)
        missing += absent
    if missing:
        raise SystemExit(f"evaluation refused, stored outputs not found: {', '.join(missing)}")
    return found


def load_arm(arm: str, outputs: dict, valid_names: list[str], manifest_sha: str) -> dict:
    folder = outputs["folder"]
    stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if stored["arm"] != arm or stored["split"] != VALID:
        raise ValueError(f"{arm}: {folder} holds {stored['split']} scores of {stored['arm']}")
    if stored["manifest_sha256"] != manifest_sha:
        raise ValueError(f"{arm}: trained on a different manifest.csv")
    if stored["test_predictions_sha256"] != sha256_of(outputs["predictions"]):
        raise ValueError(f"{arm}: {outputs['predictions']} is not what its training job wrote")
    for kind, path in zip(KINDS, (folder, folder / "box"), strict=True):
        scored, names = load_scored(path)
        if names != valid_names:
            raise ValueError(f"{arm}: scored images differ from the valid part")
        value, written = pilotarm.point(scored), stored[f"{kind}_ap50"]
        if value != written:
            raise ValueError(f"{arm}: stored scores give {value}, metrics.json says {written}")
    print(f"{arm}: read {folder}")
    return stored


def read_linked(config: dict, test_groups: set[str]) -> list[str]:
    path = runio.repo_root() / config["linked"]
    listed = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(listed, list) or not all(isinstance(g, str) for g in listed):
        raise ValueError(f"{path} must hold a list of test group names")
    if len(set(listed)) != len(listed):
        raise ValueError(f"{path} names a group twice")
    unknown = sorted(set(listed) - test_groups)
    if unknown:
        raise ValueError(f"{path} names groups that are not test groups: {unknown}")
    if not listed:
        return []
    links = runio.repo_root() / config["audit"]
    if not links.is_file():
        raise SystemExit(f"{path} lists linked groups but {links} does not exist")
    with links.open(newline="", encoding="utf-8") as handle:
        above = {row["group"] for row in csv.DictReader(handle) if row["at_or_above_t"] == "True"}
    below = sorted(set(listed) - above)
    if below:
        raise ValueError(f"linked groups whose highest score is below T in {links}: {below}")
    return sorted(listed)


def choose_reference(valid_scores: dict, baselines) -> str:
    absent = [arm for arm in baselines if valid_scores.get(arm) is None]
    if absent:
        raise ValueError(f"no valid mask AP50 for {absent}")
    return max(baselines, key=lambda arm: valid_scores[arm])


def score_test(arm: str, path: Path, test, config: dict) -> dict:
    predictions = json.loads(path.read_text(encoding="utf-8"))
    check_names(predictions, test, TEST)
    names, mask, box, dropped = pilotarm.score(test, predictions, config)
    store = runio.runs_dir(config["step"], config["name"]) / arm
    (store / "box").mkdir(parents=True, exist_ok=True)
    save_scored(store, mask, names)
    save_scored(store / "box", box, names)
    sized = finalmetrics.size_scored(test, predictions, config)
    finalmetrics.check_matching(sized, mask)
    print(f"{arm}: matched {len(predictions)} predictions on {len(names)} test images")
    return {
        "mask": Scorer(mask),
        "box": Scorer(box),
        "dropped": dropped,
        "size": finalmetrics.SizeScorer(sized, config["size_limits"]),
        "top": finalmetrics.top_scores(test, predictions),
    }


def pass_verdict(low) -> str:
    return BETTER if low is not None and low > 0 else NOT_SHOWN


def comparison(entry: dict, scorers: dict, weights) -> dict:
    table = paired(scorers[entry["baseline"]]["mask"], scorers[entry["candidate"]]["mask"], weights)
    mean = {**table["ap50"], "verdict": pass_verdict(table["ap50"]["low"])}
    per_class = {
        name: {k: v for k, v in table[f"ap50/{name}"].items() if k != "verdict"} for name in CLASSES
    }
    return {
        **entry,
        "verdict": mean["verdict"],
        "mask_ap50": {"mean": mean, "per_class": per_class},
    }


def comparison_rows(comparisons: list[dict]) -> list[list]:
    rows = []
    for item in comparisons:
        table = item["mask_ap50"]
        for label, values in (("mean", table["mean"]), *table["per_class"].items()):
            rows.append(
                [item["name"], item["role"], item["candidate"], item["baseline"], label]
                + [values[k] for k in ("baseline", "candidate", "difference", "low", "high")]
                + [values.get("verdict")]
            )
    return rows


def arm_metrics(outputs: dict, stored: dict, scorers: dict, results, by_source) -> dict:
    keys = ("images", "gt_instances", "value", "low", "high")
    return {
        "valid_mask_ap50": stored["mask_ap50"]["mean"],
        "results": str(outputs["folder"]),
        "predictions": str(outputs["predictions"]),
        "predictions_sha256": stored["test_predictions_sha256"],
        "weights_sha256": stored["weights_sha256"],
        "gt_without_pixels": scorers["dropped"],
        **{
            f"{kind}_ap50": {
                "mean": results[kind]["ap50"],
                "per_class": {c: results[kind][f"ap50/{c}"] for c in CLASSES},
            }
            for kind in KINDS
        },
        "mask_ap50_per_source": {
            row[1]: dict(zip(keys, row[2:], strict=True)) for row in by_source
        },
    }


def summary_text(header: dict, metrics: dict, comparisons: list[dict]) -> str:
    reference = header["reference_baseline"]
    lines = [
        "# Main experiment",
        "",
        f"Test part: {header['n_test_images']} images in {header['n_test_groups']} groups. "
        f"Single endpoint: {ENDPOINT}. {INTERVAL}",
        "",
        f"Reference baseline: {reference['arm']} (valid mask AP50 "
        f"{reference['valid_mask_ap50']}), {reference['rule']}.",
        "",
        "| arm | valid mask AP50 | test mask AP50 | test box AP50 | new test images "
        "| old test images |",
        "|---|---|---|---|---|---|",
    ]
    for arm, item in metrics.items():
        estimates = [item["mask_ap50"]["mean"], item["box_ap50"]["mean"]]
        estimates += [item["mask_ap50_per_source"][source] for source in final.SOURCES]
        cells = [show(e["value"], e["low"], e["high"]) for e in estimates]
        lines.append(f"| {arm} | {show(item['valid_mask_ap50'], None, None)} | {cells[0]} ")
        lines[-1] += "".join(f"| {cell} " for cell in cells[1:]) + "|"
    lines += ["", "| role | comparison | test mask AP50 difference | verdict |"]
    lines.append("|---|---|---|---|")
    for item in comparisons:
        mean = item["mask_ap50"]["mean"]
        interval = show(mean["difference"], mean["low"], mean["high"])
        label = f"{item['candidate']} minus {item['baseline']}"
        lines.append(f"| {item['role']} | {label} | {interval} | {item['verdict']} |")
    lines += ["", "Rule: " + RULE]
    return "\n".join(lines) + "\n"


def extra_text(extra: dict) -> str:
    sensitivity = extra["sensitivity"]
    lines = ["", "## Sensitivity analysis", "", SENSITIVITY, ""]
    if not sensitivity["linked_groups"]:
        lines.append(NO_LINKS)
    else:
        lines += [
            f"Removed groups: {', '.join(sensitivity['linked_groups'])} "
            f"({sensitivity['removed_images']} images).",
            "",
            "| arm | test mask AP50 without linked groups |",
            "|---|---|",
        ]
        for arm, item in sensitivity["arms"].items():
            lines.append(f"| {arm} | {show(item['value'], item['low'], item['high'])} |")
        pair = sensitivity["primary"]
        lines += [
            "",
            f"Primary comparison without linked groups, {pair['candidate_arm']} minus "
            f"{pair['baseline_arm']}: {show(pair['difference'], pair['low'], pair['high'])}.",
        ]
    lines += [
        "",
        "## Clean false alarm rate (descriptive)",
        "",
        "Share of clean test images with at least one detection at or above the score.",
        "",
        "| arm | score | clean images | with a detection | rate |",
        "|---|---|---|---|---|",
    ]
    for arm, score, images, flagged, value, low, high in extra["false_alarm"]:
        lines.append(f"| {arm} | {score} | {images} | {flagged} | {show(value, low, high)} |")
    lines += [
        "",
        "## Mask AP50 by object size (descriptive)",
        "",
        "| arm | size | ground truth instances | mask AP50 |",
        "|---|---|---|---|",
    ]
    for arm, bucket, count, value, low, high in extra["size"]:
        lines.append(f"| {arm} | {bucket} | {count} | {show(value, low, high)} |")
    return "\n".join(lines) + "\n"


def write_outputs(config, header, metrics, per_class, per_source, comparisons, extra) -> Path:
    run_dir = runio.start_run(config["step"], config["name"], config)
    write_csv(
        run_dir / "per_class.csv",
        ["arm", "class", "gt", "mask_ap50", "mask_low", "mask_high", "box_ap50", "box_low"]
        + ["box_high"],
        per_class,
    )
    write_csv(
        run_dir / "per_source.csv",
        ["arm", "source", "images", "gt", "mask_ap50", "mask_low", "mask_high"],
        per_source,
    )
    write_csv(
        run_dir / "comparisons.csv",
        ["comparison", "role", "candidate", "baseline", "class", "baseline_value"]
        + ["candidate_value", "difference", "low", "high", "verdict"],
        comparison_rows(comparisons),
    )
    (run_dir / "comparisons.json").write_text(
        json.dumps({**header, "comparisons": comparisons}, indent=2), encoding="utf-8"
    )
    write_csv(
        run_dir / "false_alarm.csv",
        ["arm", "score", "clean_images", "with_detection", "rate", "low", "high"],
        extra["false_alarm"],
    )
    write_csv(
        run_dir / "size.csv",
        ["arm", "size", "gt", "mask_ap50", "mask_low", "mask_high"],
        extra["size"],
    )
    text = summary_text(header, metrics, comparisons) + extra_text(extra)
    (run_dir / "summary.md").write_text(text, encoding="utf-8")
    secondary = {key: extra[key] for key in ("sensitivity", "false_alarm", "size")}
    (run_dir / "metrics.json").write_text(
        json.dumps({**header, "arms": metrics, **secondary}, indent=2), encoding="utf-8"
    )
    print(text)
    print(f"wrote {run_dir}")
    return run_dir


def evaluate(config: dict) -> Path:
    done = runio.repo_root() / "results" / config["step"] / config["name"] / "metrics.json"
    if done.is_file():
        raise SystemExit(f"the test part is already scored at {done}, see protocol/main.md")
    found = locate_all(config, [Path(root) for root in config["roots"]])
    root = final.find_root(config["data"])
    items = final.load(root)
    final.report(root, items)
    linked = read_linked(config, {item.group for item in final.part(items, TEST)})
    print(f"linked test groups for the sensitivity analysis: {linked or 'none'}")
    valid_names = sorted(item.name for item in final.part(items, VALID))
    manifest_sha = sha256_of(root / "manifest.csv")
    stored = {arm: load_arm(arm, found[arm], valid_names, manifest_sha) for arm in config["arms"]}
    valid_scores = {arm: stored[arm]["mask_ap50"]["mean"] for arm in config["arms"]}
    reference = choose_reference(valid_scores, config["baselines"])
    print(f"reference baseline {reference}, valid mask AP50 {valid_scores[reference]}")

    test = sorted(final.part(items, TEST), key=lambda item: item.name)
    groups = final.groups_of(test)
    sources = np.array([item.source for item in test])
    scorers = {
        arm: score_test(arm, found[arm]["predictions"], test, config) for arm in config["arms"]
    }
    weights = draws(groups, config["resamples"], config["seed"], STREAM)
    metrics, per_class, per_source = {}, [], []
    for arm in config["arms"]:
        results = {kind: bootstrap(scorers[arm][kind], weights)[0] for kind in KINDS}
        by_source = fabric_rows(arm, scorers[arm]["mask"], sources, weights)
        metrics[arm] = arm_metrics(found[arm], stored[arm], scorers[arm], results, by_source)
        per_class += class_rows(arm, results, scorers[arm]["mask"].scored.gt_class)
        per_source += by_source
    candidate = config["candidate"]
    primary = {"name": "primary", "role": "primary", "baseline": reference, "candidate": candidate}
    entries = [primary, *({**entry, "role": "secondary"} for entry in config["comparisons"])]
    comparisons = [comparison(entry, scorers, weights) for entry in entries]
    header = {
        "endpoint": ENDPOINT,
        "n_test_images": len(test),
        "n_test_groups": len(set(groups.tolist())),
        "test_images": {s: int((sources == s).sum()) for s in final.SOURCES},
        "test_groups": {s: len(set(groups[sources == s].tolist())) for s in final.SOURCES},
        "resamples": config["resamples"],
        "seed": config["seed"],
        "interval": INTERVAL,
        "rule": RULE,
        "reference_baseline": {
            "arm": reference,
            "valid_mask_ap50": valid_scores[reference],
            "valid_mask_ap50_of_baselines": {arm: valid_scores[arm] for arm in config["baselines"]},
            "rule": REFERENCE,
        },
    }
    extra = secondary(config, test, scorers, weights, linked, comparisons[0])
    return write_outputs(config, header, metrics, per_class, per_source, comparisons, extra)


def secondary(config: dict, test, scorers: dict, weights, linked: list[str], primary) -> dict:
    groups = final.groups_of(test)
    keep = (~np.isin(groups, linked)).astype(float)
    clean_images = np.array([not item.polygons for item in test])
    sensitivity = {"label": SENSITIVITY, "linked_groups": linked}
    sensitivity["removed_images"] = int((keep == 0).sum())
    if linked:
        sensitivity["arms"] = {
            arm: finalmetrics.restricted(scorers[arm]["mask"], keep, weights)
            for arm in config["arms"]
        }
        pair = finalmetrics.restricted_pair(
            scorers[primary["baseline"]]["mask"],
            scorers[primary["candidate"]]["mask"],
            keep,
            weights,
        )
        sensitivity["primary"] = {
            "candidate_arm": primary["candidate"],
            "baseline_arm": primary["baseline"],
            **pair,
        }
    else:
        sensitivity["note"] = NO_LINKS
    false_alarm, size = [], []
    for arm in config["arms"]:
        false_alarm += finalmetrics.false_alarm_rows(
            arm, scorers[arm]["top"], clean_images, config["false_alarm_scores"], weights
        )
        size += finalmetrics.size_rows(arm, scorers[arm]["size"], len(test), weights)
    return {"sensitivity": sensitivity, "false_alarm": false_alarm, "size": size}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    config = runio.load_config(parser.parse_args().config)
    run_dir = evaluate(config)
    if config.get("publish", True):
        runio.publish(run_dir)


if __name__ == "__main__":
    main()
