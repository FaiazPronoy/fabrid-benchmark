import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from fabrid import final, pilotarm, runio
from fabrid.evaluate import Scorer, bootstrap, clean, draws, paired
from fabrid.finalarm import TEST, VALID, check_names
from fabrid.finalscore import BETTER, STREAM, load_arm, locate
from fabrid.pilotscore import show
from fabrid.reference import sha256_of
from fabrid.yolo import write_csv

MAIN_STEP = "final"
SEED_KEYS = {"seed", "step", "name", "seed_of", "role", "publish"}
STABLE = "stable across seeds"
UNSTABLE = "not stable across seeds"
DESCRIPTIVE = "descriptive only, the seed 0 verdict is not shown"
RULE = (
    "The primary result is called stable across seeds only if the paired difference has the same "
    "sign in all three seeds and the seed 0 verdict of protocol/main.md is better. If the seed 0 "
    "verdict is not shown, the seed repeats are descriptive only. The seed 0 verdict is never "
    "replaced by the seed results."
)


def main_results(config: dict) -> tuple[dict, dict]:
    folder = runio.repo_root() / config["evaluation"]
    paths = [folder / "metrics.json", folder / "comparisons.json"]
    absent = [str(path) for path in paths if not path.is_file()]
    if absent:
        raise SystemExit(f"seed evaluation refused, main evaluation not found: {absent}")
    metrics, comparisons = (json.loads(p.read_text(encoding="utf-8")) for p in paths)
    primary = next(c for c in comparisons["comparisons"] if c["role"] == "primary")
    reference = metrics["reference_baseline"]["arm"]
    if primary["baseline"] != reference or primary["candidate"] != config["candidate"]:
        raise ValueError("the main primary comparison does not match the seed configuration")
    return metrics, primary


def runs(config: dict, reference: str) -> list[dict]:
    listed = []
    for seed in (0, *config["seeds"]):
        for role, arm in (("candidate", config["candidate"]), ("reference", reference)):
            step = MAIN_STEP if seed == 0 else config["step"]
            name = arm if seed == 0 else f"{arm}_seed{seed}"
            listed.append({"seed": seed, "role": role, "arm": arm, "step": step, "name": name})
    return listed


def locate_runs(listed: list[dict], roots) -> None:
    missing = []
    for run in listed:
        run["outputs"], absent = locate(run["step"], run["name"], roots)
        missing += absent
    if missing:
        raise SystemExit(f"seed evaluation refused, stored outputs not found: {', '.join(missing)}")


def run_config(run: dict) -> dict:
    path = run["outputs"]["folder"] / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["config"]


def check_settings(listed: list[dict]) -> None:
    main = {run["arm"]: run_config(run) for run in listed if run["seed"] == 0}
    for run in listed:
        if run["seed"] == 0:
            continue
        found = run_config(run)
        if found["seed"] != run["seed"] or found["seed_of"] != run["arm"]:
            raise ValueError(f"{run['name']}: config is not seed {run['seed']} of {run['arm']}")
        settings = {k: v for k, v in found.items() if k not in SEED_KEYS}
        expected = {k: v for k, v in main[run["arm"]].items() if k not in SEED_KEYS}
        if settings != expected:
            changed = sorted(
                k for k in set(settings) | set(expected) if settings.get(k) != expected.get(k)
            )
            raise ValueError(f"{run['name']}: settings differ from the seed 0 run in {changed}")


def score_run(run: dict, test, config: dict) -> Scorer:
    predictions = json.loads(run["outputs"]["predictions"].read_text(encoding="utf-8"))
    check_names(predictions, test, TEST)
    _, mask, _, _ = pilotarm.score(test, predictions, config)
    print(f"{run['name']}: matched {len(predictions)} predictions on {len(test)} test images")
    return Scorer(mask)


def check_seed_zero(row: dict, metrics: dict, primary: dict) -> None:
    stored = {
        "candidate_ap50": metrics["arms"][primary["candidate"]]["mask_ap50"]["mean"]["value"],
        "reference_ap50": metrics["arms"][primary["baseline"]]["mask_ap50"]["mean"]["value"],
        "difference": primary["mask_ap50"]["mean"]["difference"],
    }
    found = {key: row[key]["value"] if key != "difference" else row[key] for key in stored}
    if found != stored:
        raise ValueError(f"seed 0 scores {found} differ from the main evaluation {stored}")


def stability(differences: list[float], verdict: str) -> str:
    if verdict != BETTER:
        return DESCRIPTIVE
    signs = {int(np.sign(value)) for value in differences}
    return STABLE if len(signs) == 1 and 0 not in signs else UNSTABLE


def summary_text(result: dict) -> str:
    lines = [
        "# Seed repeats",
        "",
        f"Primary comparison of protocol/main.md: {result['candidate']} minus the reference "
        f"baseline {result['reference']}. Seed 0 verdict: {result['seed0_verdict']}.",
        "Intervals are 95% cluster bootstraps over the test groups, on the resamples of "
        "protocol/main.md.",
        "",
        "| seed | candidate test mask AP50 | reference test mask AP50 | difference |",
        "|---|---|---|---|",
    ]
    for row in result["seeds"]:
        first, second = row["candidate_ap50"], row["reference_ap50"]
        lines.append(
            f"| {row['seed']} | {show(first['value'], first['low'], first['high'])} "
            f"| {show(second['value'], second['low'], second['high'])} "
            f"| {show(row['difference'], row['low'], row['high'])} |"
        )
    spread = result["differences"]
    lines += [
        "",
        f"Mean of the three differences: {spread['mean']:.3f}, range {spread['min']:.3f} to "
        f"{spread['max']:.3f}.",
        "",
        f"Result: {result['status']}.",
        "",
        "Rule: " + RULE,
    ]
    return "\n".join(lines) + "\n"


def evaluate(config: dict) -> Path:
    done = runio.repo_root() / "results" / config["step"] / config["name"] / "metrics.json"
    if done.is_file():
        raise SystemExit(f"the seed repeats are already scored at {done}, see protocol/seeds.md")
    metrics, primary = main_results(config)
    reference = primary["baseline"]
    listed = runs(config, reference)
    locate_runs(listed, [Path(root) for root in config["roots"]])
    check_settings(listed)
    root = final.find_root(config["data"])
    items = final.load(root)
    final.report(root, items)
    valid_names = sorted(item.name for item in final.part(items, VALID))
    manifest_sha = sha256_of(root / "manifest.csv")
    for run in listed:
        load_arm(run["name"], run["outputs"], valid_names, manifest_sha)
    test = sorted(final.part(items, TEST), key=lambda item: item.name)
    weights = draws(final.groups_of(test), config["resamples"], config["seed"], STREAM)
    rows = []
    for seed in (0, *config["seeds"]):
        pair = {run["role"]: run for run in listed if run["seed"] == seed}
        scorers = {role: score_run(run, test, config) for role, run in pair.items()}
        table = paired(scorers["reference"], scorers["candidate"], weights)["ap50"]
        row = {
            "seed": seed,
            "candidate_run": pair["candidate"]["name"],
            "reference_run": pair["reference"]["name"],
            "candidate_ap50": bootstrap(scorers["candidate"], weights)[0]["ap50"],
            "reference_ap50": bootstrap(scorers["reference"], weights)[0]["ap50"],
            **{key: table[key] for key in ("difference", "low", "high")},
        }
        if seed == 0:
            check_seed_zero(row, metrics, primary)
        rows.append(row)
    differences = [row["difference"] for row in rows]
    result = {
        "candidate": config["candidate"],
        "reference": reference,
        "seed0_verdict": primary["verdict"],
        "resamples": config["resamples"],
        "seed": config["seed"],
        "seeds": rows,
        "differences": {
            "mean": clean(np.mean(differences)),
            "min": clean(min(differences)),
            "max": clean(max(differences)),
        },
        "status": stability(differences, primary["verdict"]),
        "rule": RULE,
    }
    run_dir = runio.start_run(config["step"], config["name"], config)
    write_csv(
        run_dir / "seeds.csv",
        ["seed", "candidate_run", "reference_run", "candidate_ap50", "candidate_low"]
        + ["candidate_high", "reference_ap50", "reference_low", "reference_high"]
        + ["difference", "low", "high"],
        [
            [row["seed"], row["candidate_run"], row["reference_run"]]
            + [
                row[side][k]
                for side in ("candidate_ap50", "reference_ap50")
                for k in ("value", "low", "high")
            ]
            + [row["difference"], row["low"], row["high"]]
            for row in rows
        ],
    )
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    text = summary_text(result)
    (run_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    config = runio.load_config(parser.parse_args().config)
    run_dir = evaluate(config)
    if config.get("publish", True):
        runio.publish(run_dir)


if __name__ == "__main__":
    main()
