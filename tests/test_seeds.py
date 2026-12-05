import json
from pathlib import Path

import pytest
import yaml

from fabrid import finalscore, runio, seeds, seedscore
from finaldata import CONFIGS, SCORING, all_arms, arm_config, evaluation_config, prepare, run_arm

SEED_CONFIGS = sorted((CONFIGS / "final" / "seeds").glob("*.yaml"))


@pytest.fixture
def root(tmp_path, monkeypatch):
    return prepare(tmp_path, monkeypatch)


def seed_config(tmp_path: Path, role: str, seed: int) -> dict:
    config = yaml.safe_load((CONFIGS / "final" / "seeds" / f"{role}_{seed}.yaml").read_text())
    return {**config, "configs": str(tmp_path / "configs"), "publish": False}


def write_arm_configs(tmp_path: Path) -> None:
    folder = tmp_path / "configs"
    folder.mkdir(exist_ok=True)
    for arm in ("yolov8m_aug", "fabrimssa_net"):
        text = yaml.safe_dump(arm_config(arm))
        (folder / f"{arm}.yaml").write_text(text, encoding="utf-8")


def run_seed(root: Path, tmp_path: Path, monkeypatch, role: str, seed: int) -> Path:
    resolved = seeds.arm_config(seed_config(tmp_path, role, seed))
    keep = (3, 1 + seed) if role == "candidate" else (1, 2 + seed)
    return run_arm(resolved["seed_of"], root, monkeypatch, *keep, config=resolved)


def seeds_evaluation_config(tmp_path: Path) -> dict:
    config = yaml.safe_load((CONFIGS / "final" / "seeds_evaluate.yaml").read_text())
    roots = [str(tmp_path / "repo"), str(tmp_path / "runs")]
    return {**config, "roots": roots, "resamples": 50, "publish": False}


def main_evaluation(root: Path, tmp_path: Path, monkeypatch) -> None:
    all_arms(root, monkeypatch)
    finalscore.evaluate(evaluation_config(tmp_path))
    write_arm_configs(tmp_path)


def test_seed_configs_differ_only_in_role_and_seed():
    assert [path.stem for path in SEED_CONFIGS] == [
        "candidate_1",
        "candidate_2",
        "reference_1",
        "reference_2",
    ]
    for path in SEED_CONFIGS:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        role, seed = path.stem.split("_")
        assert (config["role"], config["seed"]) == (role, int(seed))
        assert config["step"] == "final/seeds" and config["candidate"] == "fabrimssa_net"
        assert config["evaluation"] == "results/final/evaluation/metrics.json"
    evaluation = yaml.safe_load((CONFIGS / "final" / "seeds_evaluate.yaml").read_text())
    main = yaml.safe_load((CONFIGS / "final" / "evaluate.yaml").read_text())
    for key in ("resamples", "seed", *SCORING):
        assert evaluation[key] == main[key]
    assert evaluation["seeds"] == [1, 2]


@pytest.mark.parametrize("path", SEED_CONFIGS, ids=lambda path: path.stem)
def test_seed_jobs_refuse_to_start_without_the_main_evaluation(path, root, monkeypatch):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    started = []
    monkeypatch.setattr(seeds.finalarm, "run", started.append)
    monkeypatch.setattr("sys.argv", ["seeds", "--config", str(path)])
    with pytest.raises(SystemExit, match="only after the main evaluation"):
        seeds.main()
    with pytest.raises(SystemExit, match="only after the main evaluation"):
        seeds.arm_config(config)
    assert started == []


def test_seed_job_reads_the_reference_and_changes_only_the_seed(root, tmp_path, monkeypatch):
    main_evaluation(root, tmp_path, monkeypatch)
    for role, arm in (("reference", "yolov8m_aug"), ("candidate", "fabrimssa_net")):
        resolved = seeds.arm_config(seed_config(tmp_path, role, 2))
        base = arm_config(arm)
        assert resolved["name"] == f"{arm}_seed2" and resolved["seed_of"] == arm
        assert resolved["step"] == "final/seeds" and resolved["seed"] == 2
        changed = {k for k in resolved if resolved[k] != base.get(k)}
        assert changed == {"name", "step", "seed", "seed_of", "role"}
    with pytest.raises(ValueError, match="seed 0"):
        seeds.arm_config({**seed_config(tmp_path, "candidate", 1), "seed": 0})
    folder = run_seed(root, tmp_path, monkeypatch, "candidate", 1)
    assert folder == tmp_path / "repo" / "results" / "final" / "seeds" / "fabrimssa_net_seed1"
    stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert stored["split"] == "valid" and stored["seed"] == 1
    predictions = runio.runs_dir("final/seeds", "fabrimssa_net_seed1") / "test_predictions.json"
    assert predictions.is_file()


def test_seeds_evaluation_refuses_a_missing_run(root, tmp_path, monkeypatch):
    config = seeds_evaluation_config(tmp_path)
    with pytest.raises(SystemExit, match="main evaluation not found"):
        seedscore.evaluate(config)
    main_evaluation(root, tmp_path, monkeypatch)
    for role, seed in (("candidate", 1), ("candidate", 2), ("reference", 1)):
        run_seed(root, tmp_path, monkeypatch, role, seed)

    def refuse(*args, **kwargs):
        raise AssertionError("the test part must not be scored")

    monkeypatch.setattr(seedscore, "score_run", refuse)
    with pytest.raises(SystemExit, match="yolov8m_aug_seed2"):
        seedscore.evaluate(config)
    assert not (tmp_path / "repo" / "results" / "final" / "seeds" / "evaluation").exists()


def test_seeds_evaluation_scores_six_runs(root, tmp_path, monkeypatch):
    config = seeds_evaluation_config(tmp_path)
    main_evaluation(root, tmp_path, monkeypatch)
    for role in ("candidate", "reference"):
        for seed in (1, 2):
            run_seed(root, tmp_path, monkeypatch, role, seed)
    run_dir = seedscore.evaluate(config)
    assert {path.name for path in run_dir.iterdir()} == {
        "config.yaml",
        "metrics.json",
        "seeds.csv",
        "summary.md",
    }
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    main = json.loads(
        (tmp_path / "repo" / "results" / "final" / "evaluation" / "comparisons.json").read_text()
    )
    primary = main["comparisons"][0]
    assert result["reference"] == primary["baseline"] == "yolov8m_aug"
    assert [row["seed"] for row in result["seeds"]] == [0, 1, 2]
    assert result["seeds"][0]["difference"] == primary["mask_ap50"]["mean"]["difference"]
    assert result["seeds"][1]["candidate_run"] == "fabrimssa_net_seed1"
    differences = [row["difference"] for row in result["seeds"]]
    assert result["differences"]["min"] == min(differences)
    assert result["differences"]["max"] == max(differences)
    expected = seedscore.stability(differences, primary["verdict"])
    assert result["status"] == expected
    with pytest.raises(SystemExit, match="already scored"):
        seedscore.evaluate(config)


def test_seeds_evaluation_refuses_changed_settings(root, tmp_path, monkeypatch):
    config = seeds_evaluation_config(tmp_path)
    main_evaluation(root, tmp_path, monkeypatch)
    for role in ("candidate", "reference"):
        for seed in (1, 2):
            run_seed(root, tmp_path, monkeypatch, role, seed)
    path = tmp_path / "repo" / "results" / "final" / "seeds" / "yolov8m_aug_seed1" / "config.yaml"
    stored = yaml.safe_load(path.read_text(encoding="utf-8"))
    stored["config"]["iou"] = 0.6
    path.write_text(yaml.safe_dump(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="settings differ from the seed 0 run in \\['iou'\\]"):
        seedscore.evaluate(config)


def test_stability_rule():
    better, shown = finalscore.BETTER, finalscore.NOT_SHOWN
    assert seedscore.stability([0.02, 0.01, 0.03], better) == seedscore.STABLE
    assert seedscore.stability([0.02, -0.01, 0.03], better) == seedscore.UNSTABLE
    assert seedscore.stability([0.02, 0.0, 0.03], better) == seedscore.UNSTABLE
    assert seedscore.stability([0.02, 0.01, 0.03], shown) == seedscore.DESCRIPTIVE
    assert seedscore.stability([-0.02, -0.01, -0.03], shown) == seedscore.DESCRIPTIVE
