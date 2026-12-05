import argparse
import json

from fabrid import finalarm, runio

ROLES = ("candidate", "reference")


def main_evaluation(config: dict) -> dict:
    path = runio.repo_root() / config["evaluation"]
    if not path.is_file():
        raise SystemExit(f"seed runs start only after the main evaluation: {path} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def arm_of(config: dict, metrics: dict) -> str:
    if config["role"] not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {config['role']!r}")
    if config["role"] == "reference":
        return metrics["reference_baseline"]["arm"]
    return config["candidate"]


def arm_config(config: dict) -> dict:
    if config["seed"] == 0:
        raise ValueError("seed 0 is the main experiment, a seed repeat needs another seed")
    arm = arm_of(config, main_evaluation(config))
    base = runio.load_config(runio.repo_root() / config["configs"] / f"{arm}.yaml")
    if base["name"] != arm or base["seed"] != 0:
        raise ValueError(f"{arm}: the main config must be the seed 0 run of that arm")
    return {
        **base,
        "step": config["step"],
        "name": f"{arm}_seed{config['seed']}",
        "seed": config["seed"],
        "seed_of": arm,
        "role": config["role"],
        "publish": config.get("publish", True),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    resolved = arm_config(runio.load_config(parser.parse_args().config))
    print(
        f"{resolved['name']}: {resolved['role']} arm {resolved['seed_of']}, seed {resolved['seed']}"
    )
    finalarm.run(resolved)


if __name__ == "__main__":
    main()
