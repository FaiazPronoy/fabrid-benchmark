import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from fabrid import final, runio, similarity
from fabrid.labels import parse_timestamp
from fabrid.yolo import write_csv

PARTS = ("valid", "test")
SOURCES = ("all", *final.SOURCES)
TRAIN = "train"
OLD = "old"
NEW = "new"
LINK_COLUMNS = [
    "group",
    "source",
    "images",
    "max_similarity",
    "at_or_above_t",
    "train_group",
    "train_source",
    "test_image",
    "train_image",
]


def threshold(items, vectors: np.ndarray, config: dict) -> dict:
    old = [index for index, item in enumerate(items) if item.source == OLD]
    stamps = [parse_timestamp(items[index].name) for index in old]
    value, pairs = similarity.consecutive_threshold(
        vectors[old], stamps, config["pair_seconds"], config["percentile"]
    )
    return {
        "threshold": value,
        "percentile": config["percentile"],
        "pair_seconds": config["pair_seconds"],
        "pairs": len(pairs),
        "pair_similarity_min": float(pairs.min()),
        "pair_similarity_median": float(np.median(pairs)),
        "pair_similarity_max": float(pairs.max()),
        "pool": "old images of FabriD-final, all three parts, by the time stamp in the file name",
        "pool_images": len(old),
    }


def nearest(queries: np.ndarray, train: np.ndarray, chunk: int = 512):
    if len(train) == 0:
        raise ValueError("train part is empty")
    scores, best = [], []
    for start in range(0, len(queries), chunk):
        block = queries[start : start + chunk] @ train.T
        best.append(block.argmax(axis=1))
        scores.append(block.max(axis=1))
    if not scores:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=int)
    return np.concatenate(scores), np.concatenate(best)


def matches(items, vectors: np.ndarray) -> dict[str, list[tuple]]:
    train = [index for index, item in enumerate(items) if item.split == TRAIN]
    found = {}
    for part in PARTS:
        members = [index for index, item in enumerate(items) if item.split == part]
        scores, best = nearest(vectors[members], vectors[train])
        found[part] = [
            (items[i], items[train[j]], float(s))
            for i, j, s in zip(members, best, scores, strict=True)
        ]
    return found


def leak_rows(found: dict, value: float, offset: float) -> list[list]:
    rows = []
    for part in PARTS:
        for source in SOURCES:
            scores = np.array([s for item, _, s in found[part] if source in ("all", item.source)])
            shares = [
                float((scores >= limit).mean()) if scores.size else ""
                for limit in (value, value - offset, value + offset)
            ]
            rows.append([part, source, int(scores.size), int((scores >= value).sum()), *shares])
    return rows


def group_rows(found: dict, value: float) -> list[list]:
    best = {}
    for item, partner, score in found["test"]:
        if item.group not in best or score > best[item.group][2]:
            best[item.group] = (item, partner, score)
    sizes = {}
    for item, _, _ in found["test"]:
        sizes[item.group] = sizes.get(item.group, 0) + 1
    rows = []
    for group, (item, partner, score) in sorted(best.items(), key=lambda kv: (-kv[1][2], kv[0])):
        rows.append(
            [
                group,
                item.source,
                sizes[group],
                round(score, 6),
                score >= value,
                partner.group,
                partner.source,
                item.name,
                partner.name,
            ]
        )
    return rows


def strongest(pairs: list[tuple], count: int) -> list[tuple]:
    ordered = sorted(pairs, key=lambda p: (p[0].source != NEW, -p[2], p[0].name))
    return [(a.name, b.name, a.group, b.group, s) for a, b, s in ordered[:count]]


def sheet_pairs(found: dict, links: list[list], part: str, count: int) -> list[tuple]:
    chosen = []
    if part == "test":
        chosen = [(row[7], row[8], row[0], row[5], row[3]) for row in links if row[4]]
    drawn = {pair[:2] for pair in chosen}
    chosen += [pair for pair in strongest(found[part], count) if pair[:2] not in drawn]
    return chosen


def share(value) -> str:
    return "" if value == "" else f"{value:.4f}"


def render(record: dict, rows: list[list], links: list[list], offset: float) -> str:
    t = record["threshold"]
    linked = [row for row in links if row[4]]
    by_source = {s: sum(row[1] == s for row in linked) for s in final.SOURCES}
    lines = [
        "# Leakage audit of FabriD-final",
        "",
        f"- Threshold T: {t:.4f}, the {record['percentile']}th percentile of cosine similarity "
        f"over {record['pairs']} consecutive pairs at most {record['pair_seconds']} seconds apart "
        f"on the same day, from {record['pool_images']} old images",
        f"- Test groups whose highest score to the train part is at or above T: {len(linked)} of "
        f"{len(links)} ({by_source[NEW]} new, {by_source[OLD]} old), listed in `group_links.csv`",
        "- A test group is linked only if its highest score is at or above T and a person confirms "
        "on the contact sheet that the pair shows the same fabric; the decisions go into "
        "`configs/final/linked.yaml`",
        "- The test contact sheets start with the best pair of every test group at or above T, "
        "then the strongest pairs of the test part; the valid sheets show the strongest pairs",
        "",
        f"| Part | Source | Images | At or above T | Share at T | Share at T - {offset} "
        f"| Share at T + {offset} |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for part, source, n, hits, at, minus, plus in rows:
        lines.append(
            f"| {part} | {source} | {n} | {hits} | {share(at)} | {share(minus)} | {share(plus)} |"
        )
    return "\n".join(lines) + "\n"


def audit(items, vectors, config: dict, out_dir: Path, sheet_dir: Path | None = None) -> dict:
    record = threshold(items, vectors, config)
    (out_dir / "threshold.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    value, offset = record["threshold"], config["offset"]
    found = matches(items, vectors)
    rows = leak_rows(found, value, offset)
    write_csv(
        out_dir / "leak_share.csv",
        ["part", "source", "n", "hits", "share_t"]
        + [f"share_t_minus_{offset}", f"share_t_plus_{offset}"],
        rows,
    )
    links = group_rows(found, value)
    write_csv(out_dir / "group_links.csv", LINK_COLUMNS, links)
    sheets = {}
    if sheet_dir is not None:
        by_name = {item.name: item for item in items}
        for part in PARTS:
            pairs = sheet_pairs(found, links, part, config["sheet_pairs"])
            written = similarity.contact_sheets(pairs, by_name, sheet_dir / part, word="groups")
            sheets[part] = [str(path) for path in written]
    (out_dir / "summary.md").write_text(render(record, rows, links, offset), encoding="utf-8")
    return {"threshold": record, "rows": rows, "links": links, "sheets": sheets}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    config = runio.load_config(parser.parse_args().config)
    start = float(os.environ.get("FABRID_JOB_START", time.time()))
    root = final.find_root(config["data"])
    items = final.load(root)
    final.report(root, items)
    heavy_dir = runio.runs_dir(config["step"], config["name"])
    vectors = similarity.embed(items, config, heavy_dir, start)
    if vectors is None:
        return
    out_dir = runio.start_run(config["step"], config["name"], config)
    result = audit(items, vectors, config, out_dir, heavy_dir / "sheets")
    print(f"threshold T {result['threshold']['threshold']:.4f}")
    for part, source, n, hits, at, _, _ in result["rows"]:
        print(f"{part} {source}: {hits} of {n} at or above T, share {share(at)}")
    linked = sum(row[4] for row in result["links"])
    print(f"{linked} test groups at or above T, contact sheets in {heavy_dir / 'sheets'}")
    print(f"wrote {out_dir}")
    if config.get("publish", True):
        runio.publish(out_dir)


if __name__ == "__main__":
    main()
