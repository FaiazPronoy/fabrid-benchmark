import csv
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import write_image
from fabrid import final, finalaudit, labels, similarity
from finaldata import CONFIGS, image_name

CONFIG = {
    "pair_seconds": 3,
    "percentile": 5,
    "offset": 0.05,
    "sheet_pairs": 40,
}
LAYOUT = [
    ("old", "train", "oldtrain0"),
    ("old", "train", "oldtrain0"),
    ("new", "train", "newtrain0"),
    ("old", "train", "oldtrain1"),
    ("new", "valid", "newvalid0"),
    ("old", "valid", "oldvalid0"),
    ("new", "test", "newtest0"),
    ("new", "test", "newtest0"),
    ("old", "test", "oldtest0"),
    ("old", "test", "oldtest0"),
]


def unit(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float32)


def toy(tmp_path: Path) -> tuple[list, np.ndarray]:
    items = []
    for index, (source, split, group) in enumerate(LAYOUT):
        name = image_name(source, index)
        path = tmp_path / name
        write_image(path, index)
        items.append(final.Item(name, path, source, split, group))
    angles = [0.0, 0.1, 1.0, 1.5, 1.02, 3.0, 2.2, 1.01, 0.05, 2.5]
    return items, np.stack([unit(a) for a in angles])


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_threshold_comes_from_old_images_before_any_share(tmp_path, monkeypatch):
    items, vectors = toy(tmp_path)
    parsed = []
    original = labels.parse_timestamp

    def spy(name):
        parsed.append(name)
        return original(name)

    monkeypatch.setattr(finalaudit, "parse_timestamp", spy)
    seen = []
    matches = finalaudit.matches

    def checked(*args):
        seen.append((tmp_path / "out" / "threshold.json").is_file())
        return matches(*args)

    monkeypatch.setattr(finalaudit, "matches", checked)
    (tmp_path / "out").mkdir()
    result = finalaudit.audit(items, vectors, CONFIG, tmp_path / "out")
    assert seen == [True]
    assert sorted(parsed) == sorted(item.name for item in items if item.source == "old")
    old = [i for i, item in enumerate(items) if item.source == "old"]
    stamps = [original(items[i].name) for i in old]
    expected, _ = similarity.consecutive_threshold(vectors[old], stamps, 3, 5)
    record = json.loads((tmp_path / "out" / "threshold.json").read_text(encoding="utf-8"))
    assert record["threshold"] == result["threshold"]["threshold"] == expected
    assert record["pool_images"] == len(old)
    moved = vectors.copy()
    for i, item in enumerate(items):
        if item.source == "new":
            moved[i] = unit(0.3 * i)
    again = finalaudit.threshold(items, moved, CONFIG)
    assert again["threshold"] == expected


def test_shares_links_and_sheet_order(tmp_path):
    items, vectors = toy(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    result = finalaudit.audit(items, vectors, CONFIG, out, tmp_path / "sheets")
    value = result["threshold"]["threshold"]
    train = vectors[[i for i, item in enumerate(items) if item.split == "train"]]
    rows = {(r["part"], r["source"]): r for r in read_csv(out / "leak_share.csv")}
    for part in ("valid", "test"):
        for source in ("all", "new", "old"):
            members = [
                i
                for i, item in enumerate(items)
                if item.split == part and source in ("all", item.source)
            ]
            scores = (vectors[members] @ train.T).max(axis=1)
            row = rows[(part, source)]
            assert int(row["n"]) == len(members)
            assert int(row["hits"]) == int((scores >= value).sum())
            assert float(row["share_t"]) == pytest.approx((scores >= value).mean())
            minus = float(row["share_t_minus_0.05"])
            assert minus == pytest.approx((scores >= value - 0.05).mean())
    links = read_csv(out / "group_links.csv")
    assert [row["group"] for row in links] == ["newtest0", "oldtest0"]
    first = links[0]
    assert first["train_group"] == "newtrain0" and first["at_or_above_t"] == "True"
    assert first["test_image"] == items[7].name and first["train_image"] == items[2].name
    pairs = finalaudit.strongest(finalaudit.matches(items, vectors)["test"], 3)
    assert [pair[2] for pair in pairs] == ["newtest0", "newtest0", "oldtest0"]
    assert pairs[0][4] >= pairs[1][4]
    for part in ("test", "valid"):
        assert sorted(p.name for p in (tmp_path / "sheets" / part).iterdir()) == ["pairs_01.jpg"]


def test_test_sheets_hold_every_group_at_or_above_t(tmp_path, monkeypatch):
    items, vectors = toy(tmp_path)
    found = finalaudit.matches(items, vectors)
    above = [["newtest0", "new", 2, 0.99, True, "newtrain0", "new", "a.jpg", "b.jpg"]]
    above.append(["oldtest0", "old", 2, 0.98, True, "oldtrain0", "old", "c.jpg", "d.jpg"])
    below = ["oldtest1", "old", 1, 0.2, False, "oldtrain1", "old", "e.jpg", "f.jpg"]
    pairs = finalaudit.sheet_pairs(found, [*above, below], "test", 1)
    assert [pair[2] for pair in pairs[:2]] == ["newtest0", "oldtest0"]
    assert pairs[:2] == [
        ("a.jpg", "b.jpg", "newtest0", "newtrain0", 0.99),
        ("c.jpg", "d.jpg", "oldtest0", "oldtrain0", 0.98),
    ]
    assert len(pairs) == 3
    assert pairs[2] == finalaudit.strongest(found["test"], 1)[0]
    assert not any(pair[2] == "oldtest1" for pair in pairs)
    links = finalaudit.group_rows(found, -1.0)
    drawn = finalaudit.sheet_pairs(found, links, "test", 1)
    assert len(drawn) == len(links) == 2
    assert {pair[2] for pair in drawn} == {"newtest0", "oldtest0"}
    assert len({pair[:2] for pair in drawn}) == len(drawn)
    assert finalaudit.sheet_pairs(found, links, "valid", 1) == finalaudit.strongest(
        found["valid"], 1
    )
    sheets = []
    monkeypatch.setattr(
        finalaudit.similarity,
        "contact_sheets",
        lambda pairs, by_name, folder, word: sheets.append((folder.name, pairs)) or [],
    )
    out = tmp_path / "out"
    out.mkdir()
    finalaudit.audit(items, vectors, {**CONFIG, "sheet_pairs": 1}, out, tmp_path / "sheets")
    shown = dict(sheets)
    links = finalaudit.group_rows(
        found, json.loads((out / "threshold.json").read_text())["threshold"]
    )
    linked = [row[0] for row in links if row[4]]
    assert [pair[2] for pair in shown["test"][: len(linked)]] == linked
    assert len(shown["valid"]) == 1
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "confirms on the contact sheet" in summary
    assert {path.name for path in out.iterdir()} == {
        "threshold.json",
        "leak_share.csv",
        "group_links.csv",
        "summary.md",
    }


def test_audit_never_predicts_or_scores(tmp_path):
    source = (Path(finalaudit.__file__)).read_text(encoding="utf-8")
    for word in ("pilotarm", "Scorer", "score_images", "predict"):
        assert word not in source


def test_audit_config_matches_the_similarity_settings():
    import yaml

    audit = yaml.safe_load((CONFIGS / "final" / "audit.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((CONFIGS / "similarity.yaml").read_text(encoding="utf-8"))
    for key in ("model", "image_size", "pair_seconds", "percentile", "offset"):
        assert audit[key] == base[key]
    assert (audit["step"], audit["name"], audit["sheet_pairs"]) == ("final", "audit", 40)
    assert similarity.cache_paths(Path("x"), "final", "audit")[0] == Path("x") / "embeddings.npz"
