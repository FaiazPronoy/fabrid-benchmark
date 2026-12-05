import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from fabrid.evaluate import (
    Instance,
    Scored,
    Scorer,
    average_precision,
    bounding_box,
    class_mean,
    clean,
    decode,
    greedy,
    ground_truth,
    overlap_matrix,
    plain_iou,
)
from fabrid.labels import CLASSES
from fabrid.pilotarm import OFFSET

BUCKETS = ("small", "medium", "large")


@dataclass
class Sized:
    pred_image: np.ndarray
    pred_class: np.ndarray
    pred_score: np.ndarray
    pred_order: np.ndarray
    pred_tp: np.ndarray
    pred_area: np.ndarray
    pred_matched_area: np.ndarray
    gt_image: np.ndarray
    gt_class: np.ndarray
    gt_area: np.ndarray


def ranges(limits) -> dict[str, tuple[float, float]]:
    low, high = (float(limit) ** 2 for limit in limits)
    return dict(zip(BUCKETS, ((0.0, low), (low, high), (high, math.inf)), strict=True))


def scaled_area(pixels: float, height: int, width: int, side: int) -> float:
    return float(pixels) * (side / max(height, width)) ** 2


def inside(area, bounds: tuple[float, float]):
    return (np.asarray(area) >= bounds[0]) & (np.asarray(area) <= bounds[1])


def buckets_of(area: float, limits) -> list[str]:
    return [name for name, bounds in ranges(limits).items() if inside(area, bounds)]


def size_scored(items, predictions: list[dict], config: dict) -> Sized:
    per_image = {item.name: [] for item in items}
    for entry in predictions:
        per_image[entry["file_name"]].append(entry)
    side = config["size_side"]
    pred_rows, gt_rows = [], []
    for image_index, item in enumerate(items):
        with Image.open(item.path) as image:
            width, height = image.size
        gts, _ = ground_truth(item, height, width)
        preds = []
        for entry in per_image[item.name]:
            mask = decode(entry["segmentation"], height, width)
            preds.append((int(entry["category_id"]) - OFFSET, float(entry["score"]), mask))
        for class_id in range(len(CLASSES)):
            pred_ids = [i for i, p in enumerate(preds) if p[0] == class_id]
            group_gts = [g for g in gts if g.class_id == class_id]
            group_preds = [
                Instance(class_id, mask, bounding_box(mask), score)
                for _, score, mask in (preds[i] for i in pred_ids)
            ]
            plain = overlap_matrix(group_preds, group_gts, plain_iou, 0)
            matched = greedy(plain, [p.score for p in group_preds], config["iou"])
            gt_areas = [scaled_area(g.mask.sum(), height, width, side) for g in group_gts]
            for k, pred in enumerate(group_preds):
                j = matched[k]
                pred_rows.append(
                    (
                        image_index,
                        class_id,
                        pred.score,
                        pred_ids[k],
                        j is not None,
                        scaled_area(pred.mask.sum(), height, width, side),
                        gt_areas[j] if j is not None else math.nan,
                    )
                )
            gt_rows += [(image_index, class_id, area) for area in gt_areas]
    pred_columns = list(zip(*pred_rows, strict=True)) if pred_rows else [()] * 7
    gt_columns = list(zip(*gt_rows, strict=True)) if gt_rows else [()] * 3
    kinds = (int, int, float, int, bool, float, float)
    arrays = [np.array(col, dtype=kind) for col, kind in zip(pred_columns, kinds, strict=True)]
    return Sized(
        *arrays,
        gt_image=np.array(gt_columns[0], dtype=int),
        gt_class=np.array(gt_columns[1], dtype=int),
        gt_area=np.array(gt_columns[2], dtype=float),
    )


def check_matching(sized: Sized, scored: Scored) -> None:
    for name in ("pred_image", "pred_class", "pred_order", "pred_tp"):
        if not np.array_equal(getattr(sized, name), getattr(scored, name)):
            raise AssertionError(f"size matching differs from the main matching in {name}")
    if not (
        np.array_equal(sized.gt_image, scored.gt_image)
        and np.array_equal(sized.gt_class, scored.gt_class)
    ):
        raise AssertionError("size ground truth differs from the main ground truth")


class SizeScorer:
    def __init__(self, sized: Sized, limits):
        self.sized = sized
        self.ranges = ranges(limits)
        self.orders = {}
        for class_id in range(len(CLASSES)):
            members = np.flatnonzero(sized.pred_class == class_id)
            keys = (sized.pred_order, sized.pred_image, -sized.pred_score)
            keys = tuple(key[members] for key in keys)
            self.orders[class_id] = members[np.lexsort(keys)]

    def counts(self) -> dict[str, int]:
        return {b: int(inside(self.sized.gt_area, r).sum()) for b, r in self.ranges.items()}

    def evaluate(self, image_weights: np.ndarray) -> dict[str, float]:
        s = self.sized
        out = {}
        for bucket, bounds in self.ranges.items():
            values = []
            for class_id, name in enumerate(CLASSES):
                order = self.orders[class_id]
                tp = s.pred_tp[order]
                matched = inside(s.pred_matched_area[order], bounds)
                keep = np.where(tp, matched, inside(s.pred_area[order], bounds))
                weights = image_weights[s.pred_image[order]].astype(float)
                truth = (s.gt_class == class_id) & inside(s.gt_area, bounds)
                n_gt = float(image_weights[s.gt_image[truth]].sum())
                value = average_precision(tp[keep], weights[keep], n_gt)
                out[f"{bucket}/{name}"] = value
                values.append(value)
            out[bucket] = class_mean(values)
        return out


def estimate(point: float, samples) -> dict:
    values = np.array([v for v in samples if not math.isnan(v)])
    low, high = np.percentile(values, [2.5, 97.5]) if values.size else (math.nan, math.nan)
    return {"value": clean(point), "low": clean(low), "high": clean(high)}


def size_rows(arm: str, scorer: SizeScorer, n_images: int, weights) -> list[list]:
    point = scorer.evaluate(np.ones(n_images))
    samples = [scorer.evaluate(w) for w in weights]
    counts = scorer.counts()
    rows = []
    for bucket in BUCKETS:
        found = estimate(point[bucket], [sample[bucket] for sample in samples])
        rows.append([arm, bucket, counts[bucket], found["value"], found["low"], found["high"]])
    return rows


def top_scores(items, predictions: list[dict]) -> np.ndarray:
    index = {item.name: position for position, item in enumerate(items)}
    top = np.full(len(items), -math.inf)
    for entry in predictions:
        position = index[entry["file_name"]]
        top[position] = max(top[position], float(entry["score"]))
    return top


def alarm_rate(top: np.ndarray, clean_images: np.ndarray, score: float, weights) -> float:
    base = weights * clean_images
    total = base.sum()
    return float((base * (top >= score)).sum() / total) if total else math.nan


def false_alarm_rows(arm: str, top, clean_images, scores, weights) -> list[list]:
    rows = []
    ones = np.ones(len(top))
    for score in scores:
        point = alarm_rate(top, clean_images, score, ones)
        found = estimate(point, [alarm_rate(top, clean_images, score, w) for w in weights])
        flagged = int((clean_images & (top >= score)).sum())
        rows.append(
            [arm, score, int(clean_images.sum()), flagged, found["value"], found["low"]]
            + [found["high"]]
        )
    return rows


def restricted(scorer: Scorer, keep: np.ndarray, weights) -> dict:
    point = scorer.evaluate(keep)["ap50"]
    return estimate(point, [scorer.evaluate(w * keep)["ap50"] for w in weights])


def restricted_pair(baseline: Scorer, candidate: Scorer, keep: np.ndarray, weights) -> dict:
    first, second = baseline.evaluate(keep)["ap50"], candidate.evaluate(keep)["ap50"]
    differences = [
        candidate.evaluate(w * keep)["ap50"] - baseline.evaluate(w * keep)["ap50"] for w in weights
    ]
    found = estimate(second - first, differences)
    return {
        "baseline": clean(first),
        "candidate": clean(second),
        "difference": found["value"],
        "low": found["low"],
        "high": found["high"],
    }
