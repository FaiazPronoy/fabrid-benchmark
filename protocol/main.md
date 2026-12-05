# Main experiment

## Question
On the merged dataset FabriD-final, is FabriMSSA-Net better on test mask AP50 than the strongest
of five standard baselines?

## Inputs
- Kaggle dataset `fabrid-final`, read by `fabrid.final`, which finds the data folder by its
  `manifest.csv`. It holds `train/`, `valid/` and `test/` with `images/` and `labels/` (YOLO
  segmentation polygons), `data.yaml`, `manifest.csv` (image, source, split, group, labels, note),
  `removed.csv` and `report.txt`.
- Counts, checked at load time: train 2114, valid 474 and test 493 images, 3081 in total, of which
  993 have source `new` (photos collected for this paper) and 2088 have source `old` (from the
  earlier FabriD export); 700 images have an empty label file and are clean. The job stops if any
  count differs.

| part | images | new | old | clean | groups | new groups | old groups |
|---|---|---|---|---|---|---|---|
| train | 2114 | 689 | 1425 | 481 | 140 | 21 | 119 |
| valid | 474 | 152 | 322 | 103 | 53 | 19 | 34 |
| test | 493 | 152 | 341 | 116 | 63 | 23 | 40 |

- The split is the one of the folders and is never changed. The job stops if an image's folder and
  its `manifest.csv` split differ, if the folders and the manifest list different images, if a
  group crosses splits, if an image name repeats, if an image has no label file, or if a label
  line is not a valid polygon or the number of lines differs from the manifest's `labels` column.
- Groups come from `manifest.csv` only. File names are not parsed for time stamps or sessions.
- Class mapping by name, case-insensitive, ignoring a trailing " defect", to
  `fabrid.labels.CLASSES`: `hole`, `missing yarn`, `needle mark`, `stain` (0 to 3 in the dataset)
  become 1, 2, 0, 3. An unknown name stops the job.
- The dataset's own `data.yaml` is read for its class names only. Every YOLO arm is trained from a
  view in the repository's class order with a new `data.yaml` that has absolute paths and names
  no test split.

## How the dataset was built
From `report.txt` and `removed.csv`; the dataset is not rebuilt here.
- New: Roboflow `fabri-new` v3, all 993 images. One broken 2-point stain shape was dropped.
- Old: Roboflow Febric Defect Detection and Segm v9, 2407 images, of which 2088 are kept and 319
  are listed in `removed.csv`:
  - 326 augmented images are 109 needle mark photos in 2 or 3 versions each. The sharpest version
    of each is kept (109 images) and 217 are removed.
  - 2 blurry images, 4 with wrong labels and 2 near duplicates are removed.
  - Every other old image with a defect label is kept (1463).
  - Old clean images were added, sharpest first, until there were 700 clean images in total (184
    new and 516 old). 94 old clean images were not needed and are removed.
- `report.txt` gives 1831 kept old images; the 257 clean images it describes as placed last bring
  that to 2088.
- Images per class, an image counting once for each class it contains: hole 647, missing yarn 757,
  needle mark 443, stain 642, clean 700.
- Old images are grouped by photo session (30 second gap in the file name time stamp), and all
  versions of one photo share its session. New images are grouped automatically by colour. No
  group crosses splits. Of many random group assignments, the one with the most even class shares
  was used (seed 1425), chosen from label counts only. The last 257 clean images were placed in
  the split of their photo session or, for a new session, in the split furthest below 70 / 15 / 15.

## Arms
Every arm is trained on the train part with seed 0 and the settings of an existing config. Only the
data change. Configs are in `configs/final/`, one per arm, and name the config they copy as `base`.

| arm | model | settings |
|---|---|---|
| `yolov8m` | YOLOv8m-seg | `configs/yolov8m_seg.yaml` |
| `yolov8m_aug` | YOLOv8m-seg with heavier augmentation | `configs/yolov8m_seg_aug.yaml` |
| `yolo11m` | YOLO11m-seg | `configs/yolo11m_seg.yaml` |
| `maskrcnn_r50` | Mask R-CNN R50 FPN | `configs/maskrcnn_r50.yaml` |
| `maskrcnn_r50_aug` | Mask R-CNN R50 FPN with augmentation | `configs/maskrcnn_r50_aug.yaml` |
| `fabrimssa_net` | `hybrid_anchors_mssa_aux` | `configs/hybrid_anchors_mssa_aux.yaml` |

Models, training loops, sanity checks and resume are those of `protocol/baselines.md`,
`protocol/generalization.md` (remedy `aug`) and `protocol/ablation.md` (arm `anchors_mssa_aux`),
through `fabrid.yolo.train` and `fabrid.maskrcnn.train`. A run stopped by the wall clock limit
resumes from its own last checkpoint.

## Checkpoint selection
As each model already does it, on the valid part only:
- YOLO arms: Ultralytics `best.pt`, the first epoch with the highest fitness (0.1 AP50 + 0.9
  AP50-95 summed over box and mask).
- torchvision arms: the first epoch with the highest mask AP50 from pycocotools.

The selected checkpoint then predicts the valid and the test part, without reading labels. All
six arms predict with the same score floor, 0.001, and the same cap of 100 detections per image:
- YOLO arms share one set of inference settings, imgsz 640, conf 0.001, iou 0.7, max_det 100 and
  retina_masks true, and a mask pixel counts when the mask value is above 0.5.
- torchvision arms use `box_score_thresh` 0.001 and `box_detections_per_img` 100, set on the model
  after its selected weights are loaded. Everything else is as in their validation pass during
  training. Training and checkpoint selection are unchanged and keep the torchvision default score
  threshold of 0.05, so an arm's valid mask AP50 here differs from its `selection_value`.

A training job scores the valid part only, with `fabrid.evaluate`. It writes the raw test
predictions to its run folder, with their hash in `metrics.json`, and neither scores nor prints
them.

## Endpoint
Single endpoint: test mask AP50 averaged over the four classes, scored by `fabrid.evaluate`
(`score_images` and `Scorer`, matching and AP as in `protocol/evaluation.md`).

Reference baseline: the arm among the first five with the highest valid mask AP50, read from the
training jobs' `metrics.json`; the first in the order above wins a tie. It is fixed from validation
scores before the test is read. The arm and its valid score are recorded in the outputs.

Primary comparison: `fabrimssa_net` minus the reference baseline.

Secondary comparisons, same rule and wording: `yolov8m_aug` minus `yolov8m`, `maskrcnn_r50_aug`
minus `maskrcnn_r50`, and `yolo11m` minus `yolov8m`.

Secondary, descriptive: per class mask AP50, box AP50 (the same scorer with ground truth and
predictions replaced by their axis-aligned boxes), mask AP50 restricted to `new` and to `old` test
images, and per class differences of the comparisons. Each has its group-bootstrap interval and
none has a verdict.

## Intervals
95 percent cluster bootstrap over the test groups of `manifest.csv`, 63 groups in all:
`fabrid.evaluate.draws` with the group ids in place of sessions, 2000 resamples, seed 0, from
`numpy.random.default_rng([0, crc32("final")])`. Each resample draws as many groups as there are,
with replacement, and an image is weighted by how often its group was drawn, so the images of one
group are always drawn together. The same resamples are used for every arm, every paired
difference and, with the other source's images given weight 0, the per source numbers. Intervals
are the 2.5 and 97.5 percentiles, ignoring resamples where a value is undefined. They describe
variation between test groups, not between training runs.

## Rule
A candidate counts as better than its baseline only if the lower end of the paired 95 percent
group-bootstrap interval of its test mask AP50 difference is above 0. Anything else is reported as
not shown.

The test part is scored once, by `final_evaluate`. The job refuses to run unless the stored outputs
of all six arms are present, agree with the dataset's `manifest.csv` and reproduce their stored
valid scores, and it refuses to run again once `results/final/evaluation/metrics.json` exists. Any
later rerun on the test must be added as a dated note at the bottom of this file and reported.

## Outputs
- `results/final/<arm>/`: `config.yaml`, `metrics.json` (valid scores only), `curves.csv`, the
  scored tables of the valid part for mask matching and, in `box/`, for box matching, and for the
  torchvision arms `sanity.json`. Weights and predictions stay in
  `/kaggle/working/runs/final/<arm>/` and are not committed.
- `results/final/evaluation/`: `config.yaml`, `metrics.json`, `per_class.csv`, `per_source.csv`,
  `comparisons.csv`, `comparisons.json`, `summary.md`. The test scored tables stay in
  `/kaggle/working/runs/final/evaluation/` and are not committed.

`final_evaluate` reads the arm results from the repository. The raw test predictions are not
committed; it reads them from its inputs, either the outputs of the six arm notebooks or a private
dataset that holds the same files (README.md, item 8), and checks them against the stored hashes.

## Limitations
- Old images are 640 px with Roboflow auto-contrast; new images are up to 1280 px without it.
- Old labels were checked only automatically plus a small visual check; new labels were drawn by
  one person.
- New fabric groups were formed automatically by colour and were not checked by a person, so one
  fabric could still sit in two groups.
- 109 old needle mark images are augmented versions (flipped or recoloured), one per original
  photo.
- Clean images are 700 of 3081 (23 percent), more than the usual 0 to 10 percent background share
  for YOLO.
- The old locked FabriD test is part of this dataset, so results are not comparable with the
  earlier benchmark numbers.
- FabriMSSA-Net and the augmentation settings were developed on the earlier session split. Of the
  341 old test images here, 194 were in its train part, 48 in its val part and 99 in its locked
  test part. No weights from that work are used, but design choices were made with those 242
  train and val images in view. The 152 new test images are not in the earlier export.
- The valid score that fixes the reference baseline comes from the images that chose each
  checkpoint. The torchvision arms choose by mask AP50 and the YOLO arms by fitness, so the valid
  scores may favour the torchvision arms when the reference is picked.
- The score floor and the detection cap are the same for all arms, but box suppression is not: the
  YOLO arms use IoU 0.7 and the torchvision arms their default of 0.5.
- The torchvision arms select their checkpoint with detections above score 0.05 and are scored
  with detections above 0.001.
- One seed per arm.

## Notes
- 2026-12-02, before `final_evaluate` has run and before any test score exists: leakage audit and
  sensitivity analysis. The audit of `protocol/finalaudit.md` (job `final_audit`) checks whether a
  test or valid image has a near identical view of the same fabric in the train part. Test groups
  that a person confirms as linked are listed in `configs/final/linked.yaml`. `final_evaluate`
  then also reports, labelled as a sensitivity analysis, the per arm test mask AP50 and the primary
  comparison with every linked group removed: on the same 2000 resamples, with the images of linked
  groups given weight 0, and without a verdict. If the list is empty, it says so. The single
  endpoint, the reference baseline, the rule and its verdict are computed on the full test part as
  above and are not changed by the list. The results go into `metrics.json` (`sensitivity`) and
  `summary.md`.
- 2026-12-02, before `final_evaluate` has run and before any test score exists: two secondary
  metrics, descriptive and without a verdict, each per arm with a 95 percent interval on the same
  2000 group resamples.
  - Clean false alarm rate: among the clean test images (empty label file), the share with at
    least one predicted detection of score 0.5 or more, of any class; also at score 0.3 and 0.7.
    A resample weights each clean image by how often its group was drawn. Written to
    `false_alarm.csv`.
  - Mask AP50 by object size: each ground truth instance gets the pixel area of its rasterized mask
    times (640 / long side of its image) squared, and each prediction the same for its decoded
    mask. Buckets follow the pycocotools area ranges, with both ends included as pycocotools does:
    small 0 to 32 squared, medium 32 squared to 96 squared, large 96 squared and up, so an area of
    exactly 32 squared or 96 squared falls in two buckets. Predictions are matched as for the
    single endpoint, on all instances, and the match is checked against it. Within a bucket, as
    pycocotools does for an area range, ground truth outside the bucket is ignored, a prediction
    matched to such an instance is left out, and an unmatched prediction counts as a false positive
    only if its own area is in the bucket. Unlike pycocotools, predictions are not matched again
    per bucket. AP50 per class as for the single endpoint, then the mean over classes with ground
    truth in the bucket. The ground truth instance count per bucket is reported. Written to
    `size.csv`.
  Both get a short table in `summary.md`. The single endpoint, the rule, the refusals and the hash
  checks are unchanged.
- 2026-12-02: seed repeats of the primary comparison are specified in `protocol/seeds.md`. They
  start only after `final_evaluate` and never replace its verdict.
