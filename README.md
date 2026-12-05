# fabrid-benchmark

Instance segmentation benchmark for fabric defects (needle mark, hole, missing yarn, stain) on a
2407 image Roboflow export. The export's own train, valid and test folders are ignored: every
image is pooled and re-split by capture session, where a session is a run of photos taken less
than 30 seconds apart on the same day, so that near identical frames never land on both sides of
a split. The test split is locked, and no step on that export trains, predicts or scores on it.
The main experiment (item 8) uses a different, merged dataset with its own split; that dataset
contains images of the locked split, so its numbers are not comparable with the steps before it.
Each step has a protocol in `protocol/` written before its code, a config in `configs/`, and
writes small citable results with their exact config to `results/`. Data is read from
`FABRID_DATA` (default `/kaggle/input/fabrid-v9`).

1. Integrity audit of the file set: `python -m fabrid.integrity --config configs/integrity.yaml`
2. YOLOv8m-seg baseline, session and random split arms: `python -m fabrid.yolo --config configs/yolov8m_seg.yaml`
3. YOLO11m-seg baseline, session and random split arms: `python -m fabrid.yolo --config configs/yolo11m_seg.yaml`
4. Mask R-CNN baseline: `python -m fabrid.maskrcnn --config configs/maskrcnn_r50.yaml`
5. Geometry study: `python -m fabrid.geometry --config configs/geometry.yaml`
6. Similarity audit of the export, random and session splits: `python -m fabrid.similarity --config configs/similarity.yaml`
7. Pilot on new fabrics (`protocol/pilot.md`, configs in `configs/pilot/`): Kaggle jobs
   `pilot_prep`, `pilot_old`, `pilot_new` and `pilot_merged`, then `pilot_evaluate` with the
   three arm notebooks added as inputs. Kaggle inputs are found by name under `FABRID_INPUT`
   (default `/kaggle/input`).
8. Main experiment on FabriD-final (`protocol/main.md`, configs in `configs/final/`): Kaggle jobs
   `final_yolov8m`, `final_yolov8m_aug`, `final_yolo11m`, `final_maskrcnn_r50`,
   `final_maskrcnn_r50_aug` and `final_fabrimssa_net` with the dataset `fabrid-final`, then
   `final_evaluate` with `fabrid-final` and the six arm notebooks added as inputs. When the arms
   ran on different accounts, pass the test predictions on as a dataset instead: after each arm
   finishes, download `runs/final/<arm>/test_predictions.json` from its Output tab, put the six
   files in a private dataset `fabrid-final-preds` as `final/<arm>/test_predictions.json` (upload
   one zip so the folders are kept), share it with the evaluating account, and add it to
   `final_evaluate` in place of the arm notebooks. Do not open or edit the files: each one is
   checked against the hash in `results/final/<arm>/metrics.json`.
   Before `final_evaluate`, run `final_audit` (`protocol/finalaudit.md`) with `fabrid-final`, look
   at its contact sheets, and commit the confirmed linked test groups to `configs/final/linked.yaml`.
   After `final_evaluate`, the seed repeats (`protocol/seeds.md`): `final_seed_candidate_1`,
   `final_seed_candidate_2`, `final_seed_reference_1` and `final_seed_reference_2` with
   `fabrid-final`, then `final_seeds_evaluate` with `fabrid-final`, the seed 0 predictions as for
   `final_evaluate` (`fabrid-final-preds`) and the seed predictions in a private dataset
   `fabrid-final-seed-preds` laid out as `final/seeds/<arm>_seed<k>/test_predictions.json`, built
   the same way from `runs/final/seeds/<arm>_seed<k>/test_predictions.json` of each seed notebook.

On Kaggle, import the notebook of the job from `kaggle/notebooks/` (one per row of
`kaggle/jobs.csv`, rebuilt with `python kaggle/notebooks.py`), attach the dataset, and add the
secrets `GITHUB_TOKEN`, `GIT_USER_NAME`, `GIT_USER_EMAIL` and `REPO_URL` so finished runs are
committed back. Locally: `pip install -e ".[dev]"`, then `pytest` and `ruff check`.
