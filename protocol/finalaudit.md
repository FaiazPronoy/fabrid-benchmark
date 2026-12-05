# Leakage audit of FabriD-final

## Question
Does any test or valid image of FabriD-final have a near identical view of the same fabric in the
train part? The new images were grouped into fabrics automatically by colour, so one fabric may sit
in two groups, and those two groups in two parts.

## Inputs
- All 3081 images of FabriD-final with their part and group, read through `fabrid.final.load`
  from the Kaggle dataset `fabrid-final`, with the checks of `protocol/main.md`.
- One embedding per image, computed by `fabrid.similarity.embed` exactly as in
  `protocol/similarity.md`: DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m` in timm),
  pretrained weights, no training or fine tuning, on CPU; every valid defect polygon filled with
  the mean colour of its image; resized to 448 by 448; normalized with the ImageNet mean and
  standard deviation; the class token L2 normalized. Similarity is the cosine between two such
  vectors. Embeddings are cached and a job stopped by the wall clock limit resumes from its own
  cache, with the cache logic of `fabrid.similarity`; only caches of this job
  (`final/audit/embeddings.npz`) are read.

No detector or segmenter predicts on or is scored on any image in this job.

## Threshold
The threshold T is fixed before any share is computed, by the procedure of
`protocol/similarity.md` applied to the 2088 `old` images of FabriD-final in all three parts. The
capture time of an old image is the time stamp in its file name (`fabrid.labels.parse_timestamp`);
new images are not used, as their names carry no time stamp. The old images are sorted by capture
time, and each pair of consecutive images on the same day at most 3 seconds apart is kept. T is
the 5th percentile (numpy linear interpolation) of the cosine similarity over these pairs. It is
written to `threshold.json` before any share is computed.

## Endpoint
For every valid and every test image, its score is the highest cosine similarity to any image of
the train part. For each part (valid, test) and each source (all, new, old), the share of images
whose score is at or above T. The same share is also reported at T minus 0.05 and T plus 0.05, as
description only.

For every test group, `group_links.csv` lists its highest score to the train part, whether that
score is at or above T, the train group of the closest train image, and the test and train image
that give it.

Contact sheets show pairs of an image and its closest train image, for the test part and for the
valid part separately. The strongest pairs of a part are its images ordered with new images first,
by score, then old images by score; the first 40 of that order are drawn.
- Test sheets first show the best pair of every test group whose highest score is at or above T,
  however many there are, in the order of `group_links.csv`, which is the pair that gives the
  group's highest score. Then the 40 strongest pairs of the test part follow, leaving out a pair
  already drawn.
- Valid sheets show the 40 strongest pairs of the valid part.

The left image is the test or valid image, the right image is its closest train image, and the label
gives the cosine, the group of the left image and the train group of the right image. The sheets
are written to the Kaggle run folder only.

## Rule
A test group is linked when its highest score is at or above T and a person confirms on the contact
sheet that the pair shows the same fabric. The person's decisions go into
`configs/final/linked.yaml`, a list of test group names, which is an empty list until then and is
committed before `final_evaluate` runs. `final_evaluate` refuses a list that names a group that is
not a test group, names a group twice, or names a group whose highest score in `group_links.csv` is
below T.

`final_evaluate` then reports, in addition to everything else, the primary comparison and the per
arm test mask AP50 with all linked groups removed, labelled as a sensitivity analysis
(`protocol/main.md`, note of 2026-12-02). If the list is empty, it says so. The single endpoint and
its verdict are not changed by the list.

## Outputs
`results/final/audit/`: `config.yaml`, `threshold.json`, `leak_share.csv`, `group_links.csv`,
`summary.md`. The embeddings (`embeddings.npz`) and the contact sheets (`sheets/test/`,
`sheets/valid/`) stay in `/kaggle/working/runs/final/audit/` and are not committed.

## Limitations
- T comes from old images, whose consecutive frames are photos of one fabric seconds apart. It is
  applied to new images, which are up to 1280 px and have no auto-contrast, so T may not have the
  same meaning for them.
- One embedding model; two images of the same fabric seen from far apart may score below T.

## Notes
- 2026-12-06, before `final_evaluate`: T is 0.5955 and all 63 test groups reach it, so the
  threshold separates nothing here, as in the earlier similarity audit. A team member who
  photographed the new fabrics checked the best pair of every test group on the test contact
  sheets (pairs 1 to 63), and pair 64 for `new046`, whose best pair showed a different fabric while
  pair 64 showed the same fabric as `new043`. 30 test groups (9 new, 21 old) holding 201 of the 493
  test images were confirmed as the same fabric as a train group, in most cases photographed from
  another angle or in other light. They are listed in `configs/final/linked.yaml`, so the
  sensitivity analysis of protocol/main.md scores 292 test images in 33 groups.
