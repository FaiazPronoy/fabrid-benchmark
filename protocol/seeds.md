# Seed repeats

## Question
Does the primary comparison of `protocol/main.md` hold across training seeds?

## Inputs
- FabriD-final and its parts as in `protocol/main.md`, read through `fabrid.final.load`.
- `results/final/evaluation/metrics.json` and `comparisons.json` of the main evaluation. They fix
  the reference baseline and the seed 0 verdict.

## Arms
`fabrimssa_net` (candidate) and the reference baseline of `protocol/main.md`, each trained again
with seed 1 and seed 2. Everything else is identical to the arm's main config in `configs/final/`:
the seed job reads that config and changes only the seed, the run name `<arm>_seed<k>` and the
output folder. The reference baseline is not chosen again. The jobs read it from
`results/final/evaluation/metrics.json` and refuse to run if that file does not exist, so the seed
runs start only after the main evaluation.

Jobs `final_seed_candidate_1`, `final_seed_candidate_2`, `final_seed_reference_1` and
`final_seed_reference_2` run `fabrid.finalarm` with the resolved config. Their outputs are those of
the main arms: valid scores only in `metrics.json`, the stored valid score tables, and the raw test
predictions with their hash, neither scored nor printed. Checkpoint selection, inference settings
and resume are those of `protocol/main.md`.

## Endpoint
`final_seeds_evaluate` scores the test part once for the six runs: both arms at seed 0 (the main
runs) and at seeds 1 and 2. It refuses to run unless all six runs have their stored outputs, their
test predictions match the stored hashes, they were trained on the same `manifest.csv`, their
stored valid scores reproduce, and the settings of each seed run equal those of its seed 0 run
apart from the seed, the name, the output folder and the role. It also refuses if the main
evaluation is missing, and refuses to run again once its own `metrics.json` exists.

Scoring is that of `protocol/main.md`: test mask AP50 averaged over the four classes by
`fabrid.evaluate`, with the same 2000 group resamples (`fabrid.evaluate.draws` over the test groups,
seed 0, from `numpy.random.default_rng([0, crc32("final")])`).

Per seed: the test mask AP50 of both arms and the paired difference, candidate minus reference,
each with its 95 percent group-bootstrap interval. The seed 0 numbers must equal those of the main
evaluation, or the job stops. Over the three seeds: the mean and the range (lowest and highest) of
the three paired differences.

## Rule
The primary result is called stable across seeds only if the paired difference has the same sign
in all three seeds and the seed 0 verdict of `protocol/main.md` is "better". If the seed 0 verdict
is "not shown", the seed repeats are descriptive only. The seed 0 verdict is never replaced by the
seed results. A difference of exactly 0 has no sign, so it breaks stability.

## Outputs
- `results/final/seeds/<arm>_seed<k>/`: as for the main arms.
- `results/final/seeds/evaluation/`: `config.yaml`, `metrics.json`, `seeds.csv`, `summary.md`.
  The weights and predictions stay in `/kaggle/working/runs/final/seeds/` and are not committed.

The test predictions reach the evaluator as in the main experiment: from the outputs of the seed
notebooks, or from a private dataset `fabrid-final-seed-preds` with
`final/seeds/<arm>_seed<k>/test_predictions.json` (README.md, item 8). The seed 0 predictions come
from the inputs of the main evaluation.

## Limitations
- Three seeds give a range, not a distribution.
- The intervals describe variation between test groups for one seed at a time, not between seeds.

## Notes
