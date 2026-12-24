# Provenance record

`update_gt_cicids.py` is a **record of a one-time edit**, not a pipeline step.
Do not run it as part of reproducing any result.

## What it did

It expanded CIC-IDS2017's `redundancy_cols` in `ground_truth_configs.json`
from the initial manual audit's single column (` Fwd Header Length.1`) to the
set confirmed identical on the full 2,830,743 rows.

## Why this does not make the evaluation circular

The script touches `redundancy_cols` only. It never touches `leakage_cols`.
The frozen manual leakage audit of **23 columns** across seven datasets, which
is the ground truth the agent is scored against, predates the agent and is
unchanged by this edit. Redundancy is scored separately and reported with its
own interval.

## Resolved: the redundancy count is 6

`update_gt_cicids.py` previously listed **7** `CONFIRMED_REDUNDANCY` entries
while the committed `ground_truth_configs.json` holds **6**. The extra entry,
` Subflow Fwd Bytes`, was *rejected* on full data: one row differs by a genuine
~30000 value rather than by float precision. ` ECE Flag Count` was rejected the
same way, on three rows differing 1 against 0. Both rejections reproduce
exactly from `confirm_duplicates.py` on the eight-file `MachineLearningCVE`
release.

The script's list has been corrected to the 6 confirmed columns, so running it
now reproduces the committed JSON instead of overwriting it.
