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

## Open discrepancy

The script's `CONFIRMED_REDUNDANCY` list has **7** entries. The committed
`ground_truth_configs.json` has **6**, and the manuscript reports 6 confirmed
of 8 proposed (precision 0.750). The extra entry in the script is
` Subflow Fwd Bytes`.

**Running this script would overwrite the JSON with 7 and break agreement with
the reported precision.** Resolve before submission: either correct the
script's list to the 6 that were confirmed, or establish that 7 is right and
update the manuscript.
