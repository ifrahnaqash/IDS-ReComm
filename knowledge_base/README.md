# Knowledge base

`build_kb.py` reads `results/runs.jsonl` and writes four files:

| File | One row per | Rows |
|---|---|---|
| `kb_runs.csv` | run | 1,368 |
| `kb_configs.csv` | configuration, aggregated over three seeds | 456 |
| `kb_datasets.csv` | dataset | 8 |
| `kb_exclusions.csv` | run that was skipped, with its reason | 68 |

```bash
python build_kb.py results/runs.jsonl --outdir kb
```

## The contradictory-label column

Table 1's contradictory counts are the rows sitting in groups identical across
the modelled features but carrying both binary labels, measured by
`../analysis/recount_contradictions.py` against `pipeline_keep.json`:

| Dataset | rows | share of release |
|---|---|---|
| NSL-KDD | 210 | 0.14% |
| UNSW-NB15 | 1,758 | 0.68% |
| CIC-IDS2017 | 7,020 | 0.25% |
| CSE-CIC-IDS2018 | 170,866 | 1.05% |
| Bot-IoT | 0 | - |
| ToN-IoT | 0 | - |
| HIKARI-2021 | 69,336 | 12.49% |
| CICIoT2023 | 25,157 | 0.06% |

An earlier draft used a different quantity, taken from
`measure_duplicate_rates_final.py`: rows whose feature vector repeats but whose
*original multi-class* label is unique within the group. The two coincide where
a dataset's retained label is already binary (HIKARI, Bot-IoT, ToN-IoT) and
diverge sharply where it is not: CICIoT2023 carries 34 classes and reads
469,133 under the old definition against 25,157 under this one. Neither is
wrong; they answer different questions, and the paper now states which it uses.

## Run-level against configuration-level: read this before comparing to the paper

`kb_datasets.csv` reports **run-level** extrema over **all** configurations.
The manuscript's tables report **configuration-mean** extrema over the
**rankable** configurations. They are different quantities and they do not
match. Neither is wrong.

| Dataset | `kb_datasets.csv` `best_mcc` | manuscript Table 5 |
|---|---|---|
| NSL-KDD | 0.6975 (best single run) | 0.6861 (best configuration mean) |
| Bot-IoT | 1.0000 | 0.9982 |
| HIKARI-2021 | 0.5320 | 0.5302 |

Confirm on your own copy:

```bash
python -c "
import pandas as pd
c=pd.read_csv('kb/kb_configs.csv'); r=pd.read_csv('kb/kb_runs.csv')
m=[x for x in r.columns if x.lower() in ('mcc','mcc_test','test_mcc')][0]
for d in ['NSL-KDD','Bot-IoT','HIKARI-2021']:
    print(d, round(c[c.dataset==d].mcc_mean.max(),4), round(r[r.dataset==d][m].max(),4))"
```

The same distinction applies to `mcc_spread`. `kb_datasets.csv` gives Bot-IoT
a spread of 1.0000 because it includes the six constant Gaussian Naive Bayes
configurations at MCC 0. Table 4 gives 0.4590, over the 48 rankable
configurations that survive the validity gate. Section 5.1 of the manuscript
states both and explains the gap.

## Run accounting

- `runs.jsonl` holds 1,464 lines and 1,440 unique `run_id` values; the extra
  lines are re-run overwrites, and `build_kb.py` keeps the last occurrence.
- 1,440 unique runs minus the 1,368 in the knowledge base leaves the **72
  excluded runs** (24 configurations x 3 seeds).
- `kb_exclusions.csv` lists **68** of those 72. The other four are LSTM runs on
  CSE-CIC-IDS2018 that executed to completion (`status: ok`) and were then
  discarded. They are `LSTM|all|none` at all three seeds and `LSTM|all|smote`
  at one. They remain in `runs.jsonl` as measurement evidence, and their
  training times of 33,603, 62,512, 18,820 and 52,622 s are where the
  `mean 41,889 s, n=4` quoted in Section 3.3 comes from.
- Note that `LSTM|all|none` is a **complete** configuration: all three seeds
  succeeded. It is absent from the knowledge base because a model family is
  admitted per dataset as a whole block or not at all -- no family in
  `kb_configs.csv` appears on only some of a dataset's six feature-and-balancing
  cells -- and a family present on one cell but missing from five cannot be
  ranked against families present on all six.

## Means are computed from stored values

`lodo_G5.csv` stores per-dataset regrets rounded to four decimal places, and
the means reported in the manuscript are the means of those stored values:
0.019650 for the recommender. Computing the mean from unrounded regrets gives
0.019630. The difference is 0.00002 and does not affect any comparison, but it
is stated here because this paper argues that measurement conventions should
be.
