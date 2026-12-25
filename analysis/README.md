# Analysis

Every measurement reported in the implementation paper, one script per result.
All read `../knowledge_base/kb_configs.csv` or a benchmark CSV; none needs a
GPU.

| Script | Produces |
|---|---|
| `mc2_saturation.py` | discriminative capacity per benchmark (Table 4) |
| `lodo.py` | leave-one-dataset-out regret (Table 6, `lodo_G5.csv`) |
| `lodo_robustness.py` | similarity-metric perturbations (Table S3) |
| `oracle_donor.py` | the donor-choice envelope (`oracle_donor_G5.csv`) |
| `hikari_label_ceiling.py` | HIKARI-2021 accuracy and MCC ceilings (Table S4) |
| `measure_duplicate_rates_final.py` | de-duplication rates under each convention |
| `dup_convention_check.py` | rows-in-groups against rows-removed |
| `dtype_consistency_check.py` | columns whose dtype diverges across shards |
| `ciciot2023_full_duplicate_rate.py` | the 45,019,243-row duplicate rate |
| `ciciot2023_shard_integrity.py` | per-shard record counts and malformed rows |
| `cic2017_rosay_check.py` | the documented CICFlowMeter redundant pairs |
| `cic2017_avg_packet_size_check.py` | the `Packet Length Mean` off-by-one |
| `cic2017_duplicate_provenance.py` | which pairs reproduce at which tolerance |
| `profiler_split_check.py` | mutual-information gate under an 80% partition |
| `nan_attribution.py` | where non-finite values enter the pipeline |

## Verification scripts

Added after the measurements, to check published figures against the files.
Each carries a hand-computed test case in its docstring or a self-test.

| Script | Checks |
|---|---|
| `recount_contradictions.py` | the contradictory-label column of Table 1, for all eight benchmarks, from each dataset's frozen drop list |
| `hikari_contradiction_check.py` | HIKARI contradiction counts across four column sets and three label definitions |
| `hikari_table1_check.py` | HIKARI's Table 1 row on the exact 81-feature set |

### What they found

**Table 1's contradictory column measures one thing; an earlier draft measured
another.** `measure_duplicate_rates_final.py` computes
`(rows in feature-only duplicate groups) - (rows in feature-and-label duplicate
groups)`, hashing the label in its *original multi-class* form. That counts rows
whose feature vector repeats but whose full label assignment is unique in its
group. `recount_contradictions.py` instead counts every row in a group carrying
both binary labels, which is what the table's caption describes. The two agree
where the retained label is already binary (HIKARI-2021, Bot-IoT, ToN-IoT) and
diverge where it is not: CICIoT2023, with 34 classes, reads 469,133 against
25,157. The paper reports the binary count and says so.

**Two measurement traps the recount handles, and a naive count does not.**

1. *dtype unification.* A column read as `int64` in one shard and `float64` in
   another hashes differently for the same value, so no two such rows ever
   match and the count collapses toward zero. One dtype is decided per column
   across all files before any hashing. `pd.to_numeric` alone is not enough:
   it re-infers per chunk, so the result is cast to `float64` explicitly.
2. *embedded header rows.* CSE-CIC-IDS2018 repeats its header 59 times inside
   the data. Those rows are dropped before type inference, not after, because
   one literal column name inside a numeric column retypes the whole column to
   string.

**HIKARI's contradiction count does not depend on the column set.** It is
34,246 groups at 83 retained features, at 81, and at 79, even though the last
step collapses 124,215 further feature vectors into shared ones. The
contradictions are a property of the release.

**A label column left among the features silently zeroes the count.** HIKARI
ships both `Label` and `traffic_category`. With `traffic_category` in the
feature set it determines `Label`, no two feature-identical rows can disagree,
and every column set returns zero contradictions. The frozen drop lists in
`ground_truth_configs.json` exclude it; anything recomputing these figures from
scratch must too.

### Scenario names in `lodo_robustness.csv`

`superseded_*` rows re-run the verdict with a dataset property set back to a
value that `dataset_properties.csv` has since replaced, so the cost of the
old figures stays visible. They are not corrections; `all_superseded` applies
every one at once. `baseline` reproduces `lodo.py` exactly.

`mc2_discriminative_capacity.csv` is measured **per run** (`n` = 180, 162 or
126), while Table 4 of the paper is over **configuration means** over rankable
configurations (60, 48 or 42). The ceiling counts agree; the ranges differ by
design. `knowledge_base/README.md` sets out the distinction.
