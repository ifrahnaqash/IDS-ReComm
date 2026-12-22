# Dataset audit agent

Automated leakage, identifier and redundancy detection for extending the
IDS-ReComm knowledge base with a dataset that has had no prior manual audit.

```
raw CSV → [1] Schema Profiler → [2] LLM Semantic Auditor → [3] Empirical Verifier → [4] Full-data
              (deterministic)       (Ollama, local)            (deterministic)      duplicate check
```

**Design principle: the model proposes, the verifier disposes.** No
configuration change is accepted on the language model's classification alone.

- A `label_derived` flag is confirmed by a single-column decision-tree probe
  (depth ≤ 8) scored by **MCC**: label-determining above `STRONG_T = 0.95`,
  suspicious above `WEAK_T = 0.70`.
- `identifier` and `timestamp` columns are dropped by deterministic rule.
- Name evidence may **propose** a drop, not only corroborate one: a column the
  model calls legitimate still has its name consulted.
- A legitimate column with a near-ceiling probe produces a WARN for human
  review, never a silent drop.

## The probe metric is MCC, not F1

Earlier revisions scored the probe with $F_1$ against a threshold of 0.98.
That is unsound on a majority-attack benchmark: a constant always-attack
predictor attains $F_1 = 2\pi/(\pi+1)$, which is

| Benchmark | prevalence $\pi$ | constant-predictor $F_1$ | vs 0.98 |
|---|---|---|---|
| Bot-IoT | 0.9999 | 0.9999 | **above** |
| CICIoT2023 | 0.9699 | 0.9847 | **above** |
| ToN-IoT | 0.7713 | 0.8709 | below |

so on the two majority-attack benchmarks any threshold near unity certified
every column as label-determining. MCC is zero for a constant predictor at
every prevalence. The superseded thresholds remain in the source as
`STRONG_T_F1_LEGACY` and `WEAK_T_F1_LEGACY`, for reference only; both scores
are reported and only MCC drives the verdict.

**The 0.95 / 0.70 thresholds were chosen, not derived.** They are module
constants so their effect can be checked.

A self-test exercises this and the other two corrections:

```bash
python verifier_core.py
```

Expected: a constant column at prevalence 0.9699 gives MCC 0.0 and verdict
`no_leakage_evidence`; `level` with `llm=legitimate` gives
`DROP_label_metadata`; `Time_To_Live` with `llm=timestamp` gives
`OVERRIDE_timestamp_to_keep`.

## Setup

```bash
pip install -r ../requirements.txt
ollama pull qwen2.5:14b          # https://ollama.com
```

**Use 14B, not 7B.** An earlier iteration used `qwen2.5:7b` and showed a
systematic identifier over-flagging failure: 20 legitimate columns
misclassified as identifiers on the first dataset audited, while the true
leakage column was missed entirely. All reported results use `qwen2.5:14b`.
No GPU is required; the 4-bit-quantised 14B model runs on CPU with about
12 GB RAM, and a full audit takes a few minutes of model time on a 6-core
Xeon.

## Running

```bash
python run_audit_batch.py --dataset NSL-KDD
python run_audit_batch.py --dataset NSL-KDD --llm-off    # deterministic path alone
python run_audit_batch.py --dataset NSL-KDD --holdout    # stratified 80% partition
```

Or open `dataset_audit_agent.ipynb` and set `DATA_PATH`, which accepts a single
CSV, a directory of CSVs, or a glob:

```python
DATA_PATH = r"E:/Datasets/NSL-KDD/nsl_kdd.csv"
DATA_PATH = r"E:/Datasets/CICIoT2023/MERGED_CSV"        # 63 shards
DATA_PATH = r"E:/Datasets/CICIoT2023/MERGED_CSV/*.csv"
```

For a sharded dataset, rows are sampled evenly across the **sorted file list**,
not from the first N files: attack categories are unevenly distributed across
capture shards, so head-only sampling skews the class distribution and can omit
whole attack categories from the profile. Columns are joined on the **union**
of the shards' schemas, not the intersection — a column missing from one shard
is not a column that does not exist.

Outputs land in `audit_outputs/`:

- `{name}_schema_profile.json` — Stage 1
- `{name}_verified_config.json` — `LABEL_COL`, `LABEL_MAP`, `DROP_COLS`, `CAT_COLS`
- `{name}_audit_report.md` — the decision table with per-column rationale

## Known limitation: the redundancy tolerance is undeclared

Stage 4's effective tolerance is not the `rtol=1e-6` the implementation names;
it lies somewhere between `1e-10` and `1e-6`. Redundancy counts are therefore
tolerance-dependent and are not reproducible from the stated configuration
alone. The manuscript reports the tolerance ladder.

## Evaluation

```bash
python evaluation/evaluate_agent_v2.py \
    --ground_truth evaluation/ground_truth_configs.json \
    --verified_dir <your_verified_configs>

python evaluation/diff_audit_configs.py <run_a_dir> <run_b_dir>
```

`ground_truth_configs.json` is the **frozen manual audit**, performed
independently and completed before the agent existed. Its `leakage_cols`
total 23 columns across seven datasets (CIC-IDS2017 and CICIoT2023 contribute
none) and are the denominator the agent is scored against. See
`evaluation/provenance/` for the one recorded edit to that file and why it does
not affect the leakage denominator.
