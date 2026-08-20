# IDS-ReComm Dataset Audit Agent

Automated leakage detection and configuration generation for extending the
IDS-ReComm knowledge base with new datasets.

## Architecture

```
raw CSV → [1] Schema Profiler → [2] LLM Semantic Auditor → [3] Empirical Verifier → verified config
              (deterministic)        (Ollama, local)           (deterministic)
```

**Design principle: the LLM proposes, the empirical verifier disposes.**
- `label_derived` flags require a near-perfect (F1 ≥ 0.98) single-column
  Decision Tree probe to be confirmed; otherwise the flag is rejected.
- `identifier` / `timestamp` columns are dropped by deterministic rule.
- Legitimate columns with perfect probes produce WARNs for human review.

## Files

| File | Role |
|---|---|
| `dataset_audit_agent.ipynb` | Main notebook — run end-to-end audit |
| `profiler_core.py` | Stage 1: schema statistics, MI, identifier heuristics |
| `llm_auditor_core.py` | Stage 2: Ollama prompt, response parsing/validation |
| `verifier_core.py` | Stage 3: single-column DT probes, decision logic |

## Setup

```bash
pip install pandas numpy scikit-learn
# Install Ollama from https://ollama.com then:
ollama pull qwen2.5:14b
```

**Use 14B, not 7B.** An earlier iteration of this pipeline used qwen2.5:7b and
exhibited a systematic "identifier over-flagging" failure (20 legitimate
columns misclassified as identifiers on the first dataset audited, while
missing the true leakage column entirely). All reported results use
qwen2.5:14b. No GPU is required — the 4-bit-quantized 14B model runs on CPU
with ~12 GB RAM; a full dataset audit takes a few minutes of LLM time on a
6-core Xeon, and column triage (v8, below) keeps this fast even on wide
(80+ column) schemas.

Set `MOCK_LLM = True` in the notebook to test the pipeline without Ollama
(uses heuristic-only classification) — this is also the baseline used for
the ablation reported in the paper.

## Usage

1. Edit the configuration cell: `DATA_PATH`, `DATASET_NAME`

   `DATA_PATH` accepts a single CSV, a **directory of CSVs**, or a glob pattern:
   ```python
   DATA_PATH = r"E:/Datasets/NSL-KDD/nsl_kdd.csv"          # single file
   DATA_PATH = r"E:/Datasets/CICIoT2023/MERGED_CSV"        # 63 chunked CSVs
   DATA_PATH = r"E:/Datasets/CICIoT2023/MERGED_CSV/*.csv"  # glob
   ```
   For multi-file datasets, rows are sampled from chunks spread **evenly across
   the sorted file list** (controlled by `MAX_FILES`), not just the first N —
   attack classes are frequently unevenly distributed across capture chunks, so
   head-only sampling would skew the class distribution and can omit entire
   attack categories from the profile.

2. Run all cells
3. Outputs in `audit_outputs/`:
   - `{name}_schema_profile.json` — Stage 1 output
   - `{name}_verified_config.json` — final config (LABEL_COL, LABEL_MAP,
     DROP_COLS, CAT_COLS) ready for the experiment notebook
   - `{name}_audit_report.md` — full decision table with rationales

## Validation status

Fully evaluated against a frozen, pre-agent manual leakage audit across
seven benchmark datasets, plus a genuine self-extension demonstration on an
eighth (CICIoT2023, audited with no prior manual analysis). Full results,
including a heuristic-only ablation isolating the LLM's contribution, are
reported in the accompanying paper (`../docs/IDS-ReComm_preprint.pdf`) and
in `evaluation/ground_truth_configs.json` (the ground truth itself) and
`../sample_audit_outputs/` (real agent outputs referenced in the paper).
Headline result: macro-averaged leakage-detection F1 of 0.94 (full pipeline)
vs. 0.82 (heuristic-only), a 12-point gain concentrated in cases requiring
semantic rather than lexical judgement.

## Version history

- **v4** — Hardened prompt (qwen2.5:14b default); name-aware verifier with
  metadata-leakage and identifier-override paths.
- **v5** — Label column excluded from DROP_COLS.
- **v6** — Duplicate detector + three-way defect classification (leakage /
  redundancy / preference) in ground truth and evaluator.
- **v7** — Path-A duplicate handling finalised. Profiler's `_detect_duplicates`
  now PROPOSES candidates only (sample-based, StringDtype-safe, skips constant
  columns); full-data confirmation moved to `evaluation/confirm_duplicates.py`
  (float-tolerant, `rtol=1e-6`). Fixes: ToN-IoT StringDtype crash in the
  profiler; `np.issubdtype` StringDtype crash in confirm_duplicates; Windows
  `cp1252` UnicodeEncodeError on report writing (all file writes now
  `encoding="utf-8"`). CIC-IDS2017 ground truth updated to 7 full-data-confirmed
  redundancy columns (was 1 in the manual audit).
- **v8** — Prompt-reduction triage for wide datasets. `select_columns_for_llm()`
  sends only columns that plausibly need semantic judgement (suspicious name,
  heuristic flag, MI >= 0.30, string/categorical, or tiny cardinality) to the
  LLM; obvious benign numeric features are auto-classified legitimate without an
  LLM call. Datasets with <=25 columns are unaffected (all columns sent). On
  CSE-CIC-IDS2018 this cuts the prompt from 84 to ~6 columns (93% reduction),
  resolving CPU-LLM timeouts. Also: call_ollama timeout 600->1800s,
  num_ctx 8192->16384, num_predict=4096 (prevents truncation on wide outputs).
- **v9** — Two fixes for wide, mixed-dtype datasets (CSE-CIC-IDS2018):
  (1) CAT_COLS assembly now requires columns to be GENUINELY categorical, not
  merely object-dtype. pandas reads numeric columns as object when the CSV has
  'Infinity'/'NaN' strings or stray header rows; the old logic swept 78 numeric
  flow features into CAT_COLS and would have label-encoded them, corrupting the
  experiment. Now a column is categorical only if <95% of sampled values coerce
  to numeric (Infinity/NaN normalised first).
  (2) Combined with v8 triage, which prevents the LLM response from truncating
  before the leakage columns (Flow ID/Src IP/Dst IP were being cut off the end
  of the 84-column response).
- **v10** — Identifier routing fix. The verifier no longer overrides a correct
  LLM 'identifier' call when the column's VALUES look like IP addresses or a
  non-numeric column is highly unique — even if the column NAME matches no
  identifier keyword. Fixes HIKARI-2021 'responh'/'originh' (Zeek host columns
  holding IPs) being misrouted into CAT_COLS instead of DROP_COLS. High
  uniqueness is treated as an identifier signal only for non-numeric columns, so
  continuous numeric features (rates, IATs) called 'identifier' by a weak model
  are still correctly kept.
- **v11** — Decisive structural identifier detection. The profiler already flags
  IP-address columns (values_look_like_ip_addresses) and near-unique identifier
  columns; the verifier now drops any NON-NUMERIC column carrying these flags
  regardless of the LLM category, BEFORE the category branches. Fixes HIKARI
  originh being kept when the LLM inconsistently called it legitimate (while
  correctly flagging the identical responh). Profiler flags are threaded into
  verify_flags via each audit column profiler_flags field. Numeric columns are
  never dropped by this path (a near-unique numeric feature is a measurement,
  not an ID).
- **v12** (current) — Multi-file loading uses the UNION of columns (outer join), not the
  intersection. Datasets shipped as multiple shards with inconsistent schemas
  (CSE-CIC-IDS2018 raw per-day files: some shards include Flow ID/Src IP/Dst IP,
  some do not) previously had those columns silently dropped by inner-join
  alignment, hiding real identifier/leakage columns from the audit. Union
  loading retains any column present in any shard (NaN-filled where absent), so
  the profiler and verifier can flag them. NOTE: this also surfaced that the
  CSE experiment (single merged 84-col file) and the CSE audit (10-shard dir)
  were different data versions -- a discrepancy discussed explicitly in the
  accompanying paper (Section 5.5) rather than silently reconciled.

## Path-A workflow (duplicate confirmation)

1. Run `dataset_audit_agent.ipynb` per dataset -> `{DATASET}_verified_config.json`
   (its `duplicate_columns` field lists PROPOSED duplicates from the sample).
2. Collect all configs in one folder, e.g. `verified_configs/`.
3. Confirm proposed duplicates on FULL data:
   ```
   python evaluation/confirm_duplicates.py \
       --config_dir verified_configs --data_map data_paths.json
   ```
   where `data_paths.json` maps each dataset name to its CSV file or directory.
4. Score against ground truth:
   ```
   python evaluation/evaluate_agent.py \
       --verified_dir verified_configs --mock_dir mock_configs
   ```


