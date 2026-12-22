"""
IDS-ReComm experiment layer -- configuration.

EDIT THE DATASETS BLOCK. Everything else has sane defaults.

Every field in DATASETS must be filled from the actual data on disk. Where a
value is not known with certainty, leave it as None and the runner will stop
with an error rather than guess. Nothing here is inferred.
"""

from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
TEST_FRACTION = 0.20          # of the whole dataset
VAL_FRACTION = 0.20           # of the remainder (so 0.64/0.16/0.20 overall)
DL_REPEATS = 3                # stochastic models are run this many times
ML_REPEATS = 1                # deterministic models need one run

# ── Output ───────────────────────────────────────────────────────────────────
RESULTS_DIR = Path("results")
SCORES_DIR = RESULTS_DIR / "scores"
RESULTS_JSONL = RESULTS_DIR / "runs.jsonl"
MANIFEST_JSON = RESULTS_DIR / "manifest.json"

# Full per-row scores are saved when the test set is at most this many rows.
# Above it, only a 201-point threshold sweep is kept (enough to recompute any
# threshold-based metric, and ROC/PR curves at that resolution).
MAX_ROWS_FOR_FULL_SCORES = 2_000_000
SWEEP_POINTS = 201

# ── Experiment grid ──────────────────────────────────────────────────────────
FEATURE_SETS = ["all", "top_20", "top_10"]
BALANCING = ["none", "smote"]

ML_MODELS = ["DT", "RF", "GNB", "KNN", "LinearSVM"]
DL_MODELS = ["MLP", "CNN", "SimpleRNN", "LSTM", "GRU"]

# Models whose training cost is superlinear enough that they are skipped above
# this many training rows. Set to None to never skip. A skip is recorded in the
# results file as an explicit row, never silently omitted.
MODEL_ROW_LIMITS = {
    "KNN": 2_000_000,          # inference is O(n_train * n_test)
    "LinearSVM": None,
}

# Per-dataset cap on the number of TRAINING rows any model is fitted on.
#
# This is a different mechanism from MODEL_ROW_LIMITS above. That one SKIPS a
# run and records the skip. This one SUBSAMPLES the fit sample and runs the
# model normally.
#
# Properties, which the paper must state:
#   * The cap applies to EVERY model in the grid for that dataset, ML and DL
#     alike. A cap on some models and not others would make the within-dataset
#     ranking -- which is what the recommender consumes -- a comparison of
#     architectures at unequal sample sizes.
#   * Scaling and RFE are still fitted on the FULL training partition, so
#     preprocessing is identical with and without the cap.
#   * The subsample is stratified on the label and seeded per repeat, so the
#     three DL repeats see three different samples. Repeat variance therefore
#     absorbs subsample variance instead of hiding it.
#   * The validation and test partitions are NEVER subsampled. Every model is
#     scored on the full held-out data.
#   * train_row_cap, train_row_cap_applied, n_train_after_cap and
#     prevalence_train_after_cap are recorded on every run.
#
# A dataset absent from this table, or mapped to None, is uncapped.
#
# CSE-CIC-IDS2018 is capped because the uncapped recurrent runs did not finish.
# Measured on the full 7.59M-row training partition: LSTM took 33,752 s for one
# configuration, against 629 s for MLP on the same partition -- a factor of 53.
# At that rate the 35 outstanding LSTM/GRU runs needed roughly 345 h.
# EMPTY = no dataset is capped, which is the current protocol. The mechanism is
# kept because it is tested and may be needed later, but arming it is a
# methodological decision, not a convenience: a cap must apply to every model
# in the grid for that dataset, which invalidates any run already completed
# under the uncapped protocol. Do not add an entry here to finish an
# interrupted run. Re-run it.
DATASET_TRAIN_ROW_CAP = {}

# Models excluded on a given dataset, with the reason recorded verbatim in the
# results file. This is the same mechanism in spirit as MODEL_ROW_LIMITS above
# -- an explicit, reasoned absence -- and deliberately NOT a cap: a cap would
# produce a degraded measurement competing against undegraded ones in the same
# within-dataset ranking, whereas an exclusion is simply absent from it.
#
# An excluded run is written to runs.jsonl with status "skipped" and this
# string as the error field. Nothing is silently omitted.
DATASET_MODEL_EXCLUSIONS = {
    "CSE-CIC-IDS2018": {
        "LSTM": "measured 18,820-62,512 s per configuration (mean 41,889 s, "
                "n=4) on the 7,673,289-row training partition; seconds-per-"
                "epoch was stable (CV 0.031), so the cost is computation, not "
                "node contention. The 14 outstanding configurations required "
                "~163 h of node time.",
        "GRU":  "not measured on this dataset (n=0). Excluded by extrapolation "
                "from the GRU:LSTM cost ratio measured on the seven datasets "
                "where both completed (mean 0.94, range 0.83-1.03), giving an "
                "estimated 10.9 h per configuration and ~197 h for the 18 "
                "outstanding runs.",
    },
}

# ── Datasets ─────────────────────────────────────────────────────────────────
# path          : CSV file, or directory of CSV shards (loaded as a UNION of
#                 columns -- never an intersection; see README)
# label_col     : exact label column name
# benign_values : list of label values that mean "benign". Comparison is
#                 case-insensitive on the stripped string form.
# drop_cols     : columns removed before modelling, with the reason recorded
# release       : the exact distribution used, for the paper's dataset table
# max_rows      : None for full scale; an integer caps the loaded rows
# chunk_sampled : True if max_rows is drawn per shard rather than globally
DATASETS = {
    "NSL-KDD": dict(
        path=None, label_col=None, benign_values=["normal"],
        drop_cols=["level"],
        drop_reason={"level": "label-derived difficulty score (leakage)"},
        release=None, max_rows=None, chunk_sampled=False),

    "UNSW-NB15": dict(
        path=None, label_col=None, benign_values=["0"],
        drop_cols=["attack_cat"],
        drop_reason={"attack_cat": "attack category (leakage)"},
        release=None, max_rows=None, chunk_sampled=False),

    "BoT-IoT": dict(
        path=None, label_col=None, benign_values=["0"],
        drop_cols=["category", "subcategory"],
        drop_reason={"category": "attack category (leakage)",
                     "subcategory": "attack subcategory (leakage)"},
        release=None, max_rows=None, chunk_sampled=False),

    "ToN-IoT": dict(
        path=None, label_col=None, benign_values=["normal"],
        drop_cols=["type"],
        drop_reason={"type": "attack type (leakage)"},
        release=None, max_rows=None, chunk_sampled=False),

    "CIC-IDS2017": dict(
        path=None, label_col=None, benign_values=["BENIGN"],
        drop_cols=[],
        drop_reason={},
        release=None, max_rows=None, chunk_sampled=False),

    "CSE-CIC-IDS2018": dict(
        path=None, label_col=None, benign_values=["Benign"],
        drop_cols=["Flow ID", "Src IP", "Dst IP", "Timestamp"],
        drop_reason={"Flow ID": "flow identifier", "Src IP": "host identifier",
                     "Dst IP": "host identifier", "Timestamp": "capture time"},
        release=None, max_rows=None, chunk_sampled=False),

    "HIKARI-2021": dict(
        path=None, label_col=None, benign_values=["0"],
        drop_cols=["traffic_category", "originh", "responh"],
        drop_reason={"traffic_category": "attack category (leakage)",
                     "originh": "host identifier", "responh": "host identifier"},
        release=None, max_rows=None, chunk_sampled=False),

    "CICIoT2023": dict(
        path=None, label_col="Label", benign_values=["BENIGN"],
        drop_cols=["LLC", "Tot size"],
        drop_reason={"LLC": "exact duplicate of IPv",
                     "Tot size": "exact duplicate of AVG"},
        release="MERGED_CSV, 63 shards", max_rows=500_000, chunk_sampled=True),
}
