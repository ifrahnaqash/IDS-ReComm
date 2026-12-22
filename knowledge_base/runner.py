"""
IDS-ReComm experiment layer -- runner.

Design commitments, each of which the previous implementation could not
guarantee:

  1. Deduplication happens BEFORE the split, so no test row is a copy of a
     training row.
  2. The scaler and the feature selector are fitted on the TRAINING partition
     only, then applied to validation and test.
  3. SMOTE resamples the TRAINING partition only, after the split.
  4. A VALIDATION partition exists. Any threshold choice is made on it. The
     test partition is touched once, to produce the reported numbers.
  5. Prediction scores are persisted, so any future metric is a recomputation
     rather than a re-run.
  6. Every run records the machine it ran on. The runner refuses to append to a
     results file written on different hardware unless explicitly overridden,
     because timings feed the efficiency goal and the ranking tie-break.
  7. Stochastic models are repeated; the results file keeps every repeat.
  8. Runs are resumable and idempotent: a completed run_id is never redone.

Usage:
    python3 runner.py --list
    python3 runner.py --dataset NSL-KDD
    python3 runner.py --dataset NSL-KDD --models DT RF
    python3 runner.py --all
    python3 runner.py --dataset BoT-IoT --skip-dl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import socket
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import config as C

# ─────────────────────────────────────────────────────────────────────────────
# Determinism
# ─────────────────────────────────────────────────────────────────────────────
os.environ.setdefault("PYTHONHASHSEED", str(C.SEED))
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


# ─────────────────────────────────────────────────────────────────────────────
# Provenance
# ─────────────────────────────────────────────────────────────────────────────
def environment_fingerprint() -> dict:
    """Identify the machine and library stack. Timings are only comparable
    within one fingerprint."""
    import sklearn
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        import imblearn
        info["imbalanced_learn"] = imblearn.__version__
    except Exception:
        info["imbalanced_learn"] = None
    try:
        import tensorflow as tf
        info["tensorflow"] = tf.__version__
        info["gpu_devices"] = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception:
        info["tensorflow"] = None
        info["gpu_devices"] = []
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as f:
            info["mem_total_kb"] = int(f.readline().split()[1])
    except Exception:
        pass
    # The hash deliberately excludes hostname: two identical nodes of one
    # cluster are comparable, two different machines are not.
    key = "|".join(str(info.get(k)) for k in
                   ["platform", "processor", "cpu_count", "cpu_model",
                    "python", "numpy", "pandas", "scikit_learn",
                    "imbalanced_learn", "tensorflow"])
    info["env_hash"] = hashlib.sha256(key.encode()).hexdigest()[:16]
    return info


def frame_hash(df: pd.DataFrame) -> str:
    """Content hash of the prepared data, so a results row can be tied to the
    exact table it came from."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(str(df.shape).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:16]


# ─────────────────────────────────────────────────────────────────────────────
# Loading and preparation
# ─────────────────────────────────────────────────────────────────────────────
def load_raw(name: str, cfg: dict) -> pd.DataFrame:
    if cfg["path"] is None:
        raise ValueError(f"{name}: config.DATASETS['{name}']['path'] is None. "
                         f"Fill in the real path before running.")
    p = Path(cfg["path"])
    if not p.exists():
        raise FileNotFoundError(f"{name}: {p} does not exist")

    if p.is_file():
        df = pd.read_csv(p, low_memory=False)
        print(f"  loaded 1 file, {len(df):,} rows, {df.shape[1]} columns")
        return df

    files = sorted(p.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"{name}: no CSV files in {p}")

    # Shards are combined on the UNION of columns. Aligning on the intersection
    # silently discards any column missing from a single shard, which is how
    # identifier columns went undetected in the previous implementation.
    per_file = None
    if cfg["max_rows"] and cfg["chunk_sampled"]:
        per_file = max(cfg["max_rows"] // len(files), 1000)

    parts, union_cols = [], set()
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        union_cols |= set(d.columns)
        if per_file and len(d) > per_file:
            d = d.sample(n=per_file, random_state=C.SEED)
        parts.append(d)

    inter_cols = set.intersection(*(set(d.columns) for d in parts))
    if union_cols != inter_cols:
        print(f"  NOTE: shards differ in schema. Columns present in some but "
              f"not all shards: {sorted(union_cols - inter_cols)}")
        print(f"  Using the UNION; missing values become NaN.")

    df = pd.concat(parts, ignore_index=True, sort=False)
    print(f"  loaded {len(files)} shards, {len(df):,} rows, {df.shape[1]} columns")
    if cfg["max_rows"] and not cfg["chunk_sampled"] and len(df) > cfg["max_rows"]:
        df = df.sample(n=cfg["max_rows"], random_state=C.SEED).reset_index(drop=True)
        print(f"  globally subsampled to {len(df):,} rows")
    return df



SUSPECT_INDEX_NAMES = {
    "id", "index", "no", "num", "row", "rowid", "seq", "seqid", "sno", "s.no",
    "unnamed: 0", "unnamed:0", "unnamed: 0.1", "pkseqid", "flow_id", "flowid",
    "uid", "record", "recordid", "idx", "serial",
}

SUSPECT_HOST_NAMES = {
    "src_ip", "dst_ip", "saddr", "daddr", "srcip", "dstip", "source ip",
    "destination ip", "src addr", "dst addr", "originh", "responh", "ip",
    "src_mac", "dst_mac", "smac", "dmac", "host",
}

SUSPECT_TIME_NAMES = {
    "timestamp", "ts", "time", "stime", "ltime", "start_time", "end_time",
    "starttime", "endtime", "date", "datetime", "first_seen", "last_seen",
}

_IP_RE = re.compile(r"^\s*(\d{1,3}\.){3}\d{1,3}\s*$|^\s*[0-9a-fA-F:]{6,}\s*$")


def detect_index_columns(X: pd.DataFrame, part: np.ndarray) -> dict:
    """
    Flag columns that identify a record rather than describe its behaviour.

    Three families, each of which lets a model memorise rather than generalise:

      index    a row counter. Correlates with the label whenever a file is
               ordered by class, and it masks duplicate rows by making
               otherwise-identical records unique.
      host     an IP or MAC address. Ties a verdict to who sent the traffic,
               not to what the traffic looks like.
      time     a capture timestamp. Separates attack campaigns by when they ran.

    Columns are examined whatever their dtype. String identifiers are the common
    case at this point in the pipeline, since categorical encoding happens after
    the split.
    """
    flags = {}
    n = max(len(X), 1)
    for c in X.columns:
        s = X[c]
        name = str(c).strip().lower()
        numeric = pd.api.types.is_numeric_dtype(s)
        uniq_ratio = s.nunique(dropna=False) / n

        mono = False
        if numeric:
            for p in pd.unique(part):
                v = s[part == p].values
                if len(v) > 10 and (np.all(np.diff(v) >= 0) or np.all(np.diff(v) <= 0)):
                    mono = True
                    break

        # Do the values look like addresses, whatever the column is called?
        looks_ip = False
        if not numeric:
            sample = s.dropna().astype(str).head(2000)
            if len(sample) and (sample.map(lambda v: bool(_IP_RE.match(v))).mean() > 0.9):
                looks_ip = True

        kind = None
        if name in SUSPECT_HOST_NAMES or looks_ip:
            kind = "host"
        elif name in SUSPECT_TIME_NAMES:
            kind = "time"
        elif (uniq_ratio > 0.99 and mono) or (name in SUSPECT_INDEX_NAMES and uniq_ratio > 0.1):
            kind = "index"
        elif not numeric and uniq_ratio > 0.99:
            kind = "index"

        if kind:
            flags[str(c)] = {"kind": kind,
                             "unique_ratio": round(float(uniq_ratio), 4),
                             "monotonic_within_partition": bool(mono),
                             "dtype": "numeric" if numeric else "text",
                             "looks_like_address": bool(looks_ip)}
    return flags


def _load_one(name: str, cfg: dict, path) -> pd.DataFrame:
    """Load one file or shard directory using load_raw's logic."""
    sub = dict(cfg)
    sub["path"] = path
    return load_raw(name, sub)


def prepare_split(name: str, cfg: dict):
    """
    Load, clean, deduplicate and split one dataset.

    Returns (Xtr, Xva, Xte, ytr, yva, yte, rec).

    Order of operations is deliberate:
      1. load            2. build label        3. drop leakage columns
      4. deduplicate     5. SPLIT              6a. impute non-finite on TRAIN
      6. encode categoricals on TRAIN          7. drop columns constant in TRAIN

    Encoding and constant detection happen AFTER the split so no property of
    the test partition can influence how the training data is represented.
    """
    from sklearn.model_selection import train_test_split

    rec = {"split_mode": cfg.get("split_mode") or "random"}
    designated = rec["split_mode"] == "designated"

    # ---- 1. load ----
    if designated:
        if not cfg.get("train_path") or not cfg.get("test_path"):
            raise ValueError(f"{name}: split_mode='designated' requires "
                             f"train_path and test_path in config.DATASETS")
        d_tr = _load_one(name, cfg, cfg["train_path"])
        d_te = _load_one(name, cfg, cfg["test_path"])
        rec["rows_raw_train_file"] = int(len(d_tr))
        rec["rows_raw_test_file"] = int(len(d_te))
        d_tr = d_tr.copy(); d_tr["__part"] = "train"
        d_te = d_te.copy(); d_te["__part"] = "test"
        df = pd.concat([d_tr, d_te], ignore_index=True, sort=False)
        del d_tr, d_te
        print(f"  designated split: {rec['rows_raw_train_file']:,} train-file rows, "
              f"{rec['rows_raw_test_file']:,} test-file rows")
    else:
        if cfg.get("path") is None:
            raise ValueError(f"{name}: config.DATASETS['{name}']['path'] is None "
                             f"and split_mode is not 'designated'.")
        df = load_raw(name, cfg)
        df["__part"] = "pool"
    rec["rows_raw"] = int(len(df))
    rec["cols_raw"] = int(df.shape[1] - 1)

    # ---- 2. label ----
    lab = cfg["label_col"]
    if lab is None or lab not in df.columns:
        raise ValueError(f"{name}: label_col {lab!r} not found. "
                         f"Columns: {list(df.columns)}")
    bad = df[lab].astype(str).str.strip().str.lower() == str(lab).strip().lower()
    if bad.any():
        print(f"  removed {int(bad.sum())} header-artefact rows")
        rec["header_artefact_rows"] = int(bad.sum())
        df = df[~bad]
    benign = {str(v).strip().upper() for v in cfg["benign_values"]}
    y = (~df[lab].astype(str).str.strip().str.upper().isin(benign)).astype(np.int8).values

    # ---- 3. drop leakage / identifier columns ----
    missing = [c for c in cfg["drop_cols"] if c not in df.columns]
    if missing:
        print(f"  WARNING: drop_cols not found in data: {missing}")
    rec["drop_cols_applied"] = [c for c in cfg["drop_cols"] if c in df.columns]
    rec["drop_cols_missing"] = missing
    rec["drop_reason"] = cfg.get("drop_reason", {})
    part = df["__part"].values
    X = df.drop(columns=[lab, "__part"] + rec["drop_cols_applied"], errors="ignore")
    del df

    # Numeric-looking text becomes numeric. Genuine categoricals stay as text
    # here and are encoded after the split (step 6).
    cat_cols = []
    for c in X.select_dtypes(include="object").columns:
        conv = pd.to_numeric(X[c], errors="coerce")
        if conv.notna().mean() > 0.95:
            X[c] = conv
        else:
            cat_cols.append(c)
    rec["categorical_columns"] = cat_cols

    # Non-finite values are RECORDED here and IMPUTED after the split (step 6a).
    # They are not a reason to delete a row. CICFlowMeter emits inf in its rate
    # columns (bytes/s, packets/s) whenever a flow's duration is zero, which is
    # exactly what single-packet flood flows produce. Dropping those rows
    # deletes the flood traffic: on CSE-CIC-IDS2018 the previous rule removed
    # 51% of all rows and 79% of the attack class, silently turning a 16.9%
    # attack dataset into a 7.4% one.
    num_cols = [c for c in X.columns if c not in cat_cols]
    rec["nonfinite_by_column"] = {}
    if num_cols:
        M = X[num_cols].to_numpy(dtype="float64", copy=False)
        bad = ~np.isfinite(M)
        for j, c in enumerate(num_cols):
            k = int(bad[:, j].sum())
            if k:
                rec["nonfinite_by_column"][str(c)] = k
        bad_per_row = bad.sum(axis=1)
        # A row is discarded only when most of its features are unusable.
        thresh = max(1, int(np.ceil(0.5 * len(num_cols))))
        keep = bad_per_row < thresh
        rec["unusable_threshold_cols"] = int(thresh)
        rec["rows_with_any_nonfinite"] = int((bad_per_row > 0).sum())
        rec["rows_dropped_unusable"] = int((~keep).sum())
        if rec["rows_with_any_nonfinite"]:
            ya = np.asarray(y)
            m = bad_per_row > 0
            rec["attack_share_of_nonfinite_rows"] = round(float(ya[m].mean()), 4)
            print(f"  non-finite values in {len(rec['nonfinite_by_column'])} column(s), "
                  f"affecting {rec['rows_with_any_nonfinite']:,} rows "
                  f"({100*m.mean():.2f}%); attack share of those rows "
                  f"{rec['attack_share_of_nonfinite_rows']:.4f} "
                  f"(overall {float(ya.mean()):.4f})")
            print(f"  these are imputed from training statistics, not dropped")
        if rec["rows_dropped_unusable"]:
            print(f"  dropped {rec['rows_dropped_unusable']:,} rows with >= {thresh} "
                  f"non-finite columns (unusable records)")
    else:
        keep = np.ones(len(X), dtype=bool)
        rec["rows_with_any_nonfinite"] = 0
        rec["rows_dropped_unusable"] = 0
    X, y, part = X[keep], y[keep], part[keep]
    X = X.reset_index(drop=True)

    # ---- 3b. identifier-column guard ----
    rec["index_like_columns"] = detect_index_columns(X, part)
    ack = set(cfg.get("acknowledged_identifier_columns") or [])
    unacked = {c: d for c, d in rec["index_like_columns"].items() if c not in ack}
    rec["acknowledged_identifier_columns"] = sorted(ack)
    if unacked:
        lines = ["", "!" * 70,
                 f"IDENTIFIER COLUMNS STILL IN THE FEATURE SET -- {name}", "!" * 70,
                 "These identify a record rather than describe its behaviour, so a",
                 "model can memorise instead of generalise:", ""]
        for c, d in unacked.items():
            lines.append(f"    {c!r}  [{d['kind']}]  unique_ratio={d['unique_ratio']}  "
                         f"dtype={d['dtype']}  monotonic={d['monotonic_within_partition']}")
        lines += ["",
                  "Add them to drop_cols in config.py. If one is genuinely a feature",
                  "you intend to keep, list it in that dataset's",
                  "acknowledged_identifier_columns and the run will proceed.",
                  "!" * 70, ""]
        raise ValueError("\n".join(lines))

    # ---- 4. deduplicate ----
    # Random mode: deduplicate the whole pool BEFORE splitting, so no test row
    # can be a copy of a training row.
    # Designated mode: deduplicate WITHIN each partition only. Removing test
    # rows that also appear in train would silently alter the benchmark, so we
    # measure that overlap and report it instead.
    full = X.copy()
    full["__y"] = y
    if designated:
        keep_idx = np.zeros(len(full), dtype=bool)
        for p in ("train", "test"):
            m = part == p
            sub = full[m]
            keep_idx[np.where(m)[0]] = (~sub.duplicated()).values
            rec[f"duplicate_rows_within_{p}"] = int(sub.duplicated().sum())
            print(f"  duplicates within {p}: {rec[f'duplicate_rows_within_{p}']:,}")
    else:
        keep_idx = (~full.duplicated()).values
        rec["duplicate_rows_features_only"] = int(X.duplicated().sum())
        rec["duplicate_rows_features_and_label"] = int(full.duplicated().sum())
        rec["contradictory_rows"] = (rec["duplicate_rows_features_only"]
                                     - rec["duplicate_rows_features_and_label"])
        print(f"  deduplicated: removed {int((~keep_idx).sum()):,}")
    del full
    X = X[keep_idx].reset_index(drop=True)
    y, part = y[keep_idx], part[keep_idx]
    rec["rows_removed_duplicate"] = int((~keep_idx).sum())

    if designated:
        tr_keys = set(pd.util.hash_pandas_object(X[part == "train"], index=False))
        te_hash = pd.util.hash_pandas_object(X[part == "test"], index=False)
        n_overlap = int(te_hash.isin(tr_keys).sum())
        n_test_rows = int((part == "test").sum())
        rec["test_rows_also_in_train"] = n_overlap
        rec["pct_test_in_train"] = round(100 * n_overlap / max(n_test_rows, 1), 3)
        print(f"  designated split: {n_overlap:,} test rows "
              f"({rec['pct_test_in_train']}%) also appear in train -- retained, "
              f"as removing them would alter the benchmark")

    # ---- 5. split ----
    if designated:
        itr_all = np.where(part == "train")[0]
        ite = np.where(part == "test")[0]
        if len(ite) == 0:
            raise ValueError(f"{name}: designated split produced an empty test set")
        itr, iva = train_test_split(itr_all, test_size=C.VAL_FRACTION,
                                    random_state=C.SEED, stratify=y[itr_all])
    else:
        idx = np.arange(len(X))
        itmp, ite = train_test_split(idx, test_size=C.TEST_FRACTION,
                                     random_state=C.SEED, stratify=y)
        itr, iva = train_test_split(itmp, test_size=C.VAL_FRACTION,
                                    random_state=C.SEED, stratify=y[itmp])

    # ---- 6a. impute non-finite values from TRAINING statistics ----
    # +inf  -> the largest finite value seen in training for that column
    # -inf  -> the smallest finite value seen in training
    # NaN   -> the training median
    # Capping at the training extreme is the faithful treatment for a rate
    # divided by zero duration: the rate is very large, not typical.
    if num_cols:
        rec["imputation"] = {}
        for c in num_cols:
            v = X[c].to_numpy(dtype="float64", copy=True)
            tr = v[itr]
            fin = tr[np.isfinite(tr)]
            if fin.size == 0:
                hi = lo = med = 0.0
            else:
                hi, lo, med = float(fin.max()), float(fin.min()), float(np.median(fin))
            n_pi = int(np.isposinf(v).sum())
            n_ni = int(np.isneginf(v).sum())
            n_na = int(np.isnan(v).sum())
            if n_pi or n_ni or n_na:
                v[np.isposinf(v)] = hi
                v[np.isneginf(v)] = lo
                v[np.isnan(v)] = med
                X[c] = v
                rec["imputation"][str(c)] = {
                    "pos_inf": n_pi, "neg_inf": n_ni, "nan": n_na,
                    "train_max": hi, "train_min": lo, "train_median": med}
        if rec["imputation"]:
            print(f"  imputed non-finite values in {len(rec['imputation'])} column(s) "
                  f"using training-set extremes and medians")

    # ---- 6. encode categoricals on TRAIN only ----
    for c in cat_cols:
        cats = sorted(X.iloc[itr][c].astype(str).unique())
        mapping = {v: i for i, v in enumerate(cats)}
        codes = X[c].astype(str).map(mapping)
        n_unseen = int(codes.isna().sum())
        if n_unseen:
            rec.setdefault("unseen_category_values", {})[c] = n_unseen
        X[c] = codes.fillna(-1).astype(np.int32)   # -1 = unseen during training
    if rec.get("unseen_category_values"):
        print(f"  category values absent from training data: "
              f"{rec['unseen_category_values']} (encoded as -1)")

    # ---- 7. constant columns, judged on TRAIN ----
    const = [c for c in X.columns if X.iloc[itr][c].nunique(dropna=False) <= 1]
    if const:
        print(f"  removed {len(const)} columns constant in training data: "
              f"{const[:8]}{'...' if len(const) > 8 else ''}")
        X = X.drop(columns=const)
    rec["constant_cols_removed"] = const

    X = X.astype(np.float32)
    rec["rows_final"] = int(len(X))
    rec["features_final"] = int(X.shape[1])
    rec["feature_names"] = list(X.columns)
    rec["prevalence_all"] = float(y.mean())
    rec["prevalence_train"] = float(y[itr].mean())
    rec["prevalence_val"] = float(y[iva].mean())
    rec["prevalence_test"] = float(y[ite].mean())
    rec["data_hash"] = frame_hash(X)
    print(f"  prepared: {len(X):,} rows x {X.shape[1]} features | "
          f"train {len(itr):,} / val {len(iva):,} / test {len(ite):,}")
    print(f"  prevalence: train {y[itr].mean():.4f} | val {y[iva].mean():.4f} "
          f"| test {y[ite].mean():.4f}")
    V = X.values
    return V[itr], V[iva], V[ite], y[itr], y[iva], y[ite], rec


def make_ml(kind: str, seed: int):
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import SGDClassifier
    from sklearn.calibration import CalibratedClassifierCV
    if kind == "DT":
        return DecisionTreeClassifier(random_state=seed)
    if kind == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    if kind == "GNB":
        return GaussianNB()
    if kind == "KNN":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if kind == "LinearSVM":
        # A linear SVM with calibrated probabilities. This is NOT an RBF-kernel
        # SVC; it is reported under its own name so the two are never conflated.
        return CalibratedClassifierCV(
            SGDClassifier(loss="hinge", random_state=seed, max_iter=1000, tol=1e-3),
            method="sigmoid", cv=3)
    raise ValueError(kind)


def make_dl(kind: str, n_features: int, seed: int):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=(n_features,))
    if kind == "MLP":
        x = layers.Dense(128, activation="relu")(inp)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation="relu")(x)
    else:
        r = layers.Reshape((n_features, 1))(inp)
        if kind == "CNN":
            x = layers.Conv1D(64, 3, activation="relu", padding="same")(r)
            x = layers.MaxPooling1D(2)(x)
            x = layers.Conv1D(32, 3, activation="relu", padding="same")(x)
            x = layers.GlobalMaxPooling1D()(x)
        elif kind == "SimpleRNN":
            x = layers.SimpleRNN(64)(r)
        elif kind == "LSTM":
            x = layers.LSTM(64)(r)
        elif kind == "GRU":
            x = layers.GRU(64)(r)
        else:
            raise ValueError(kind)
        x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def threshold_sweep(y_true, score, n_points=C.SWEEP_POINTS):
    """Confusion-matrix counts at evenly spaced thresholds. Small enough to
    store for every run, and sufficient to recompute any threshold metric."""
    ths = np.linspace(0.0, 1.0, n_points)
    pos = y_true.astype(bool)
    order = np.argsort(score)
    s_sorted = score[order]
    p_sorted = pos[order]
    cum_pos = np.cumsum(p_sorted)
    total_pos = int(cum_pos[-1]) if len(cum_pos) else 0
    total = len(y_true)
    idx = np.searchsorted(s_sorted, ths, side="left")
    tp = total_pos - np.where(idx > 0, cum_pos[np.clip(idx - 1, 0, total - 1)], 0)
    fp = (total - idx) - tp
    fn = total_pos - tp
    tn = total - tp - fp - fn
    return dict(thresholds=ths.round(5).tolist(), tp=tp.astype(int).tolist(),
                fp=fp.astype(int).tolist(), fn=fn.astype(int).tolist(),
                tn=tn.astype(int).tolist())


def evaluate(y_true, score, threshold) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 precision_score, recall_score, f1_score,
                                 matthews_corrcoef, roc_auc_score,
                                 average_precision_score, confusion_matrix)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    prev = float(np.mean(y_true))
    m = {
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "prevalence_attack": prev,
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
    }
    # Threshold-free metrics. PR-AUC is reported for BOTH classes: average
    # precision has a no-skill floor equal to the positive-class prevalence, so
    # on a 97%-attack dataset the attack-positive figure is near 1 regardless of
    # skill. The benign-positive figure and MCC are the prevalence-robust ones.
    if len(np.unique(y_true)) == 2:
        m["roc_auc"] = float(roc_auc_score(y_true, score))
        m["pr_auc_attack"] = float(average_precision_score(y_true, score))
        m["pr_auc_benign"] = float(average_precision_score(1 - y_true, -score))
    else:
        m["roc_auc"] = m["pr_auc_attack"] = m["pr_auc_benign"] = None
    m["pr_auc_attack_noskill"] = prev
    m["pr_auc_benign_noskill"] = 1.0 - prev
    m["pr_auc_attack_lift"] = (m["pr_auc_attack"] - prev) if m["pr_auc_attack"] else None
    return m


def best_f1_threshold(y_val, score_val) -> float:
    from sklearn.metrics import precision_recall_curve
    p, r, th = precision_recall_curve(y_val, score_val)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    if len(th) == 0:
        return 0.5
    return float(th[int(np.argmax(f1[:-1]))])


# ─────────────────────────────────────────────────────────────────────────────
# One configuration
# ─────────────────────────────────────────────────────────────────────────────
def run_one(dataset, model, feature_set, balancing, repeat,
            splits, prep_rec, env, out_scores: Path) -> dict:
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import RFE
    from sklearn.tree import DecisionTreeClassifier

    Xtr, Xva, Xte, ytr, yva, yte = splits
    seed = C.SEED + repeat
    is_dl = model in C.DL_MODELS

    row = dict(
        run_id=f"{dataset}|{model}|{feature_set}|{balancing}|r{repeat}",
        dataset=dataset, model=model, model_type="DL" if is_dl else "ML",
        feature_set=feature_set, balancing=balancing, repeat=repeat, seed=seed,
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        env_hash=env["env_hash"], hostname=env["hostname"],
        data_hash=prep_rec["data_hash"],
        n_train_before_balancing=int(len(Xtr)), n_val=int(len(Xva)),
        n_test=int(len(Xte)),
        prevalence_train=float(ytr.mean()), prevalence_test=float(yte.mean()),
        status="ok", error=None,
    )

    excl = C.DATASET_MODEL_EXCLUSIONS.get(dataset, {}).get(model)
    if excl:
        row.update(status="skipped", error=f"excluded on this dataset: {excl}")
        return row

    limit = C.MODEL_ROW_LIMITS.get(model)
    if limit and len(Xtr) > limit:
        row.update(status="skipped",
                   error=f"training rows {len(Xtr):,} exceed limit {limit:,}")
        return row

    try:
        # ---- Scaling: fitted on TRAIN only ----
        scaler = StandardScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        Xva_s = scaler.transform(Xva)
        Xte_s = scaler.transform(Xte)

        # ---- Feature selection: fitted on TRAIN only, before resampling ----
        t0 = time.perf_counter()
        if feature_set == "all":
            cols = np.arange(Xtr_s.shape[1])
        else:
            k = int(feature_set.split("_")[1])
            k = min(k, Xtr_s.shape[1])
            sel = RFE(DecisionTreeClassifier(random_state=seed),
                      n_features_to_select=k, step=0.2).fit(Xtr_s, ytr)
            cols = np.where(sel.support_)[0]
        row["select_time_s"] = round(time.perf_counter() - t0, 4)
        row["n_features"] = int(len(cols))
        row["selected_features"] = [prep_rec["feature_names"][i] for i in cols]
        Xtr_s, Xva_s, Xte_s = Xtr_s[:, cols], Xva_s[:, cols], Xte_s[:, cols]

        # ---- Training-row cap: fit sample only ----
        # Scaling and RFE above were fitted on the full training partition, so
        # preprocessing does not depend on the cap. Only the rows the model is
        # fitted on are reduced. Validation and test are untouched.
        cap = C.DATASET_TRAIN_ROW_CAP.get(dataset)
        row["train_row_cap"] = cap
        row["train_row_cap_applied"] = False
        if cap and len(Xtr_s) > cap:
            from sklearn.model_selection import train_test_split as _tts
            keep, _ = _tts(np.arange(len(Xtr_s)), train_size=int(cap),
                           random_state=seed, stratify=ytr)
            keep = np.sort(keep)
            Xtr_s, ytr = Xtr_s[keep], ytr[keep]
            row["train_row_cap_applied"] = True
            row["n_train_after_cap"] = int(len(Xtr_s))
            row["prevalence_train_after_cap"] = float(ytr.mean())

        # ---- Balancing: TRAIN only, after the split ----
        t0 = time.perf_counter()
        if balancing == "smote":
            from imblearn.over_sampling import SMOTE
            minority = int(min(np.bincount(ytr)))
            if minority < 6:
                row.update(status="skipped",
                           error=f"minority class has {minority} training rows; "
                                 f"SMOTE needs at least 6")
                return row
            Xtr_s, ytr_b = SMOTE(random_state=seed,
                                 k_neighbors=min(5, minority - 1)).fit_resample(Xtr_s, ytr)
        else:
            ytr_b = ytr
        row["balance_time_s"] = round(time.perf_counter() - t0, 4)
        row["n_train"] = int(len(Xtr_s))
        row["prevalence_train_after_balancing"] = float(np.mean(ytr_b))

        # ---- Fit ----
        t0 = time.perf_counter()
        if is_dl:
            import tensorflow as tf
            from tensorflow import keras
            clf = make_dl(model, Xtr_s.shape[1], seed)
            es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                               restore_best_weights=True)
            clf.fit(Xtr_s, ytr_b, validation_data=(Xva_s, yva), epochs=30,
                    batch_size=1024, verbose=0, callbacks=[es])
            row["epochs_run"] = int(len(clf.history.history["loss"]))
        else:
            clf = make_ml(model, seed)
            clf.fit(Xtr_s, ytr_b)
        row["train_time_s"] = round(time.perf_counter() - t0, 4)

        # ---- Score validation, choose the threshold there ----
        t0 = time.perf_counter()
        sva = (clf.predict(Xva_s, batch_size=4096, verbose=0).ravel() if is_dl
               else clf.predict_proba(Xva_s)[:, 1])
        row["val_infer_time_s"] = round(time.perf_counter() - t0, 4)
        th = best_f1_threshold(yva, sva)

        # ---- Score test ONCE ----
        t0 = time.perf_counter()
        ste = (clf.predict(Xte_s, batch_size=4096, verbose=0).ravel() if is_dl
               else clf.predict_proba(Xte_s)[:, 1])
        row["infer_time_s"] = round(time.perf_counter() - t0, 4)
        row["infer_time_per_1k_rows_s"] = round(
            1000 * row["infer_time_s"] / max(len(Xte_s), 1), 6)

        row["test_at_tuned_threshold"] = evaluate(yte, ste, th)
        row["test_at_half"] = evaluate(yte, ste, 0.5)
        row["val_at_tuned_threshold"] = evaluate(yva, sva, th)
        row["threshold_sweep"] = threshold_sweep(yte, ste)

        # ---- Persist scores ----
        if len(ste) <= C.MAX_ROWS_FOR_FULL_SCORES:
            f = out_scores / f"{row['run_id'].replace('|', '__')}.npz"
            np.savez_compressed(f, score=ste.astype(np.float32),
                                y_true=yte.astype(np.int8))
            row["scores_file"] = f.name
        else:
            row["scores_file"] = None
            row["scores_note"] = ("test set above MAX_ROWS_FOR_FULL_SCORES; "
                                  "threshold_sweep retained instead")
    except Exception as e:
        row.update(status="failed", error=f"{type(e).__name__}: {e}")
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────────
def completed_run_ids(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                # "skipped" counts as settled: the reason is a property of
                # the data, not a transient failure, and re-attempting appended
                # a duplicate row on every invocation. "failed" is NOT counted,
                # so a genuine error is retried.
                if r.get("status") in ("ok", "skipped"):
                    done.add(r["run_id"])
            except json.JSONDecodeError:
                continue
    return done


def check_environment(env, allow_mixed: bool):
    """Timings feed the efficiency goal and the ranking tie-break, so a results
    file must not mix hardware."""
    if not C.MANIFEST_JSON.exists():
        C.MANIFEST_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(C.MANIFEST_JSON, "w") as f:
            json.dump({"environment": env, "config": {
                "seed": C.SEED, "test_fraction": C.TEST_FRACTION,
                "val_fraction": C.VAL_FRACTION, "dl_repeats": C.DL_REPEATS,
                "feature_sets": C.FEATURE_SETS, "balancing": C.BALANCING,
                "ml_models": C.ML_MODELS, "dl_models": C.DL_MODELS,
            }, "created_utc": datetime.now(timezone.utc).isoformat()}, f, indent=2)
        print(f"Manifest created. env_hash = {env['env_hash']}")
        return
    prev = json.load(open(C.MANIFEST_JSON))["environment"]
    if prev["env_hash"] != env["env_hash"]:
        msg = (f"\nENVIRONMENT MISMATCH\n"
               f"  results written on : {prev['env_hash']} ({prev['hostname']})\n"
               f"  this machine       : {env['env_hash']} ({env['hostname']})\n"
               f"Timings from different machines are not comparable, and they "
               f"feed the G3 efficiency goal and the ranking tie-break.\n"
               f"Run everything on one machine, or start a new results "
               f"directory.\nOverride with --allow-mixed-hardware only if you "
               f"will exclude timing from the analysis.\n")
        if not allow_mixed:
            sys.exit(msg)
        print(msg + "Continuing under --allow-mixed-hardware.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", help="dataset names")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--allow-mixed-hardware", action="store_true")
    a = ap.parse_args()

    if a.list:
        for n, c in C.DATASETS.items():
            print(f"{n:18s} path={c['path']}  label={c['label_col']}")
        return

    targets = list(C.DATASETS) if a.all else (a.dataset or [])
    if not targets:
        sys.exit("Nothing to do. Use --dataset NAME or --all (or --list).")
    unknown = [t for t in targets if t not in C.DATASETS]
    if unknown:
        sys.exit(f"Unknown dataset(s): {unknown}")

    models = a.models or (C.ML_MODELS + ([] if a.skip_dl else C.DL_MODELS))
    env = environment_fingerprint()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.SCORES_DIR.mkdir(parents=True, exist_ok=True)
    check_environment(env, a.allow_mixed_hardware)
    done = completed_run_ids(C.RESULTS_JSONL)
    print(f"{len(done)} completed runs already on file.\n")

    for ds in targets:
        print(f"\n{'='*70}\n{ds}\n{'='*70}")
        try:
            Xtr, Xva, Xte, ytr, yva, yte, prep = prepare_split(ds, C.DATASETS[ds])
        except Exception as e:
            print(f"  ABORTED: {type(e).__name__}: {e}")
            continue
        splits = (Xtr, Xva, Xte, ytr, yva, yte)

        with open(C.RESULTS_DIR / f"prepare_{ds}.json", "w") as f:
            json.dump(prep, f, indent=2)

        for model in models:
            reps = C.DL_REPEATS if model in C.DL_MODELS else C.ML_REPEATS
            for fs in C.FEATURE_SETS:
                for bal in C.BALANCING:
                    for rep in range(reps):
                        rid = f"{ds}|{model}|{fs}|{bal}|r{rep}"
                        if rid in done:
                            continue
                        print(f"  {rid} ... ", end="", flush=True)
                        r = run_one(ds, model, fs, bal, rep, splits, prep,
                                    env, C.SCORES_DIR)
                        with open(C.RESULTS_JSONL, "a") as f:
                            f.write(json.dumps(r) + "\n")
                        if r["status"] == "ok":
                            t = r["test_at_tuned_threshold"]
                            print(f"F1 {t['f1']:.4f}  MCC {t['mcc']:.4f}  "
                                  f"PR-AUC(benign) {t['pr_auc_benign']:.4f}  "
                                  f"{r['train_time_s']:.1f}s")
                        else:
                            print(f"{r['status'].upper()}: {r['error']}")
    print(f"\nDone. Results: {C.RESULTS_JSONL}")


if __name__ == "__main__":
    main()
