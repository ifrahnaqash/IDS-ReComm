"""
IDS-ReComm Audit Agent — Stage 1: Schema Profiler (core logic)
Deterministic dataset profiling. No LLM involvement.

Produces a schema_profile dict for each column:
  - dtype, cardinality, unique_ratio, missing_pct
  - identifier heuristics (IP regex, timestamp patterns, monotonic ID)
  - mutual information with candidate label
  - value samples for LLM inspection
"""

import json
import re
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

IP_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
TS_HINTS = ("time", "date", "stamp", "stime", "ltime")
ID_HINTS = ("id", "uid", "seq", "index", "unnamed")

# Bounds for sanitising numeric columns before sklearn calls. Kept well inside
# float32 range because downstream estimators cast to float32 internally.
_MI_HI = float(np.finfo(np.float32).max) / 4.0
_MI_LO = -_MI_HI

# Common label column names across IDS datasets, in priority order
LABEL_CANDIDATES = [
    "label", "attack", "class", "target", "binary_label", "is_attack",
]


def detect_label_column(df: pd.DataFrame) -> str | None:
    """Find the most likely label column by name matching (case-insensitive)."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for cand in LABEL_CANDIDATES:
        if cand in cols_lower:
            return cols_lower[cand]
    # Fallback: any column whose lowercase name contains 'label'
    for low, orig in cols_lower.items():
        if "label" in low:
            return orig
    return None


def _binarise_label(y_raw: pd.Series) -> tuple[np.ndarray, str]:
    """Best-effort label binarisation; returns (y, inferred_label_map)."""
    if pd.api.types.is_numeric_dtype(y_raw):
        vals = set(pd.unique(y_raw.dropna()))
        if vals <= {0, 1}:
            return y_raw.fillna(0).astype(int).to_numpy(), "direct"
        # numeric multi-valued: nonzero → attack
        return (y_raw.fillna(0) != 0).astype(int).to_numpy(), "nonzero_one"
    s = y_raw.astype(str).str.strip().str.lower()
    uniq = set(s.unique())

    # Exact matches first
    if "benign" in uniq:
        return (s != "benign").astype(int).to_numpy(), "benign_zero"
    if "normal" in uniq:
        return (s != "normal").astype(int).to_numpy(), "binary"

    # Substring variants: CICIoT2023 uses 'BenignTraffic'; others use
    # 'Normal Traffic', 'benign_traffic', etc. Only accept if EXACTLY one
    # unique value contains the token, otherwise the mapping is ambiguous.
    for token, mapname in (("benign", "benign_zero"), ("normal", "binary")):
        hits = [v for v in uniq if token in v]
        if len(hits) == 1:
            return (s != hits[0]).astype(int).to_numpy(), f"{mapname}({hits[0]})"

    # Unknown scheme: encode most frequent value as 0
    top = s.value_counts().idxmax()
    return (s != top).astype(int).to_numpy(), f"majority_zero({top})"


def profile_dataset(
    df: pd.DataFrame,
    label_col: str | None = None,
    mi_sample: int = 50_000,
    n_value_samples: int = 8,
    seed: int = 42,
) -> dict:
    """Build the full schema profile for a dataset sample."""
    rng = np.random.default_rng(seed)

    if label_col is None:
        label_col = detect_label_column(df)
    if label_col is None:
        raise ValueError(
            "No label column detected. Pass label_col explicitly. "
            f"Columns: {list(df.columns)[:20]}..."
        )

    y, inferred_map = _binarise_label(df[label_col])

    # Subsample for MI computation (it is O(n log n) per column)
    if len(df) > mi_sample:
        idx = rng.choice(len(df), size=mi_sample, replace=False)
    else:
        idx = np.arange(len(df))
    y_mi = y[idx]

    n_rows = len(df)
    profile = {
        "n_rows_sampled": int(n_rows),
        "n_columns": int(df.shape[1]),
        "label_col": label_col,
        "inferred_label_map": inferred_map,
        "label_distribution": {
            "benign_0": int((y == 0).sum()),
            "attack_1": int((y == 1).sum()),
            "imbalance_ratio": round(
                float(max((y == 0).sum(), (y == 1).sum()))
                / max(float(min((y == 0).sum(), (y == 1).sum())), 1.0),
                2,
            ),
        },
        "columns": [],
    }

    for col in df.columns:
        if col == label_col:
            continue
        s = df[col]
        entry = {
            "name": col,
            "dtype": str(s.dtype),
            "cardinality": int(s.nunique(dropna=True)),
            "unique_ratio": round(float(s.nunique(dropna=True)) / max(n_rows, 1), 6),
            "missing_pct": round(float(s.isna().mean()) * 100, 3),
        }

        # ---- identifier heuristics ------------------------------------
        name_l = col.lower().strip()
        flags = []
        if any(h in name_l for h in ID_HINTS):
            flags.append("name_suggests_identifier")
        if any(h in name_l for h in TS_HINTS):
            flags.append("name_suggests_timestamp")
        if entry["unique_ratio"] > 0.95:
            flags.append("near_unique_values")

        non_null = s.dropna()
        is_stringy = (s.dtype == object) or pd.api.types.is_string_dtype(s)
        if len(non_null) > 0 and is_stringy:
            sample_vals = non_null.astype(str).head(200)
            ip_frac = sample_vals.str.match(IP_RE).mean()
            if ip_frac > 0.5:
                flags.append("values_look_like_ip_addresses")

        if pd.api.types.is_numeric_dtype(s) and len(non_null) > 2:
            v = np.asarray(non_null.to_numpy(), dtype=np.float64).ravel()
            v = v[np.isfinite(v)][:10_000]
            if v.size > 1 and entry["unique_ratio"] > 0.5 and np.all(np.diff(v) >= 0):
                flags.append("monotonic_increasing")

        entry["heuristic_flags"] = flags

        # ---- mutual information with label ----------------------------
        try:
            x = s.iloc[idx] if len(df) > mi_sample else s
            if pd.api.types.is_numeric_dtype(s):
                # Flow features routinely contain inf (rate = bytes/duration
                # with duration == 0) and extreme magnitudes; sklearn rejects
                # non-finite input, so sanitise before the MI estimate.
                v = np.asarray(x.to_numpy(), dtype=np.float64).ravel()
                finite = v[np.isfinite(v)]
                fill = float(np.median(finite)) if finite.size else 0.0
                v = np.nan_to_num(v, nan=fill, posinf=_MI_HI, neginf=_MI_LO)
                np.clip(v, _MI_LO, _MI_HI, out=v)
                x_enc = v.reshape(-1, 1)
                mi = mutual_info_classif(
                    x_enc, y_mi, discrete_features=False, random_state=seed, n_neighbors=3
                )[0]
            else:
                x_enc = LabelEncoder().fit_transform(x.astype(str)).reshape(-1, 1)
                mi = mutual_info_classif(
                    x_enc, y_mi, discrete_features=True, random_state=seed
                )[0]
            # Normalise by label entropy so 1.0 == fully determines the label
            p1 = y_mi.mean()
            h_y = -(p1 * np.log(max(p1, 1e-12)) + (1 - p1) * np.log(max(1 - p1, 1e-12)))
            entry["mi_with_label"] = round(float(mi), 6)
            entry["mi_normalised"] = round(float(mi / h_y) if h_y > 0 else 0.0, 6)
        except Exception as e:
            entry["mi_with_label"] = None
            entry["mi_normalised"] = None
            entry["mi_error"] = str(e)[:120]

        # ---- value samples for LLM ------------------------------------
        if len(non_null) > 0:
            uniq_vals = non_null.astype(str).unique()[: n_value_samples * 4]
            take = rng.choice(
                len(uniq_vals), size=min(n_value_samples, len(uniq_vals)), replace=False
            )
            entry["value_samples"] = [str(uniq_vals[i])[:60] for i in sorted(take)]
        else:
            entry["value_samples"] = []

        profile["columns"].append(entry)

    # ---- duplicate / redundant column detection ----------------------
    # Distinct from leakage: a duplicate column doesn't leak the label, it
    # wastes a feature slot (e.g. CICFlowMeter emits 'Fwd Header Length'
    # twice; pandas renames the second '...1'). Detected here so the agent
    # can report data-quality redundancy separately from leakage.
    profile["duplicate_columns"] = _detect_duplicates(df, label_col, idx)

    # Sort columns by normalised MI descending → most suspicious first
    profile["columns"].sort(
        key=lambda c: (c.get("mi_normalised") or 0), reverse=True
    )
    return profile


def _detect_duplicates(df, label_col, idx):
    """
    Propose duplicate-column candidates from a data sample (Path A).

    This is the PROPOSAL stage only. It flags columns whose sampled values are
    identical to an earlier column, or that match the pandas '.1' duplicate-name
    pattern. Candidates are confirmed on the FULL data separately by
    confirm_duplicates.py before being accepted into a dataset's config.

    Constant columns (nunique<=1) are skipped: every all-equal column hashes
    identically to every other, but an empty feature is not a redundant copy.
    """
    import re as _re
    import pandas as pd

    cols = [c for c in df.columns if c != label_col]
    sample = df.iloc[idx] if len(df) > len(idx) else df

    # Group columns by hash of sampled values (skip constants)
    sig = {}
    for c in cols:
        try:
            s = sample[c]
            if s.nunique(dropna=False) <= 1:
                continue
            key = pd.util.hash_pandas_object(s.reset_index(drop=True),
                                             index=False).values.tobytes()
            sig.setdefault(key, []).append(c)
        except Exception:
            pass

    dups, seen = [], set()
    for key, group in sig.items():
        if len(group) > 1:
            keep, *rest = group
            for r in rest:
                if r not in seen:
                    dups.append({"column": r, "duplicate_of": keep,
                                 "basis": "identical_values"})
                    seen.add(r)

    # Name-suffix duplicates ('X.1', 'X_1' where base 'X' exists)
    suffix_re = _re.compile(r"^(.*?)[._](\d+)$")
    colset = set(cols)
    for c in cols:
        if c in seen:
            continue
        m = suffix_re.match(c.strip())
        if m:
            base = m.group(1).strip()
            base_match = next((x for x in colset if x.strip() == base), None)
            if base_match:
                dups.append({"column": c, "duplicate_of": base_match,
                             "basis": "name_suffix"})
                seen.add(c)
    return dups


def _resolve_csv_paths(path: str) -> list[str]:
    """Accept a single CSV, a directory of CSVs, or a glob pattern."""
    import glob
    import os

    if os.path.isdir(path):
        # set(): on a case-insensitive filesystem (Windows) both patterns match
        # the same files, and concatenating them listed every file twice, which
        # doubled the row count and halved every unique-value ratio. On a
        # case-sensitive filesystem they are disjoint and both are kept.
        files = sorted(set(
            glob.glob(os.path.join(path, "*.csv"))
            + glob.glob(os.path.join(path, "*.CSV"))
        ))
        if not files:
            raise FileNotFoundError(f"No CSV files found in directory: {path}")
        return files
    if any(ch in path for ch in "*?["):
        files = sorted(glob.glob(path))
        if not files:
            raise FileNotFoundError(f"Glob matched no files: {path}")
        return files
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Not a file, directory, or glob: {path}")
    return [path]


def load_sample(
    path: str,
    max_rows: int = 200_000,
    seed: int = 42,
    max_files: int = 20,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load a bounded, representative sample from one CSV, a directory of CSVs,
    or a glob pattern.

    For multi-file datasets (e.g. CICIoT2023's 63 chunked CSVs), rows are drawn
    from files spread evenly across the sorted file list rather than only the
    first, because attack classes are frequently unevenly distributed across
    capture chunks. Sampling only the head would bias the class distribution
    and can omit entire attack categories from the schema profile.
    """
    files = _resolve_csv_paths(path)
    rng = np.random.default_rng(seed)

    if len(files) == 1:
        f = files[0]
        head = pd.read_csv(f, nrows=max_rows // 2, low_memory=False)
        try:
            tail = pd.read_csv(
                f,
                skiprows=lambda i: i > 0 and rng.random() > 0.05,
                nrows=max_rows // 2,
                low_memory=False,
            )
            df = pd.concat([head, tail], ignore_index=True)
        except Exception:
            df = head
        if verbose:
            print(f"Loaded {len(df):,} rows from 1 file")
        return df.drop_duplicates().reset_index(drop=True)

    # ---- multi-file: spread the sample across the file list ----------
    n_pick = min(max_files, len(files))
    pick_idx = np.linspace(0, len(files) - 1, n_pick).astype(int)
    picked = [files[i] for i in sorted(set(pick_idx))]
    per_file = max(max_rows // len(picked), 500)

    frames, all_cols, skipped = [], [], []
    for f in picked:
        try:
            chunk = pd.read_csv(f, nrows=per_file, low_memory=False)
        except Exception as e:
            skipped.append((f, str(e)[:80]))
            continue
        # Track the UNION of columns across files. A column present in some
        # files but not others (e.g. CSE-CIC-IDS2018 identifier columns that
        # appear in only part of the shards) must be RETAINED, not silently
        # dropped — dropping them hides real leakage/identifier columns from
        # the audit. Missing values become NaN after an outer-join concat.
        for c in chunk.columns:
            if c not in all_cols:
                all_cols.append(c)
        frames.append(chunk)

    if not frames:
        raise RuntimeError(f"All {len(picked)} sampled files failed to load.")

    # Outer join keeps every column seen in any file (union), NaN-filled where
    # a file lacks it.
    df = pd.concat(frames, ignore_index=True, join="outer")
    # Preserve first-seen column order
    df = df.reindex(columns=[c for c in all_cols if c in df.columns])
    if verbose:
        n_dropped_files = len(skipped)
        print(
            f"Loaded {len(df):,} rows from {len(frames)} of {len(files)} files "
            f"(~{per_file:,} rows/file)"
        )
        if skipped:
            print(f"  Skipped {len(skipped)} file(s): {skipped[:3]}")
    return df.drop_duplicates().reset_index(drop=True)


if __name__ == "__main__":
    # ---- self-test with a synthetic ToN-IoT-like dataset --------------
    rng = np.random.default_rng(0)
    n = 20_000
    attack = rng.integers(0, 2, n)
    # 'type' is the multi-class parent of the label → perfect leakage
    types = np.where(
        attack == 1,
        rng.choice(["ddos", "scanning", "backdoor"], n),
        "normal",
    )
    df = pd.DataFrame({
        "src_ip": [f"192.168.1.{i%255}" for i in range(n)],
        "dst_ip": [f"10.0.0.{i%255}" for i in range(n)],
        "src_port": rng.integers(1024, 65535, n),
        "duration": rng.exponential(2.0, n),
        "src_bytes": rng.poisson(500, n) + attack * rng.poisson(2000, n),
        "proto": rng.choice(["tcp", "udp", "icmp"], n),
        "pkSeqID": np.arange(n),
        "stime": 1.7e9 + np.arange(n) * 0.1,
        "type": types,
        "label": attack,
    })
    prof = profile_dataset(df)
    print(json.dumps(prof["label_distribution"], indent=2))
    for c in prof["columns"]:
        print(f"{c['name']:<12} mi_norm={c.get('mi_normalised')}  flags={c['heuristic_flags']}")
