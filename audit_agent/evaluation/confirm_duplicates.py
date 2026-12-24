"""
Path-A duplicate confirmation — generalised to any dataset.

The audit agent proposes duplicate candidates from a data SAMPLE. This script
confirms each candidate on the FULL column data with float-tolerant comparison,
producing the final confirmed redundancy set per dataset.

Confirmation rules:
  - exact equality (any dtype)                         -> duplicate
  - numeric, all mismatches within rtol=1e-6           -> duplicate (float noise)
  - any mismatch beyond rtol, or non-numeric mismatch  -> distinct

Usage:
  python confirm_duplicates.py \
      --config verified_configs/CIC-IDS2017_verified_config.json \
      --data "E:/Datasets/CIC-IDS2017/cicids2017.csv"

  # directory mode: one CSV (or dir of CSVs) per dataset
  python confirm_duplicates.py --config_dir verified_configs \
      --data_map data_paths.json
  # where data_paths.json = {"CIC-IDS2017": "E:/.../file.csv",
  #                          "CICIoT2023": "E:/Datasets/CICIoT2023/MERGED_CSV", ...}
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-6


def load_full(path: str) -> pd.DataFrame:
    """Load a CSV, a directory of CSVs, or a glob. For huge multi-file sets we
    load ALL rows (confirmation must see the full data), concatenating on the
    shared schema."""
    p = Path(path)
    if p.is_dir():
        # set(): on a case-insensitive filesystem (Windows) both patterns
        # match the same files, and concatenating them listed every file
        # twice. On a case-sensitive one they are disjoint and both are kept.
        files = sorted(set(glob.glob(str(p / "*.csv"))
                           + glob.glob(str(p / "*.CSV"))))
        frames, ref = [], None
        for f in files:
            d = pd.read_csv(f, low_memory=False)
            if ref is None:
                ref = list(d.columns)
            elif list(d.columns) != ref:
                shared = [c for c in ref if c in d.columns]
                d = d[shared]
            frames.append(d)
        return pd.concat(frames, ignore_index=True, join="inner")
    return pd.read_csv(path, low_memory=False)


def _col(frame, name):
    if name in frame.columns:
        return name
    stripped = {c.strip(): c for c in frame.columns}
    return stripped.get(name.strip())


def confirm_pair(df, a, b):
    ca_name, cb_name = _col(df, a), _col(df, b)
    if ca_name is None or cb_name is None:
        return False, "column_not_found", None
    ca, cb = df[ca_name].values, df[cb_name].values
    if len(ca) != len(cb):
        return False, "length_mismatch", None
    both_nan = pd.isna(ca) & pd.isna(cb)
    if bool(((ca == cb) | both_nan).all()):
        return True, "identical_values", 0
    if pd.api.types.is_numeric_dtype(df[ca_name]) and pd.api.types.is_numeric_dtype(df[cb_name]):
        ca_f = np.asarray(ca, dtype=np.float64)
        cb_f = np.asarray(cb, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            close = np.isclose(ca_f, cb_f, rtol=RTOL, atol=0, equal_nan=True)
        n_beyond = int((~close).sum())
        if n_beyond == 0:
            return True, "near_identical_float", 0
        return False, "differs", n_beyond
    n_diff = int((~((ca == cb) | both_nan)).sum())
    return False, "differs", n_diff


def process(dataset, config_path, data_path):
    cfg = json.load(open(config_path))
    proposed = cfg.get("duplicate_columns", [])
    print(f"\n{'='*72}\n{dataset}: {len(proposed)} candidate duplicate(s) proposed\n{'='*72}")
    if not proposed:
        print("  (none proposed — nothing to confirm)")
        return {"dataset": dataset, "confirmed": [], "rejected": []}

    print(f"Loading full data: {data_path}")
    df = load_full(data_path)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols\n")

    print(f"{'Column':<30}{'Duplicate of':<30}{'Verdict':<20}{'Detail'}")
    print("-" * 95)
    confirmed, rejected = [], []
    for d in proposed:
        col, dup_of = d["column"], d["duplicate_of"]
        is_dup, basis, ndiff = confirm_pair(df, col, dup_of)
        if is_dup:
            confirmed.append({"column": col, "duplicate_of": dup_of, "basis": basis})
            print(f"{col:<30}{dup_of:<30}{'CONFIRMED':<20}{basis}")
        else:
            rejected.append({"column": col, "duplicate_of": dup_of,
                             "reason": basis, "n_diff": ndiff})
            det = f"{ndiff} rows differ" if ndiff is not None else basis
            print(f"{col:<30}{dup_of:<30}{'REJECTED':<20}{det}")

    print(f"\nConfirmed redundancy_cols for {dataset}:")
    print(f"  {sorted({c['column'] for c in confirmed})}")
    return {"dataset": dataset, "confirmed": confirmed, "rejected": rejected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data")
    ap.add_argument("--config_dir")
    ap.add_argument("--data_map")
    ap.add_argument("--out", default="confirmed_duplicates.json")
    args = ap.parse_args()

    results = {}
    if args.config and args.data:
        name = json.load(open(args.config)).get("DATASET",
                    Path(args.config).stem.replace("_verified_config", ""))
        results[name] = process(name, args.config, args.data)
    elif args.config_dir and args.data_map:
        data_map = json.load(open(args.data_map))
        for cfg_file in sorted(glob.glob(os.path.join(args.config_dir, "*_verified_config.json"))):
            name = json.load(open(cfg_file)).get("DATASET",
                        Path(cfg_file).stem.replace("_verified_config", ""))
            if name not in data_map:
                print(f"[skip] {name}: no data path in --data_map")
                continue
            results[name] = process(name, cfg_file, data_map[name])
    else:
        ap.error("Provide either (--config and --data) or (--config_dir and --data_map)")

    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\n\nWritten: {args.out}")
    print("\n=== SUMMARY: manual vs agent-found redundancy ===")
    for name, r in results.items():
        print(f"  {name:<18} agent-confirmed: {len(r['confirmed'])}  "
              f"rejected: {len(r['rejected'])}")


if __name__ == "__main__":
    main()
