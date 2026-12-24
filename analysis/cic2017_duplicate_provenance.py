"""
MC8, item 2: list ALL six duplicate column pairs on CIC-IDS2017 with provenance.

Six redundant columns are confirmed on full data against one found by the
manual audit. Two of the pairs are named in ground_truth_configs.json:

    SYN Flag Count == Fwd PSH Flags
    CWE Flag Count == Fwd URG Flags

This script enumerates all six, each marked as to whether it is new relative to
the dataset-error literature (Engelen et al. 2021; Rosay et al. 2021, 2022;
Lanvin et al. 2023; Liu et al. 2022), and specifically warns that a repeated
Fwd Header Length column has long been reported in the pre-processed CIC-IDS2017
CSVs. A claim of discovery that collides with a documented defect is the single
most damaging thing a reviewer can find, so this script enumerates the pairs
from the data rather than from any stated count.

METHOD
  Exact column equality on the FULL dataset, not a sample. Columns are grouped
  by a 64-bit hash of their values first, and full elementwise comparison is run
  only WITHIN a hash group. Comparing all C(78,2) = 3003 pairs elementwise on
  2.8M rows would be ~8.5 billion comparisons; hashing first makes it ~78.

  NaN handling matters and is reported, not silently chosen: two columns that
  are NaN in the same rows and equal elsewhere are "equal under NaN-matching"
  but not under pandas' default (NaN != NaN). Both verdicts are printed, since
  a pair that is equal only under NaN-matching is a weaker claim.

  Constant columns are reported separately. Two all-zero columns are trivially
  identical and are NOT evidence of a feature-generation defect; counting them
  toward "six redundant columns" would inflate the claim.

Usage:
    python cic2017_duplicate_provenance.py --path /data/CIC-IDS2017
    python cic2017_duplicate_provenance.py --path "/data/CIC-IDS2017/*.csv"
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

# Pairs the manuscript already attributes to the CICFlowMeter TCP-flag defect
# diagnosed by Rosay et al. (2021, 2022). Anything found here that is NOT in
# this set and NOT in the manual audit is what the "beyond manual audit" claim
# actually rests on.
KNOWN_ROSAY_FLAG_DEFECT = {
    frozenset({"SYN Flag Count", "Fwd PSH Flags"}),
    frozenset({"CWE Flag Count", "Fwd URG Flags"}),
}

# The manual audit (Table 1) found ONE redundant column on CIC-IDS2017. Set this
# to the pair the audit actually recorded so the "6 vs 1" comparison is auditable
# rather than asserted. Left empty deliberately: fill it from the frozen audit.
MANUAL_AUDIT_PAIRS: set[frozenset] = set()


def resolve(path: str) -> list[str]:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
    else:
        files = sorted(glob.glob(path))
    if not files:
        raise SystemExit(f"No CSV files matched: {path}")
    return files


def load_full(files: list[str]) -> pd.DataFrame:
    """Union-join across shards.

    Section 6.1 of the manuscript establishes that intersection-based loading
    silently drops columns present in only some shards, and that this caused the
    CSE-CIC-IDS2018 under-performance. The same loader defect would silently
    change the duplicate-pair count here, so the union join is not optional.
    """
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
        print(f"  {Path(f).name:55s} {len(df):>10,} rows  {df.shape[1]:>3} cols")
    out = pd.concat(frames, ignore_index=True, join="outer")
    print(f"\n  union-joined: {len(out):,} rows x {out.shape[1]} columns")
    return out


def col_hash(s: pd.Series) -> int:
    """Order-sensitive 64-bit hash of a column's values, NaN-stable."""
    return int(pd.util.hash_array(s.to_numpy(copy=False), categorize=False).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True,
                    help="directory of CIC-IDS2017 CSVs, or a glob")
    ap.add_argument("--label-col", default=None,
                    help="label column to exclude from pairing (auto-detected)")
    ap.add_argument("--out", default="cic2017_duplicate_pairs.json")
    a = ap.parse_args()

    files = resolve(a.path)
    print("=" * 94)
    print(f"LOADING CIC-IDS2017 ({len(files)} file(s), union join)")
    print("=" * 94)
    df = load_full(files)

    label = a.label_col
    if label is None:
        for c in df.columns:
            if c.strip().lower() in ("label", " label", "attack", "class"):
                label = c
                break
    if label:
        print(f"  label column excluded from pairing: {label!r}")

    feats = [c for c in df.columns if c != label]

    # ---- constants reported separately -------------------------------------
    const = [c for c in feats if df[c].nunique(dropna=False) <= 1]
    if const:
        print(f"\n  CONSTANT columns ({len(const)}) — excluded from duplicate "
              f"pairing, since two all-identical columns are not evidence of a "
              f"feature-generation defect:")
        for c in const:
            print(f"    {c}")
    feats = [c for c in feats if c not in const]

    # ---- hash-group, then exact-compare within group ------------------------
    print(f"\n  hashing {len(feats)} non-constant columns ...")
    groups: dict[int, list[str]] = {}
    for c in feats:
        groups.setdefault(col_hash(df[c]), []).append(c)
    cand = [g for g in groups.values() if len(g) > 1]
    print(f"  hash groups with >1 member: {len(cand)}")

    pairs = []
    for g in cand:
        for x, y in combinations(g, 2):
            sx, sy = df[x], df[y]
            strict = bool(sx.equals(sy))
            both_nan = sx.isna() & sy.isna()
            nan_match = bool((both_nan | (sx == sy)).all())
            n_nan = int(both_nan.sum())
            pairs.append(dict(
                col_a=x, col_b=y,
                equal_strict=strict,
                equal_under_nan_matching=nan_match,
                rows_nan_in_both=n_nan,
                known_rosay_flag_defect=frozenset({x, y}) in KNOWN_ROSAY_FLAG_DEFECT,
                in_manual_audit=frozenset({x, y}) in MANUAL_AUDIT_PAIRS,
            ))

    print("\n" + "=" * 94)
    print(f"DUPLICATE COLUMN PAIRS ON THE FULL {len(df):,}-ROW DATASET")
    print("=" * 94)
    if not pairs:
        print("  none found — which would contradict Table 5. Check the release "
              "used: the pre-processed ML CSVs and the labelled-flow release "
              "carry different column sets.")
    else:
        P = pd.DataFrame(pairs).sort_values(
            ["known_rosay_flag_defect", "col_a"], ascending=[False, True])
        pd.set_option("display.width", 200)
        pd.set_option("display.max_colwidth", 34)
        print(P.to_string(index=False))

        n_total = len(P)
        n_known = int(P.known_rosay_flag_defect.sum())
        n_manual = int(P.in_manual_audit.sum())
        n_weak = int((~P.equal_strict & P.equal_under_nan_matching).sum())

        print("\n" + "=" * 94)
        print("WHAT THE MANUSCRIPT MAY CLAIM")
        print("=" * 94)
        print(f"  pairs found on full data:                  {n_total}")
        print(f"  attributable to the Rosay flag defect:     {n_known}")
        print(f"  already in the frozen manual audit:        {n_manual}")
        print(f"  equal ONLY under NaN-matching (weaker):    {n_weak}")
        print(f"  remainder — the actual 'beyond manual'     "
              f"{n_total - n_known - n_manual}")
        print()
        print("  Each pair in the remainder needs a literature check against")
        print("  Engelen et al. (2021), Rosay et al. (2021, 2022), Lanvin et al.")
        print("  (2023) and Liu et al. (2022) BEFORE it is described as new.")
        print("  The reviewer names a repeated Fwd Header Length column as a")
        print("  long-reported case; if it appears above, it is not a discovery.")
        if MANUAL_AUDIT_PAIRS == set():
            print()
            print("  NOTE: MANUAL_AUDIT_PAIRS is empty in this script. The '6 vs 1'")
            print("  comparison in Table 5 is not auditable until the one pair the")
            print("  frozen audit recorded is filled in at the top of this file.")

        P.assign(
            known_rosay_flag_defect=P.known_rosay_flag_defect.astype(bool),
            in_manual_audit=P.in_manual_audit.astype(bool),
        ).to_json(a.out, orient="records", indent=2)
        print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
