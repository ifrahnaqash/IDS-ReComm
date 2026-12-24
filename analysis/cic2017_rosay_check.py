"""
Which CIC-IDS2017 release, and the status of ' CWE Flag Count'.

RESOLVED. Six columns are confirmed duplicates on the full 2,830,743 rows and
are recorded in ground_truth_configs.json:

    ' Avg Fwd Segment Size', ' CWE Flag Count', ' Fwd Header Length.1',
    ' SYN Flag Count', ' Subflow Bwd Packets', 'Subflow Fwd Packets'

Exact-equality hashing finds five of them; ' Avg Fwd Segment Size' matches
' Fwd Packet Length Mean' only under the tolerance check, which is why the two
methods report five and six. Both numbers are right for what they measure.

' CWE Flag Count' == ' Fwd URG Flags' is a true pair on full data but is
non-zero on only 315 of 2,830,743 rows, all inside one shard. A sampled
duplicate detector therefore proposes it only if the draw happens to include
one of those rows, so an agent run may or may not raise it. Do not read a
run that omits it as evidence the pair is not a duplicate.

    The five hashed pairs cover every one of those EXCEPT `avg fwd segment
    size`. So the manuscript's six is probably right and the hash is the
    incomplete measure -- a pair that differs only in the last decimal place of
    a CSV export is still a redundant feature, but it is not bit-identical and
    hashing will never see it.

(3) Rosay et al. (WI-IAT 2021) list FOUR duplicated features in CIC-IDS2017:

        Average Packet Size      == Packet Length Mean
        Fwd Packet Length Mean   == Fwd Segment Size Avg
        Bwd Packet Length Mean   == Bwd Segment Size Avg
        Fwd Header Length        == Fwd Header Length.1

    Our hash found only the LAST of those four. If the other three are
    near-equal rather than exactly equal, both puzzles dissolve together and
    the release question is answered: same release, different measurement
    sensitivity. If the columns are genuinely absent or genuinely different,
    the release differs and the paper must say which one it used.

WHY EXACTNESS IS THE WRONG TEST HERE
  CICFlowMeter writes floats to a CSV with finite precision. Two features that
  are the same quantity computed by two code paths can serialise to values that
  differ by one ulp, or by a rounding step applied in one path and not the
  other. Those are redundant features by any practical definition and a
  reviewer will treat them as such, but `a.equals(b)` returns False.

  So this script reports a LADDER rather than a verdict: exact equality, then
  equality within successively looser tolerances, then the largest absolute and
  relative gap, then Pearson r. A pair that is exact at 1e-9 but not at 0 is a
  rounding artefact. A pair with r = 1.0 but a large gap is an affine relation
  (a unit change or an off-by-constant), which is redundancy of a different
  kind and worth naming separately.

Usage:
    python cic2017_rosay_check.py --path "E:/Datasets/CICIDS2017/CSVs/MachineLearningCVE"
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd

# As printed in Rosay et al., WI-IAT 2021. Matched case- and space-insensitively,
# because the CSV headers carry leading spaces and inconsistent capitalisation.
ROSAY_PAIRS = [
    ("Average Packet Size", "Packet Length Mean"),
    ("Fwd Packet Length Mean", "Avg Fwd Segment Size"),
    ("Bwd Packet Length Mean", "Avg Bwd Segment Size"),
    ("Fwd Header Length", "Fwd Header Length.1"),
]

# What the audit agent dropped as redundant on this dataset.
AUDIT_REDUNDANCY_DROPS = [
    "Avg Fwd Segment Size", "CWE Flag Count", "Fwd Header Length.1",
    "Subflow Bwd Packets", "Subflow Fwd Packets", "SYN Flag Count",
]

TOLERANCES = [0.0, 1e-12, 1e-9, 1e-6, 1e-3]


def resolve(path: str) -> list[str]:
    if os.path.isdir(path):
        f = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
    else:
        f = sorted(glob.glob(path))
    if not f:
        raise SystemExit(f"No CSV files matched: {path}")
    return f


def norm(c: str) -> str:
    return str(c).strip().lower().replace("_", " ")


def find(df: pd.DataFrame, name: str) -> str | None:
    t = norm(name)
    for c in df.columns:
        if norm(c) == t:
            return c
    return None


def compare(a: pd.Series, b: pd.Series) -> dict:
    """The tolerance ladder for one pair."""
    x = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    both = ~(np.isnan(x) | np.isnan(y))
    xv, yv = x[both], y[both]
    if xv.size == 0:
        return dict(comparable_rows=0)
    diff = np.abs(xv - yv)
    denom = np.maximum(np.abs(xv), np.abs(yv))
    rel = np.divide(diff, denom, out=np.zeros_like(diff),
                    where=denom > 0)
    out = dict(comparable_rows=int(xv.size),
               max_abs_diff=float(diff.max()),
               max_rel_diff=float(rel.max()),
               n_differing=int((diff > 0).sum()))
    for t in TOLERANCES:
        key = "exact" if t == 0.0 else f"within_{t:g}"
        out[key] = bool(np.all(diff <= t)) if t > 0 else bool(np.all(diff == 0))
    try:
        out["pearson_r"] = float(np.corrcoef(xv, yv)[0, 1])
    except Exception:
        out["pearson_r"] = float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--out", default="cic2017_rosay_check.csv")
    a = ap.parse_args()

    files = resolve(a.path)
    print("=" * 104)
    print(f"LOADING CIC-IDS2017 ({len(files)} file(s), union join)")
    print("=" * 104)
    frames = []
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        d.columns = [str(c).strip() for c in d.columns]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True, join="outer")
    print(f"  {len(df):,} rows x {df.shape[1]} columns")
    print(f"  release fingerprint: {df.shape[1]} columns  "
          f"-> {'MachineLearningCVE-like (79)' if df.shape[1] in (78, 79, 80) else 'NOT the 79-column ML CSVs'}")

    rows = []

    print("\n" + "=" * 104)
    print("ROSAY ET AL. (WI-IAT 2021) REPORTED DUPLICATE PAIRS")
    print("=" * 104)
    for na, nb in ROSAY_PAIRS:
        ca, cb = find(df, na), find(df, nb)
        if ca is None or cb is None:
            missing = [n for n, c in ((na, ca), (nb, cb)) if c is None]
            print(f"  {na}  ==  {nb}")
            print(f"      ABSENT from this release: {missing}")
            rows.append(dict(source="rosay", col_a=na, col_b=nb,
                             present=False))
            continue
        r = compare(df[ca], df[cb])
        ladder = " ".join(k.replace("within_", "<=") for k in
                          ("exact", "within_1e-12", "within_1e-09",
                           "within_1e-06", "within_0.001") if r.get(k))
        print(f"  {ca}  ==  {cb}")
        print(f"      equal: {ladder or 'NOT EVEN AT 1e-3'}")
        print(f"      max abs diff {r['max_abs_diff']:.6g}   "
              f"max rel diff {r['max_rel_diff']:.6g}   "
              f"rows differing {r['n_differing']:,}   r={r['pearson_r']:.6f}")
        rows.append(dict(source="rosay", col_a=ca, col_b=cb, present=True, **r))

    print("\n" + "=" * 104)
    print("THE AUDIT'S REDUNDANCY DROPS — WHAT IS EACH A DUPLICATE OF?")
    print("=" * 104)
    num = df.select_dtypes(include=[np.number])
    for name in AUDIT_REDUNDANCY_DROPS:
        c = find(df, name)
        if c is None:
            print(f"  {name}: ABSENT from this release")
            continue
        if c not in num.columns:
            print(f"  {c}: not numeric, skipped")
            continue
        best, best_gap = None, np.inf
        s = num[c].to_numpy(dtype=float)
        for other in num.columns:
            if other == c:
                continue
            o = num[other].to_numpy(dtype=float)
            m = ~(np.isnan(s) | np.isnan(o))
            if m.sum() == 0:
                continue
            gap = float(np.abs(s[m] - o[m]).max())
            if gap < best_gap:
                best, best_gap = other, gap
        if best is None:
            print(f"  {c}: no comparable column")
            continue
        r = compare(df[c], df[best])
        verdict = ("EXACT duplicate" if r.get("exact") else
                   "duplicate to float precision" if r.get("within_1e-09") else
                   "near-duplicate" if r.get("within_0.001") else
                   "NOT a duplicate at 1e-3")
        print(f"  {c}")
        print(f"      closest column: {best}   max abs diff {best_gap:.6g}   "
              f"r={r['pearson_r']:.6f}")
        print(f"      verdict: {verdict}")
        rows.append(dict(source="audit_drop", col_a=c, col_b=best,
                         present=True, **r))

    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)

    print("\n" + "=" * 104)
    print("WHAT TO CONCLUDE")
    print("=" * 104)
    ros = R[(R.source == "rosay") & (R.present == True)]  # noqa: E712
    if len(ros):
        exact = int(ros.get("exact", pd.Series(dtype=bool)).fillna(False).sum())
        near = int(ros.get("within_1e-09",
                           pd.Series(dtype=bool)).fillna(False).sum())
        print(f"  Rosay pairs present in this release: {len(ros)}/4")
        print(f"    exactly equal:              {exact}")
        print(f"    equal to float precision:   {near}")
        if near > exact:
            print()
            print("  The pairs Rosay reports ARE duplicates here; they are just")
            print("  not BIT-identical, so exact hashing missed them. The")
            print("  manuscript's count should be stated as duplicates to float")
            print("  precision, with the tolerance named, and the release")
            print("  question is answered: same release, stricter test.")
        elif exact == len(ros):
            print()
            print("  All present pairs are exactly equal, so the earlier hash")
            print("  should have caught them. Re-check that run before trusting")
            print("  either count.")
    absent = R[(R.source == "rosay") & (R.present == False)]  # noqa: E712
    if len(absent):
        print()
        print(f"  {len(absent)} Rosay pair(s) reference columns ABSENT here.")
        print("  That is release evidence: Rosay used the 85-column")
        print("  GeneratedLabelledFlows export, not the 79-column")
        print("  MachineLearningCVE CSVs. State which this paper used.")

    print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
