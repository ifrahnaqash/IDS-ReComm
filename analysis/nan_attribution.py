"""
Which columns cause rows to be dropped for NaN/inf, and what is the label
distribution of the dropped rows?

Context: on CSE-CIC-IDS2018 the preparation step removed 8,343,648 of
16,232,943 rows (51.4%) as NaN/inf, against only 85,622 duplicates. The
removal was not class-neutral: attack prevalence fell from 16.91% to 7.38%,
implying roughly 79% of attack rows were deleted. This script establishes
which columns are responsible and whether the loss is concentrated in the
attack class.

Reads the data once and trains nothing.

Usage:
    python3 nan_attribution.py <dir-or-csv> <label-col> <benign-token> [--sample N]

Example:
    python3 nan_attribution.py \\
        /home/scratch-scholars/2022phacse007/CSE-CIC-IDS2018/CSVs Label Benign \\
        --sample 4000000
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if len(sys.argv) < 4:
    sys.exit(__doc__)

path = Path(sys.argv[1])
label_col = sys.argv[2]
benign_token = sys.argv[3].strip().upper()
sample = None
if "--sample" in sys.argv:
    sample = int(sys.argv[sys.argv.index("--sample") + 1])

if not path.exists():
    sys.exit(f"{path} does not exist")

# ── load, union of columns across shards ─────────────────────────────────────
if path.is_dir():
    files = sorted(path.glob("*.csv"))
    print(f"Reading {len(files)} shards from {path}")
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files],
                   ignore_index=True, sort=False)
else:
    df = pd.read_csv(path, low_memory=False)
print(f"Rows: {len(df):,}   columns: {df.shape[1]}")

if sample and len(df) > sample:
    df = df.sample(n=sample, random_state=42).reset_index(drop=True)
    print(f"Subsampled to {len(df):,} rows")

if label_col not in df.columns:
    sys.exit(f"label column {label_col!r} not found. Columns: {list(df.columns)[:40]}")

bad = df[label_col].astype(str).str.strip().str.lower() == label_col.strip().lower()
if bad.any():
    print(f"Removed {int(bad.sum())} header-artefact rows")
    df = df[~bad].reset_index(drop=True)

y = (df[label_col].astype(str).str.strip().str.upper() != benign_token).astype(int)
X = df.drop(columns=[label_col])
del df

# numeric-looking text -> numeric, as the runner does
for c in X.select_dtypes(include="object").columns:
    conv = pd.to_numeric(X[c], errors="coerce")
    if conv.notna().mean() > 0.95:
        X[c] = conv
num = X.select_dtypes(include=[np.number])

n = len(X)
print(f"\nAttack prevalence BEFORE any filtering: {y.mean():.4f}"
      f"   ({int(y.sum()):,} attack / {int((1-y).sum()):,} benign)")

# ── per-column non-finite counts ─────────────────────────────────────────────
print("\n" + "=" * 78)
print("COLUMNS CONTAINING NaN OR inf")
print("=" * 78)
rows = []
for c in num.columns:
    v = num[c].to_numpy(dtype="float64", copy=False)
    nan_n = int(np.isnan(v).sum())
    pinf = int(np.isposinf(v).sum())
    ninf = int(np.isneginf(v).sum())
    if nan_n or pinf or ninf:
        bad_mask = ~np.isfinite(v)
        atk_share = float(y.to_numpy()[bad_mask].mean()) if bad_mask.any() else 0.0
        rows.append(dict(column=c, nan=nan_n, pos_inf=pinf, neg_inf=ninf,
                         total_bad=nan_n + pinf + ninf,
                         pct_of_rows=round(100 * (nan_n + pinf + ninf) / n, 3),
                         attack_share_of_bad=round(atk_share, 4)))
if not rows:
    print("None. No rows would be dropped by the NaN/inf filter.")
    sys.exit(0)
rep = pd.DataFrame(rows).sort_values("total_bad", ascending=False)
pd.set_option("display.width", 200)
print(rep.to_string(index=False))
print("\nattack_share_of_bad: fraction of that column's non-finite rows that are "
      "attack.\n  Overall attack prevalence is "
      f"{y.mean():.4f}; a materially higher share means the filter is "
      "class-selective.")

# ── what the runner's filter actually removes ────────────────────────────────
finite = np.isfinite(num.to_numpy(dtype="float64", copy=False))
keep_all = finite.all(axis=1)
dropped = ~keep_all

print("\n" + "=" * 78)
print("EFFECT OF THE 'DROP ROW IF ANY COLUMN IS NON-FINITE' RULE")
print("=" * 78)
print(f"rows dropped        {int(dropped.sum()):>12,}   ({100*dropped.mean():.2f}%)")
print(f"  of which attack   {int(y[dropped].sum()):>12,}")
print(f"  of which benign   {int((1-y[dropped]).sum()):>12,}")
atk_before, atk_after = int(y.sum()), int(y[keep_all].sum())
ben_before, ben_after = int((1-y).sum()), int((1-y)[keep_all].sum())
print(f"\nattack  {atk_before:>12,} -> {atk_after:>12,}   "
      f"removed {100*(1-atk_after/max(atk_before,1)):5.1f}%")
print(f"benign  {ben_before:>12,} -> {ben_after:>12,}   "
      f"removed {100*(1-ben_after/max(ben_before,1)):5.1f}%")
print(f"\nprevalence  {y.mean():.4f} -> {y[keep_all].mean():.4f}")

# ── how many rows are only LIGHTLY affected ──────────────────────────────────
bad_per_row = (~finite).sum(axis=1)
print("\n" + "=" * 78)
print("HOW BROKEN ARE THE DROPPED ROWS?")
print("=" * 78)
print(f"total numeric columns: {num.shape[1]}")
for k in [1, 2, 3, 5, 10]:
    m = bad_per_row >= k
    print(f"  rows with >= {k:2d} non-finite column(s): {int(m.sum()):>12,}  "
          f"({100*m.mean():5.2f}%)   attack share {float(y[m].mean()) if m.any() else 0:.4f}")
print("\nIf nearly all dropped rows have only one or two non-finite columns, they "
      "are\nnot broken records: they are valid flows whose rate columns divided by "
      "a\nzero duration. Imputing those columns preserves the rows.")

# ── is zero duration the cause? ──────────────────────────────────────────────
dur = next((c for c in num.columns if c.strip().lower() in
            {"flow duration", "flow_duration", "duration", "dur"}), None)
if dur is not None:
    z = num[dur].to_numpy(dtype="float64", copy=False) == 0
    print("\n" + "=" * 78)
    print(f"ZERO-DURATION FLOWS  (column {dur!r})")
    print("=" * 78)
    print(f"rows with duration == 0: {int(z.sum()):,}  ({100*z.mean():.2f}%)   "
          f"attack share {float(y.to_numpy()[z].mean()) if z.any() else 0:.4f}")
    overlap = (z & dropped.to_numpy()).sum() if hasattr(dropped, "to_numpy") else (z & dropped).sum()
    print(f"of the dropped rows, {int(overlap):,} have duration == 0 "
          f"({100*overlap/max(int(dropped.sum()),1):.1f}% of drops)")
