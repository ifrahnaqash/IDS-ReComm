"""
Why does Average Packet Size differ from Packet Length Mean in CIC-IDS2017?

Rosay et al. (WI-IAT 2021) list the pair as duplicated. On the 79-column
MachineLearningCVE release it is not: 2,473,618 of 2,830,743 rows differ, by
up to 1228, with Pearson r = 0.99779. The largest RELATIVE difference is
exactly 1/3.

A ratio of exactly 1/3 is what an n versus n+1 denominator produces on a
two-packet flow (sum/2 against sum/3), and an off-by-one packet count is the
defect family Rosay et al. document for other CICFlowMeter features. If that
is the mechanism, then for every row

    Average Packet Size / Packet Length Mean  ==  (n + 1) / n

where n is the flow's total packet count. This script tests that identity on
every row instead of inspecting a few.

Usage:
    python cic2017_avg_packet_size_check.py --path "E:/Datasets/CICIDS2017/CSVs/MachineLearningCVE"
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def col(df: pd.DataFrame, name: str) -> str:
    t = name.strip().lower()
    for c in df.columns:
        if str(c).strip().lower() == t:
            return c
    raise SystemExit(f"column {name!r} not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    a = ap.parse_args()

    files = (sorted(glob.glob(os.path.join(a.path, "**", "*.csv"), recursive=True))
             if os.path.isdir(a.path) else sorted(glob.glob(a.path)))
    if not files:
        raise SystemExit(f"No CSV files matched: {a.path}")
    want = ["Average Packet Size", "Packet Length Mean",
            "Total Fwd Packets", "Total Backward Packets"]
    frames = []
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        d.columns = [str(c).strip() for c in d.columns]
        frames.append(d[[col(d, w) for w in want]])
    df = pd.concat(frames, ignore_index=True)
    df.columns = ["aps", "plm", "fwd", "bwd"]
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    n = df.fwd + df.bwd

    print(f"rows: {len(df):,}")
    differ = df[(df.aps - df.plm).abs() > 1e-9]
    print(f"rows where the two columns differ: {len(differ):,} "
          f"({len(differ) / len(df):.2%})")

    ok = (df.plm > 0) & (n > 0)
    ratio = df.aps[ok] / df.plm[ok]
    n_ok = n[ok]

    print("\nobserved ratio Average Packet Size / Packet Length Mean, by "
          "total packet count:")
    print(f"  {'packets':>8s} {'rows':>10s} {'median ratio':>13s} "
          f"{'(n+1)/n':>9s} {'n/(n-1)':>9s}")
    for k in (1, 2, 3, 4, 5, 10, 20, 50):
        m = n_ok == k
        if m.sum() == 0:
            continue
        down = f"{k / (k - 1):.4f}" if k > 1 else "   n/a"
        print(f"  {k:>8d} {int(m.sum()):>10,} {ratio[m].median():>13.4f} "
              f"{(k + 1) / k:>9.4f} {down:>9s}")

    for name, pred in (("(n+1)/n", (n_ok + 1) / n_ok),
                       ("n/(n+1)", n_ok / (n_ok + 1)),
                       ("n/(n-1)", n_ok / (n_ok - 1).where(n_ok > 1))):
        hit = (ratio - pred).abs() < 1e-3
        print(f"\n  rows matching ratio == {name} to 1e-3: "
              f"{int(hit.sum()):,} of {len(ratio):,} ({hit.mean():.2%})")

    print("\nIf one of the three identities holds on nearly every row, the two")
    print("columns are the same quantity computed with packet counts that")
    print("differ by one, which is a tool defect and not a duplication. If")
    print("none holds, report the pair as distinct in this release and leave")
    print("the mechanism unstated.")


if __name__ == "__main__":
    main()
