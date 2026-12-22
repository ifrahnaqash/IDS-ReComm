#!/usr/bin/env python3
"""Check HIKARI-2021's Table 1 row against the file, on the exact 81-feature set.

The frozen audit drops six columns and keeps originp / responp:
    traffic_category, uid, originh, responh, Unnamed: 0, Unnamed: 0.1
so 88 - 6 - 1 label = 81 modelled features. Earlier checks used 79 by also
dropping the two ports, which is why their de-duplication figures did not line
up with the manuscript.

Three questions, answered on that one column set:

  1. How many positive rows does the file hold, before and after de-duplication?
     The manuscript reports 40,160 and a prevalence of 0.0723. The file appears
     to hold 37,696. If prevalence is measured on the post-dedup partition, the
     post-dedup figures should land on 0.0723.
  2. What is the de-duplication rate? Table 1 says 0.0655, Table 2 says 36,358
     rows removed.
  3. How many rows sit in label-contradicted groups? Table 1 says 68,485,
     Section 5.6 says 69,336, and both now refer to the same 81 features.

    python hikari_table1_check.py --csv .../ALLFLOWMETER_HIKARI2021.csv
"""
from __future__ import annotations
import argparse

import numpy as np
import pandas as pd

DROP = ["traffic_category", "uid", "originh", "responh",
        "Unnamed: 0", "Unnamed: 0.1"]
LABEL = "Label"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()

    df = pd.read_csv(a.csv, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    n = len(df)

    missing = [c for c in DROP + [LABEL] if c not in df.columns]
    if missing:
        raise SystemExit(f"columns not found: {missing}")

    feat = [c for c in df.columns if c not in DROP + [LABEL]]
    y = (df[LABEL] != 0).to_numpy()
    print(f"rows {n:,}   dropped {len(DROP)}   modelled features {len(feat)}"
          f"   (Table 1 says 81)")

    print("\n--- 1. positive class ---")
    print(f"  positives, whole file          {int(y.sum()):,}"
          f"   prevalence {y.mean():.6f}")
    print(f"  manuscript Section 5.6 says    40,160    prevalence 0.0723")

    # de-duplicate on the modelled features plus the label, as Section 3.4 does
    key = df[feat + [LABEL]]
    dup_mask = key.duplicated(keep="first").to_numpy()
    removed = int(dup_mask.sum())
    kept = ~dup_mask
    y_kept = y[kept]
    print(f"\n--- 2. de-duplication, modelled features plus label ---")
    print(f"  rows removed                   {removed:,}"
          f"   rate {removed/n:.6f}")
    print(f"  manuscript Table 1 / Table 2   36,358    rate 0.0655")
    print(f"  rows remaining                 {int(kept.sum()):,}")
    print(f"  positives after dedup          {int(y_kept.sum()):,}"
          f"   prevalence {y_kept.mean():.6f}")
    print(f"  -> if this prevalence is 0.0723, Table 1 is right and only")
    print(f"     Section 5.6's row count of 40,160 is wrong.")

    print(f"\n--- 3. label-contradicted groups, modelled features only ---")
    sub = df[feat].copy()
    sub["__y"] = y
    g = sub.groupby(feat, dropna=False, observed=True)["__y"]
    nunq, size = g.nunique(), g.size()
    groups = int((nunq > 1).sum())
    rows = int(size[nunq > 1].sum())

    def minority(s: pd.Series) -> int:
        vc = s.value_counts()
        return int(vc.iloc[1:].sum()) if len(vc) > 1 else 0
    irr = int(g.apply(minority).sum())

    print(f"  distinct feature vectors       {len(size):,}")
    print(f"  contradicted groups            {groups:,}"
          f"     (Section 5.6: 34,246)")
    print(f"  rows in those groups           {rows:,}"
          f"     (Table 1: 68,485 | Section 5.6: 69,336)")
    print(f"  as a fraction of the file      {rows/n:.6f}"
          f"     (Section 5.6: 0.1233)")
    print(f"  irreducible errors             {irr:,}"
          f"     (Section 5.6: 34,336)")
    print(f"  accuracy ceiling               {1-irr/n:.6f}"
          f"     (Section 5.6: 0.9382)")

    print(f"\n--- the ratio Section 5.6 reports as 1.71 to one ---")
    print(f"  rows in contradicted groups / positives")
    print(f"    using the file's positives       {rows}/{int(y.sum())}"
          f" = {rows/max(int(y.sum()),1):.3f}")
    print(f"    using the manuscript's 40,160    {rows}/40160"
          f" = {rows/40160:.3f}")
    print(f"    manuscript states                1.71")


if __name__ == "__main__":
    main()
