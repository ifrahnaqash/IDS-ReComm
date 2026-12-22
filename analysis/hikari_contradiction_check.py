#!/usr/bin/env python3
"""Settle the HIKARI-2021 contradiction figures. Version 2.

Version 1 was wrong. HIKARI ships TWO label columns, `Label` (binary) and
`traffic_category` (multi-class). v1 used `Label` and left `traffic_category`
among the features, where it determines `Label` almost perfectly, so no two
feature-identical rows could ever disagree and every column set returned zero
contradictions. That zero was an artefact of the script.

v2 drops every label-derived column from the feature set, and reports the
statistics under BOTH binary label definitions, because this file's `Label`
gives 37,696 positive rows while the manuscript reports 40,160.

    python hikari_contradiction_check.py --csv /path/to/ALLFLOWMETER_HIKARI2021.csv
"""
from __future__ import annotations
import argparse
import sys

import pandas as pd

# every column that is a label, derived from one, or an identifier
LABEL_COLS = ["Label", "label", "traffic_category", "Attack", "attack",
              "attack_cat", "category", "subcategory"]
INDEX_COLS = ["Unnamed: 0", "Unnamed: 0.1"]
ID_COLS = ["uid"]
NET_COLS = ["originh", "originp", "responh", "responp"]


def describe(df: pd.DataFrame, feat: list[str], y: pd.Series, name: str) -> None:
    sub = df[feat].copy()
    sub["__y"] = y.to_numpy()
    g = sub.groupby(feat, dropna=False, observed=True)["__y"]
    nunq, size = g.nunique(), g.size()

    contradicted_groups = int((nunq > 1).sum())
    rows_contradicted = int(size[nunq > 1].sum())
    dup_groups = int((size > 1).sum())
    rows_in_dups = int(size[size > 1].sum())

    def minority(s: pd.Series) -> int:
        vc = s.value_counts()
        return int(vc.iloc[1:].sum()) if len(vc) > 1 else 0
    irreducible = int(g.apply(minority).sum())

    n = len(df)
    print(f"\n    -- {name}  ({len(feat)} features)")
    print(f"       distinct feature vectors   {len(size):,}")
    print(f"       GROUPS with >1 label       {contradicted_groups:,}"
          f"      <- compare 34,246")
    print(f"       ROWS in those groups       {rows_contradicted:,}"
          f"      <- compare 69,336 / 68,485 / 64,030  ({100*rows_contradicted/n:.2f}%)")
    print(f"       rows a dedup step removes  {rows_in_dups - dup_groups:,}"
          f"      ({100*(rows_in_dups-dup_groups)/n:.2f}%)")
    print(f"       irreducible errors         {irreducible:,}"
          f"      <- compare 34,336")
    print(f"       accuracy ceiling           {1 - irreducible/n:.6f}"
          f"      <- compare 0.9382")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()

    df = pd.read_csv(a.csv, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    n = len(df)
    print(f"loaded {a.csv}\n  shape {n:,} x {df.shape[1]}")

    present = lambda c: [x for x in c if x in df.columns]
    lab = present(LABEL_COLS)
    print(f"\n  label-derived columns present: {lab}")
    print(f"  index columns present:         {present(INDEX_COLS)}")
    print(f"  identifier columns present:    {present(ID_COLS)}")
    print(f"  network columns present:       {present(NET_COLS)}")
    if not lab:
        sys.exit("no label column found")

    # candidate binary labels
    labels: list[tuple[str, pd.Series]] = []
    if "Label" in df.columns:
        labels.append(("Label == 1", (df["Label"] != 0).astype(int)))
    if "traffic_category" in df.columns:
        vc = df["traffic_category"].astype(str)
        print(f"\n  traffic_category values and counts:")
        for v, c in vc.value_counts().items():
            print(f"    {str(v)[:40]:42s} {c:>9,}")
        benign = {"Benign", "benign", "Background", "background"}
        labels.append((
            "traffic_category not in {Benign, Background}",
            (~vc.isin(benign)).astype(int)))
        labels.append((
            "traffic_category != Benign  (Background counted as attack)",
            (vc != "Benign").astype(int)))

    print(f"\n  positive-class counts under each candidate label:")
    for nm, y in labels:
        print(f"    {nm:58s} {int(y.sum()):>9,}   prevalence {y.mean():.4f}")
    print(f"    {'manuscript reports':58s} {40160:>9,}   prevalence 0.0723")

    # feature sets, all with every label-derived column removed
    base = [c for c in df.columns if c not in LABEL_COLS]
    sets = [
        ("full released schema minus labels", base),
        ("minus indices and uid (ACE set)",
         [c for c in base if c not in INDEX_COLS + ID_COLS]),
        ("minus indices, uid, originh/p, responh/p (audit set)",
         [c for c in base if c not in INDEX_COLS + ID_COLS + NET_COLS]),
    ]

    for nm, y in labels:
        print(f"\n{'='*72}\n  LABEL: {nm}   ({int(y.sum()):,} positive)\n{'='*72}")
        for sname, feat in sets:
            if feat:
                describe(df, feat, y, sname)

    print(f"\n{'='*72}")
    print("  The manuscript's 34,246 is a GROUP count and 69,336 a ROW count.")
    print("  The ACE README calls 34,246 a flow count. Whichever label and")
    print("  column set reproduces 34,246 groups settles which description is")
    print("  right; if a set gives 34,246 ROWS instead, the manuscript is wrong.")


if __name__ == "__main__":
    main()
