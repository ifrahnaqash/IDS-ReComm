#!/usr/bin/env python3
"""
Settles the Bot-IoT duplicate-rate discrepancy (recorded 0.0033 vs re-measured
0.0016, a factor of 2.06).

HYPOTHESIS. "Duplicate rate" admits two conventions that nobody states:

    A) rows_in_groups / n     every row belonging to a group of identical rows
    B) rows_removed   / n     only the rows a dedup step drops: one fewer per group

For groups of size g these differ by a factor of g/(g-1). So they nearly
coincide when duplicates form large groups, and approach a factor of 2 when
duplicates are mostly isolated PAIRS. Bot-IoT has the second-lowest duplicate
rate in the pool, which is exactly where pairs should dominate.

If this script shows pairs dominating Bot-IoT and ratio_A_over_B ~= 2.06, the
discrepancy is a definitional one and the paper states which convention
Table 1 uses. If it shows something else, the gap is real and needs chasing.

Run it on every dataset, not just Bot-IoT: the paper's claim is that ONE
convention is applied consistently across all eight, and this is what checks it.

USAGE
    python dup_convention_check.py --paths data_paths.json --keep-json pipeline_keep.json
    python dup_convention_check.py --paths data_paths.json --keep-json pipeline_keep.json --only Bot-IoT
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd


def canon(n: str) -> str:
    return str(n).strip().lower().replace("_", "-")


def find_label(cols, prefer=("label", "attack", "Label", "attack_cat", "type")):
    lc = {c.lower(): c for c in cols}
    for p in prefer:
        if p.lower() in lc:
            return lc[p.lower()]
    return None


def files_for(spec: str) -> list[str]:
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.csv")))
    return sorted(glob.glob(spec)) if any(c in spec for c in "*?[") else [spec]


def analyse(name: str, spec: str, keep: list[str] | None) -> dict | None:
    fs = files_for(spec)
    if not fs:
        print(f"  no files matched {spec!r}"); return None

    frames = []
    for f in fs:
        try:
            df = pd.read_csv(f, low_memory=False)
        except Exception as e:
            print(f"  could not read {os.path.basename(f)}: {e}"); continue
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    if not frames:
        return None

    cols = sorted(set().union(*(set(f.columns) for f in frames)))
    df = pd.concat([f.reindex(columns=cols) for f in frames], ignore_index=True)
    n = len(df)

    label = find_label(df.columns)
    if keep:
        want = [c for c in df.columns if c in set(keep)]
        if label and label not in want:
            want = want + [label]
        if not want:
            print(f"  keep list matched no columns; skipping"); return None
        df = df[want]

    # Hash once; both conventions are read off the same grouping.
    h = pd.util.hash_pandas_object(df, index=False)
    vc = h.value_counts()
    groups = vc[vc > 1]                       # duplicate groups only
    rows_in_groups = int(groups.sum())        # convention A
    rows_removed = int((groups - 1).sum())    # convention B
    n_groups = int(len(groups))

    rate_a = rows_in_groups / n
    rate_b = rows_removed / n
    ratio = (rate_a / rate_b) if rate_b else float("nan")

    sizes = groups.value_counts().sort_index()
    pair_groups = int(sizes.get(2, 0))
    pair_share = pair_groups / n_groups if n_groups else float("nan")
    mean_g = rows_in_groups / n_groups if n_groups else float("nan")

    print(f"  rows {n:,}   columns hashed {df.shape[1]}   label {label!r}")
    print(f"  duplicate groups          {n_groups:,}")
    print(f"  mean group size           {mean_g:.4f}")
    print(f"  groups of exactly 2       {pair_groups:,}  ({pair_share:.1%} of groups)")
    print(f"  [A] rows in groups / n    {rate_a:.6f}")
    print(f"  [B] rows removed  / n     {rate_b:.6f}")
    print(f"      ratio A/B             {ratio:.4f}   (= mean_g/(mean_g-1) = "
          f"{mean_g/(mean_g-1):.4f})" if n_groups and mean_g > 1 else "")
    if n_groups:
        top = sizes.tail(6)
        print(f"  largest group sizes       "
              + ", ".join(f"{int(s)}x{int(c)}" for s, c in top.items()))
    return dict(dataset=name, rows=n, columns_hashed=df.shape[1], groups=n_groups,
                mean_group_size=mean_g, pair_groups=pair_groups,
                pair_share_of_groups=pair_share, rate_rows_in_groups=rate_a,
                rate_rows_removed=rate_b, ratio_a_over_b=ratio)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True, help="data_paths.json")
    ap.add_argument("--keep-json", help="pipeline_keep.json -- pins the modelled feature set")
    ap.add_argument("--only", nargs="*", help="limit to these dataset keys")
    ap.add_argument("--out", default="dup_convention_check.csv")
    a = ap.parse_args()

    paths = json.load(open(a.paths))
    keeps = json.load(open(a.keep_json)) if a.keep_json else {}
    keeps = {canon(k): v for k, v in keeps.items()}

    targets = list(paths)
    if a.only:
        want = {canon(x) for x in a.only}
        targets = [t for t in targets if canon(t) in want]
        if not targets:
            sys.exit(f"ABORT: --only matched nothing. keys present: {sorted(paths)}")

    rows = []
    recorded = {"nsl-kdd": 0.000081, "unsw-nb15": 0.397605, "cic-ids2017": 0.108940,
                "cse-cic-ids2018": 0.261408, "bot-iot": 0.003337, "ton-iot": 0.130125,
                "hikari-2021": 0.065477, "ciciot2023": 0.510379}

    for t in targets:
        print("=" * 100); print(t); print("=" * 100)
        r = analyse(t, paths[t], keeps.get(canon(t)))
        if r:
            rec = recorded.get(canon(t))
            if rec is not None:
                da = abs(r["rate_rows_in_groups"] - rec)
                db = abs(r["rate_rows_removed"] - rec)
                which = "A (rows in groups)" if da < db else "B (rows removed)"
                print(f"  recorded {rec:.6f}  ->  closer to convention {which}"
                      f"   |A-rec| {da:.6f}   |B-rec| {db:.6f}")
                r["recorded"] = rec; r["closer_convention"] = which
            rows.append(r)
        print()

    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(a.out, index=False)
        print("=" * 100); print("SUMMARY"); print("=" * 100)
        show = ["dataset", "groups", "mean_group_size", "pair_share_of_groups",
                "rate_rows_in_groups", "rate_rows_removed", "ratio_a_over_b"]
        if "recorded" in out.columns:
            show += ["recorded", "closer_convention"]
        pd.set_option("display.width", 220)
        print(out[show].to_string(index=False))
        print(f"\n  Written: {a.out}")
        print("\n  If one convention is closer for ALL eight datasets, that is the")
        print("  one to state in the paper. If the closer convention differs by")
        print("  dataset, the recorded rates were not produced consistently and")
        print("  the column must be regenerated from one of them.")


if __name__ == "__main__":
    main()
