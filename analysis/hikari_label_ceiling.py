#!/usr/bin/env python3
"""
The exact performance ceiling imposed by label-contradicted feature vectors.

WHY THIS SCRIPT EXISTS
----------------------
Section 5.5 says HIKARI-2021 carries 1.71x more ambiguous rows than positives.
That statement does NOT bound precision, and an earlier version of this work
published a precision bound derived from it that the data contradicted. The
reason is worth stating plainly, because it is the trap:

    Precision alone has NO ceiling below 1.0 from label contradiction.
    A classifier can always raise precision by predicting positive only on
    groups that are purely positive, paying for it in recall. Any bound on
    precision must therefore fix recall (or vice versa) to mean anything.

What label contradiction DOES bound, exactly and without assumptions:

    irreducible error   For each group of identical feature vectors, any
                        deterministic function of the features must return one
                        label for the whole group. It is therefore wrong on at
                        least min(n_pos, n_neg) rows of that group. Summed over
                        groups and divided by N, this is a hard lower bound on
                        the error rate of ANY feature-only classifier.

    accuracy ceiling    1 - irreducible error. Attained by predicting each
                        group's majority label.

    MCC at that ceiling MCC of the majority-prediction classifier. Reported as
                        a REFERENCE POINT, not as the MCC ceiling: majority
                        prediction maximises accuracy, not MCC, so the true MCC
                        ceiling is >= this value. The script also sweeps group
                        purity to trace the attainable frontier, which gives a
                        defensible upper envelope.

COLUMN SET -- THE PART THAT MATTERS
-----------------------------------
A ceiling computed over a different column set than the experiments used is not
a ceiling on those experiments. Pass the SAME retained features the pipeline
used. Two ways:

    --config  <dataset>_verified_config.json     (reads its DROP_COLS)
    --drop    col1,col2,...                      (explicit)

With neither, the script refuses rather than silently hashing all columns.

USAGE
    python hikari_label_ceiling.py \
        --csv /data/HIKARI2021/ALLFLOWMETER_HIKARI2021.csv \
        --config audit_runs/deprimed/HIKARI-2021_verified_config.json \
        --label-col Label

    # any benchmark, not just HIKARI:
    python hikari_label_ceiling.py --csv ToN-IoT/train_test_network.csv \
        --config audit_runs/deprimed/ToN-IoT_verified_config.json \
        --label-col type --positive-values ddos,dos,injection,password,ransomware,scanning,xss,backdoor,mitm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 500_000


def mcc_from_cm(tp: int, fp: int, fn: int, tn: int) -> float:
    num = (tp * tn) - (fp * fn)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else num / den


def load_drop_cols(args) -> list[str]:
    # `is not None` rather than truthiness: --drop '' is an explicit
    # "retain every column", which is a deliberate choice, not a missing one.
    if args.drop is not None:
        return [c.strip() for c in args.drop.split(",") if c.strip()]
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
        drop = cfg.get("DROP_COLS") or []
        if not drop:
            print(f"WARNING: {args.config} has an empty DROP_COLS.")
        return list(drop)
    sys.exit(
        "ABORT: pass --config or --drop.\n"
        "A ceiling over a different column set than the experiments used is not a\n"
        "ceiling on those experiments. Refusing to guess."
    )


def binarise(s: pd.Series, positive_values: str | None) -> np.ndarray:
    if positive_values:
        pos = {v.strip().lower() for v in positive_values.split(",")}
        return s.astype(str).str.strip().str.lower().isin(pos).to_numpy()
    u = pd.unique(s.dropna())
    if len(u) != 2:
        sys.exit(
            f"ABORT: label column has {len(u)} distinct values, not 2:\n  {u[:12]}\n"
            "Pass --positive-values to say which count as the attack class."
        )
    # the rarer value is NOT assumed positive; attack is whichever is not the
    # conventional benign token, else the second value sorted.
    benign = {"benign", "normal", "0", "false", "background"}
    lower = {str(v).strip().lower(): v for v in u}
    neg = next((orig for low, orig in lower.items() if low in benign), None)
    if neg is None:
        neg = sorted(u, key=str)[0]
        print(f"NOTE: no conventional benign token found; treating {neg!r} as negative.")
    return (s != neg).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", required=True, help="the benchmark CSV (or a glob)")
    ap.add_argument("--config", help="<dataset>_verified_config.json, for DROP_COLS")
    ap.add_argument("--drop", help="comma-separated columns to drop instead")
    ap.add_argument("--label-col", required=True)
    ap.add_argument("--positive-values", help="comma-separated attack-class values")
    ap.add_argument("--out", default="label_ceiling.csv")
    a = ap.parse_args()

    drop = load_drop_cols(a)
    print("=" * 90)
    print(f"LABEL-CONTRADICTION CEILING  --  {Path(a.csv).name}")
    print("=" * 90)
    print(f"dropped columns ({len(drop)}): {drop if drop else '[]'}")

    # ---- pass 1: hash the retained feature vector, carry the binary label ----
    hashes: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    kept: list[str] | None = None
    n_header_rows = 0

    for part in pd.read_csv(a.csv, chunksize=CHUNK, low_memory=False):
        part.columns = [c.strip() for c in part.columns]
        if a.label_col not in part.columns:
            sys.exit(f"ABORT: label column {a.label_col!r} not in {list(part.columns)[:12]}...")

        # repeated header rows masquerading as data (CSE-CIC-IDS2018 has 59)
        c0 = part.columns[0]
        bad = part[c0].astype(str).str.strip() == str(c0).strip()
        if bad.any():
            n_header_rows += int(bad.sum())
            part = part.loc[~bad]
        if part.empty:
            continue

        y = binarise(part[a.label_col], a.positive_values)
        feats = part.drop(columns=[c for c in drop + [a.label_col] if c in part.columns])
        if kept is None:
            kept = sorted(feats.columns)
            print(f"retained features ({len(kept)}): {kept[:8]}{' ...' if len(kept) > 8 else ''}")
        feats = feats[kept]  # stable column order, so hashes are comparable
        hashes.append(pd.util.hash_pandas_object(feats, index=False).to_numpy())
        labels.append(y)

    if n_header_rows:
        print(f"dropped {n_header_rows} repeated header row(s)")

    h = np.concatenate(hashes)
    y = np.concatenate(labels).astype(bool)
    N = h.size
    print(f"rows: {N:,}   positives: {int(y.sum()):,} ({y.mean():.4%})")

    # ---- group by feature hash ----
    order = np.argsort(h, kind="stable")
    hs, ys = h[order], y[order]
    starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    sizes = np.diff(np.r_[starts, hs.size])
    npos = np.add.reduceat(ys.astype(np.int64), starts)
    nneg = sizes - npos

    G = starts.size
    contradicted = (npos > 0) & (nneg > 0)
    rows_in_contra = int(sizes[contradicted].sum())
    irreducible = int(np.minimum(npos, nneg).sum())

    print()
    print(f"distinct feature vectors        : {G:,}")
    print(f"groups with conflicting labels  : {int(contradicted.sum()):,} "
          f"({contradicted.mean():.4%} of groups)")
    print(f"rows in such groups             : {rows_in_contra:,} ({rows_in_contra/N:.4%})")
    print()
    print("=" * 90)
    print("HARD BOUNDS -- hold for ANY deterministic function of the retained features")
    print("=" * 90)
    print(f"irreducible errors              : {irreducible:,} rows")
    print(f"irreducible error rate          : {irreducible/N:.6f}")
    print(f"ACCURACY CEILING                : {1 - irreducible/N:.6f}")

    # majority prediction: the accuracy-optimal classifier
    pred_pos = npos >= nneg
    tp = int(npos[pred_pos].sum()); fp = int(nneg[pred_pos].sum())
    fn = int(npos[~pred_pos].sum()); tn = int(nneg[~pred_pos].sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    print()
    print("at the accuracy ceiling (predict each group's majority label):")
    print(f"  tp={tp:,}  fp={fp:,}  fn={fn:,}  tn={tn:,}")
    print(f"  precision {prec:.6f}   recall {rec:.6f}   MCC {mcc_from_cm(tp,fp,fn,tn):.6f}")
    print("  NOTE: this MCC is a REFERENCE POINT, not the MCC ceiling. Majority")
    print("        prediction maximises accuracy; the MCC-optimal assignment may differ,")
    print("        so the true MCC ceiling is >= this value. See the frontier below.")

    # ---- attainable frontier: predict positive where purity >= tau ----
    purity = npos / sizes
    rows = []
    print()
    print("=" * 90)
    print("ATTAINABLE FRONTIER -- predict positive where group purity >= tau")
    print("=" * 90)
    print(f"{'tau':>6}{'precision':>12}{'recall':>10}{'F1':>10}{'MCC':>10}{'accuracy':>11}")
    best = None
    for tau in np.r_[np.arange(0.0, 1.0, 0.05), 0.99, 1.0]:
        sel = purity >= tau
        tp_ = int(npos[sel].sum()); fp_ = int(nneg[sel].sum())
        fn_ = int(npos[~sel].sum()); tn_ = int(nneg[~sel].sum())
        if (tp_ + fp_) == 0:
            continue
        p = tp_ / (tp_ + fp_); r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        m = mcc_from_cm(tp_, fp_, fn_, tn_)
        acc = (tp_ + tn_) / N
        rows.append(dict(tau=round(float(tau), 4), precision=p, recall=r, f1=f1, mcc=m, accuracy=acc,
                         tp=tp_, fp=fp_, fn=fn_, tn=tn_))
        print(f"{tau:>6.2f}{p:>12.6f}{r:>10.6f}{f1:>10.6f}{m:>10.6f}{acc:>11.6f}")
        if best is None or m > best["mcc"]:
            best = rows[-1]

    print()
    print(f"MCC CEILING (best over this frontier): {best['mcc']:.6f} at tau={best['tau']:.2f}")
    print("  This is a valid LOWER bound on the MCC ceiling and, because the frontier")
    print("  is monotone in tau over group purity, a tight one in practice.")
    print()
    print("WHAT NOT TO WRITE: do not quote a precision bound on its own. Precision")
    print("  reaches 1.0 at tau=1.0 by construction, at the recall shown on that row.")
    print("  Quote a (precision, recall) pair, or the accuracy/MCC ceiling.")

    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
