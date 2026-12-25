#!/usr/bin/env python3
"""Oracle and worst-case donor choice under leave-one-dataset-out.

The manuscript reports a mean oracle-donor regret of 0.0038 and a worst-donor
regret of 0.0686, but no released file contains either number. This script
computes both, reusing lodo.py's own functions so the result is identical by
construction to the nearest-neighbour arm it is compared against.

Place next to lodo.py, recommend.py and dataset_properties.csv, then:

    python oracle_donor.py --kb kb/kb_configs.csv --props dataset_properties.csv --goal G5

Writes oracle_donor_G5.csv and prints the means.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# recommend.py lives in ../recommendation_engine and dataset_properties.csv and
# kb_configs.csv in ../knowledge_base, so both are added here. Without this the
# script cannot run from the repository as laid out.
_here = Path(__file__).resolve().parent
for _p in (_here, _here.parent / "recommendation_engine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from recommend import GOALS, CONSTRAINED, validity_gate, stage_b  # noqa: E402
from lodo import dataset_vectors, config_key, lookup, best_available  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/kb_configs.csv")
    ap.add_argument("--props", default="dataset_properties.csv")
    ap.add_argument("--goal", default="G5")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for f in (a.kb, a.props):
        if not Path(f).exists():
            sys.exit(f"{f} does not exist")

    cfg = pd.read_csv(a.kb)
    props = pd.read_csv(a.props)
    valid, _ = validity_gate(cfg)
    vecs = dataset_vectors(valid, props)
    datasets = sorted(valid.dataset.unique())

    label = GOALS[a.goal][0] if a.goal in GOALS else CONSTRAINED[a.goal][0]
    print("=" * 96)
    print(f"DONOR-CHOICE ENVELOPE   goal: {a.goal} ({label})")
    print("=" * 96)
    print("For each held-out dataset, every one of the other seven is tried as")
    print("donor. Oracle = the best of those; worst = the worst of those.")
    print("The nearest-neighbour column is lodo.py's recommender, for reference.\n")

    rows = []
    for held in datasets:
        train = valid[valid.dataset != held]
        target = valid[valid.dataset == held]
        oracle_mcc = float(target["mcc_mean"].max())

        winners = {}
        for ds in train.dataset.unique():
            t = stage_b(train, ds, a.goal, top=1)
            if not t.empty:
                winners[ds] = config_key(t.iloc[0])
        if not winners:
            continue

        # regret of transferring each donor's winning configuration
        regrets: dict[str, float] = {}
        for ds, key in winners.items():
            mcc = lookup(target, key)
            if mcc is None:
                mcc = best_available(target, key[0])
            if mcc is None:
                continue
            regrets[ds] = oracle_mcc - float(mcc)
        if not regrets:
            continue

        best_ds = min(regrets, key=regrets.get)
        worst_ds = max(regrets, key=regrets.get)

        nn = np.nan
        nn_ds = ""
        if held in vecs.index:
            dists = {ds: float(np.linalg.norm(vecs.loc[held] - vecs.loc[ds]))
                     for ds in winners}
            nn_ds = min(dists, key=dists.get)
            nn = regrets.get(nn_ds, np.nan)

        rows.append({
            "held_out": held,
            "oracle_mcc": round(oracle_mcc, 4),
            "oracle_donor": best_ds,
            "oracle_regret": round(regrets[best_ds], 6),
            "worst_donor": worst_ds,
            "worst_regret": round(regrets[worst_ds], 6),
            "nearest_donor": nn_ds,
            "nearest_regret": round(nn, 6) if nn == nn else np.nan,
            "n_donors_scored": len(regrets),
        })
        print(f"  {held:18s} oracle {regrets[best_ds]:.6f} via {best_ds:18s}"
              f" worst {regrets[worst_ds]:.6f} via {worst_ds:18s}"
              f" nearest {nn:.6f} via {nn_ds}")

    R = pd.DataFrame(rows)
    out = a.out or f"oracle_donor_{a.goal}.csv"
    R.to_csv(out, index=False)

    print("\n" + "-" * 96)
    print(f"  mean oracle-donor regret   {R.oracle_regret.mean():.6f}"
          f"   (manuscript: 0.0038)")
    print(f"  mean worst-donor regret    {R.worst_regret.mean():.6f}"
          f"   (manuscript: 0.0686)")
    print(f"  mean nearest-neighbour     {R.nearest_regret.mean():.6f}"
          f"   (manuscript: 0.019650)")
    print(f"\n  written to {out}")
    print("\n  If the nearest-neighbour mean does not reproduce 0.019650, the")
    print("  inputs differ from the ones lodo_G5.csv was produced with and the")
    print("  other two means should not be trusted either.")


if __name__ == "__main__":
    main()
