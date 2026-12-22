"""
Major Comment 4: "goal weights are fixed with no sensitivity analysis; the
manuscript should perturb the weights and report how often the Top-3 changes."

Two separate weightings are exposed, so both are perturbed:

  STAGE A  the six suitability weights that order the DATASETS
  STAGE B  the mixing weights inside each weighted-sum goal profile that order
           the CONFIGURATIONS within a dataset

For each, N random weight vectors are drawn from a Dirichlet centred on the
nominal weights, and each perturbed ranking is compared with the nominal one by
Kendall's tau-b. Reported per weighting:

  mean / 5th-percentile tau   rank correlation with the nominal ordering
  P(top-1 changes)            how often the first choice is not the nominal one
  P(top-3 set changes)        how often the top-3 SET differs, order ignored

A concentration parameter controls perturbation severity: higher is tighter
around the nominal weights. Both a mild (alpha=50) and a severe (alpha=5)
regime are reported, because a conclusion that holds only under mild
perturbation is weaker than one that survives severe perturbation.

Usage:
    python3 sensitivity.py --kb kb/kb_configs.csv --props dataset_properties.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recommend import (GOALS, SUITABILITY_WEIGHTS, stage_a,  # noqa: E402
                       validity_gate)

# The weighted-sum goals and their nominal mixing weights, in the order the
# score expression uses them.
GOAL_WEIGHTS = {
    "G2": dict(terms=["recall_mean", "f1_mean"], w=[0.7, 0.3]),
    "G4": dict(terms=["mcc_mean", "recall_mean", "_infer_inv"], w=[0.4, 0.4, 0.2]),
    "G6": dict(terms=["mcc_mean", "recall_mean", "f1_mean"], w=[0.5, 0.3, 0.2]),
}


def top_set(order: list, k: int) -> frozenset:
    return frozenset(order[:k])


def perturb(nominal: np.ndarray, alpha: float, rng) -> np.ndarray:
    """Dirichlet draw centred on `nominal`; larger alpha means tighter."""
    conc = np.clip(nominal, 1e-6, None) * alpha
    return rng.dirichlet(conc)


def report(name: str, taus: list, t1: int, t3: int, n: int) -> dict:
    taus = [t for t in taus if np.isfinite(t)]
    return dict(weighting=name, n=n,
                mean_tau=round(float(np.mean(taus)), 4) if taus else np.nan,
                p05_tau=round(float(np.percentile(taus, 5)), 4) if taus else np.nan,
                p_top1_changes=round(t1 / n, 4),
                p_top3_set_changes=round(t3 / n, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/kb_configs.csv")
    ap.add_argument("--props", default="dataset_properties.csv")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for f in (a.kb, a.props):
        if not Path(f).exists():
            sys.exit(f"{f} does not exist")

    cfg = pd.read_csv(a.kb)
    props = pd.read_csv(a.props)
    valid, _ = validity_gate(cfg)
    rng = np.random.default_rng(a.seed)
    pd.set_option("display.width", 220)
    rows = []

    # ── Stage A: the suitability weights ────────────────────────────────────
    keys = list(SUITABILITY_WEIGHTS)
    nominal_w = np.array([SUITABILITY_WEIGHTS[k] for k in keys])
    nom_order = list(stage_a(valid, props).dataset)
    print("=" * 96)
    print("STAGE A — SUITABILITY WEIGHTS  (ordering of the 8 datasets)")
    print("=" * 96)
    print(f"nominal order: {' > '.join(nom_order)}\n")
    for alpha, label in ((50.0, "mild"), (5.0, "severe")):
        taus, t1, t3 = [], 0, 0
        for _ in range(a.draws):
            w = dict(zip(keys, perturb(nominal_w, alpha, rng)))
            o = list(stage_a(valid, props, w).dataset)
            taus.append(kendalltau([nom_order.index(d) for d in o],
                                   range(len(o))).statistic)
            t1 += o[0] != nom_order[0]
            t3 += top_set(o, 3) != top_set(nom_order, 3)
        r = report(f"Stage A ({label}, alpha={alpha:g})", taus, t1, t3, a.draws)
        rows.append(r)
        print(f"  {label:7s} alpha={alpha:4g}   mean tau {r['mean_tau']:.4f}   "
              f"5th pct {r['p05_tau']:.4f}   P(top-1 changes) "
              f"{r['p_top1_changes']:.3f}   P(top-3 set changes) "
              f"{r['p_top3_set_changes']:.3f}")

    # ── Stage B: mixing weights inside each weighted-sum goal ───────────────
    print("\n" + "=" * 96)
    print("STAGE B — GOAL MIXING WEIGHTS  (ordering of configurations, per dataset)")
    print("=" * 96)
    for goal, spec in GOAL_WEIGHTS.items():
        nominal = np.array(spec["w"], dtype=float)
        print(f"\n  {goal}: {GOALS[goal][0]}")
        print(f"  nominal weights {list(nominal)} on {spec['terms']}")
        for alpha, label in ((50.0, "mild"), (5.0, "severe")):
            taus, t1, t3, n = [], 0, 0, 0
            for ds, g in valid.groupby("dataset"):
                g = g.copy()
                t = g["infer_time_per_1k_rows_s_mean"]
                g["_infer_inv"] = 1 - ((t - t.min()) / (t.max() - t.min())
                                       if t.max() > t.min() else 0.5)
                M = g[spec["terms"]].to_numpy(dtype=float)
                nom = list(g.iloc[np.argsort(-(M @ nominal))]
                           .apply(lambda r: f"{r.model}|{r.feature_set}|"
                                            f"{r.balancing}", axis=1))
                for _ in range(a.draws // len(valid.dataset.unique())):
                    w = perturb(nominal, alpha, rng)
                    o = list(g.iloc[np.argsort(-(M @ w))]
                             .apply(lambda r: f"{r.model}|{r.feature_set}|"
                                              f"{r.balancing}", axis=1))
                    taus.append(kendalltau([nom.index(c) for c in o],
                                           range(len(o))).statistic)
                    t1 += o[0] != nom[0]
                    t3 += top_set(o, 3) != top_set(nom, 3)
                    n += 1
            r = report(f"{goal} ({label}, alpha={alpha:g})", taus, t1, t3, n)
            rows.append(r)
            print(f"    {label:7s} alpha={alpha:4g}   mean tau {r['mean_tau']:.4f}"
                  f"   5th pct {r['p05_tau']:.4f}   P(top-1 changes) "
                  f"{r['p_top1_changes']:.3f}   P(top-3 set changes) "
                  f"{r['p_top3_set_changes']:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv("mc4_weight_sensitivity.csv", index=False)
    print("\n" + "=" * 96)
    print("HOW TO READ THIS")
    print("=" * 96)
    print("  tau near 1 and a low change probability mean the ranking is driven")
    print("  by the data, not by the particular weights chosen. A high")
    print("  P(top-1 changes) under SEVERE perturbation with a low one under")
    print("  MILD perturbation means the nominal weights sit near a boundary:")
    print("  defensible, but the paper must say the weights were chosen and")
    print("  that a reader who weights differently gets a different answer.")
    print("\nWritten: mc4_weight_sensitivity.csv")


if __name__ == "__main__":
    main()
