"""
Major Comment 2: is PR-AUC saturation a property of the dataset, or of the metric?

The manuscript's Section 3.6 asserts that "saturation is therefore a property
of the dataset rather than of the metric, and no choice of detection metric can
recover signal". The reviewer argues this is a prevalence artefact: average
precision has a no-skill floor equal to the positive class's prevalence, so on
a 99.99%-attack dataset a random ranker already scores ~0.9999.

This script settles it from the knowledge base by asking, per dataset, how many
configurations sit at the ceiling under four metrics:

  pr_auc_attack   the manuscript's primary metric (prevalence-sensitive)
  apg_attack      (AP - pi)/(1 - pi), rescaled so 0 is no-skill
  pr_auc_benign   minority class as positive where attack is the majority
  mcc             prevalence-robust by construction

If a metric that corrects for prevalence separates configurations the raw
PR-AUC cannot, the Section 3.6 claim is false and must be withdrawn.

It also recomputes the "three of eight saturated" count that the Abstract,
Highlights and Conclusion state but Section 3.6 contradicts.

Usage:
    python3 mc2_saturation.py kb/kb_runs.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CEIL = 0.9999          # the manuscript's own saturation threshold
SEP_MCC = 0.05         # MCC spread below which configurations are indistinguishable

path = Path(sys.argv[1] if len(sys.argv) > 1 else "kb/kb_runs.csv")
if not path.exists():
    sys.exit(f"{path} does not exist — run build_kb.py first")
r = pd.read_csv(path)
pd.set_option("display.width", 250)

print("=" * 100)
print("TABLE 3 REPLACEMENT — discriminative capacity under four metrics")
print("=" * 100)
print("'at ceiling' = configurations scoring >= 0.9999 on that metric.")
print("n is the number of runs per dataset in the knowledge base.\n")

rows = []
for ds, g in r.groupby("dataset"):
    prev = float(g["prevalence_test"].iloc[0])
    rows.append(dict(
        dataset=ds, prevalence=round(prev, 6), n=len(g),
        pr_ceil=int((g["pr_auc_attack"] >= CEIL).sum()),
        pr_range=round(float(g["pr_auc_attack"].max() - g["pr_auc_attack"].min()), 4),
        apg_ceil=int((g["apg_attack"] >= CEIL).sum()),
        apg_range=round(float(g["apg_attack"].max() - g["apg_attack"].min()), 4),
        prben_ceil=int((g["pr_auc_benign"] >= CEIL).sum()),
        prben_range=round(float(g["pr_auc_benign"].max() - g["pr_auc_benign"].min()), 4),
        mcc_ceil=int((g["mcc"] >= CEIL).sum()),
        mcc_range=round(float(g["mcc"].max() - g["mcc"].min()), 4),
        bacc_range=round(float(g["balanced_accuracy"].max()
                               - g["balanced_accuracy"].min()), 4),
    ))
t = pd.DataFrame(rows).sort_values("prevalence")
print(t.to_string(index=False))

print("\n" + "=" * 100)
print("DOES A PREVALENCE-ROBUST METRIC RECOVER SIGNAL WHERE PR-AUC DOES NOT?")
print("=" * 100)
verdict = []
for _, x in t.iterrows():
    pr_sat = x.pr_range < 1e-4
    mcc_sat = x.mcc_range < SEP_MCC
    if pr_sat and not mcc_sat:
        v = "PR-AUC saturated, MCC SEPARATES  -> metric artefact"
    elif pr_sat and mcc_sat:
        v = "both saturated                   -> genuinely undiscriminating"
    elif not pr_sat and not mcc_sat:
        v = "neither saturated                -> discriminating"
    else:
        v = "MCC flat, PR-AUC varies          -> inspect"
    verdict.append(v)
    print(f"  {x.dataset:17s} prevalence {x.prevalence:.4f}   "
          f"PR range {x.pr_range:.4f}  MCC range {x.mcc_range:.4f}   {v}")

t["verdict"] = verdict
art = t[[v.startswith("PR-AUC saturated, MCC SEP") for v in verdict]]

print("\n" + "=" * 100)
print("RECONCILING THE SATURATION COUNT")
print("=" * 100)
n_pr = int((t.pr_range < 1e-4).sum())
n_mcc = int((t.mcc_range < SEP_MCC).sum())
print(f"  datasets with no PR-AUC variation at all          {n_pr} of 8")
print(f"  datasets with >= 1 configuration at PR-AUC ceiling {int((t.pr_ceil > 0).sum())} of 8")
print(f"  datasets genuinely undiscriminating (MCC spread < {SEP_MCC})  {n_mcc} of 8")
print(f"\n  The Abstract/Highlights/Conclusion claim of 'three of eight saturated'")
print(f"  is a statement about PR-AUC, not about the datasets. Under MCC the")
print(f"  count is {n_mcc}.")
if len(art):
    print(f"\n  Datasets where saturation is a METRIC artefact, not a dataset property:")
    for _, x in art.iterrows():
        print(f"    {x.dataset}: PR-AUC range {x.pr_range:.4f} "
              f"but MCC range {x.mcc_range:.4f} at prevalence {x.prevalence:.4f}")
    print("\n  Section 3.6's claim that 'no choice of detection metric can recover")
    print("  signal' is contradicted by the knowledge base and must be withdrawn.")

print("\n" + "=" * 100)
print("NUMERICAL CAUTION ON APG AT EXTREME PREVALENCE")
print("=" * 100)
print("APG divides by (1 - prevalence). Where prevalence approaches 1 the")
print("denominator approaches 0 and APG amplifies rounding in AP:\n")
for _, x in t.iterrows():
    denom = 1 - x.prevalence
    amp = 1 / denom if denom > 0 else np.inf
    note = "  <-- unusable; use MCC or benign-class PR-AUC" if amp > 1000 else ""
    print(f"  {x.dataset:17s} 1-pi = {denom:.6f}   amplification {amp:9.1f}x{note}")
print("\nAPG is the right correction for moderate prevalence differences and")
print("degenerates at the extremes. G5/G6 should therefore use MCC, which is")
print("bounded and prevalence-robust at every prevalence in this suite.")

print("\n" + "=" * 100)
print("ROC-AUC vs PR-AUC GAP (Figure 1 replacement)")
print("=" * 100)
print("The manuscript selects one best-scoring configuration per dataset, which")
print("the reviewer notes is a selected quantity. Reporting the full spread:\n")
print(f"{'dataset':17s} {'prevalence':>10s} {'gap@best':>9s} {'gap mean':>9s} "
      f"{'gap max':>8s} {'noskill AP':>11s}")
for ds, g in r.groupby("dataset"):
    gap = g["roc_auc"] - g["pr_auc_attack"]
    best = g.loc[g["pr_auc_attack"].idxmax()]
    print(f"{ds:17s} {g['prevalence_test'].iloc[0]:10.4f} "
          f"{best['roc_auc'] - best['pr_auc_attack']:9.4f} {gap.mean():9.4f} "
          f"{gap.max():8.4f} {g['pr_auc_attack_noskill'].iloc[0]:11.4f}")
print("\nWhere the no-skill AP floor is already near 1, a small ROC-PR gap says")
print("nothing about the metric's merit: both are compressed by prevalence.")

t.to_csv("mc2_discriminative_capacity.csv", index=False)
print("\nWritten: mc2_discriminative_capacity.csv")
