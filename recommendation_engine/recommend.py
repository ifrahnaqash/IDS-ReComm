"""
IDS-ReComm two-stage recommender.

Addresses Major Comment 1: "The recommendation objective rewards easy datasets."

The single-stage engine scored every configuration with goal functions built
from detection metrics computed on the dataset being recommended, so a dataset
was preferred exactly when models did well on it. A practitioner choosing a
benchmark wants the opposite. This splits the decision in two:

  STAGE A  Rank DATASETS by suitability, using only criteria that do not reward
           ease: discriminative capacity (can the benchmark tell methods
           apart?), cleanliness, prevalence balance, documented defect burden,
           leakage-audit status, recency, and whether the standard model zoo is
           even runnable on it. No criterion is a detection score level.

  STAGE B  Rank CONFIGURATIONS within a chosen dataset under goal profiles
           G1-G6, which is where detection quality legitimately belongs.

Two further corrections are applied in Stage B:

  VALIDITY GATE (from the knowledge base itself). Six Bot-IoT Gaussian
  Naive Bayes configurations predict every flow as attack: recall 1.000,
  precision 0.999871 (the prevalence), balanced accuracy 0.500, MCC 0.000.
  Under the original G6 they score 0.999978 and would be recommended. A
  configuration whose balanced accuracy is at chance is a constant classifier
  and is excluded before any goal is applied, with the exclusion recorded.

  MCC REPLACES RAW PR-AUC in G3, G4, G5 and G6 (Major Comment 2). Average
  precision has a no-skill floor equal to prevalence, which spans 0.072 to
  0.9999 across this suite, so a cross-dataset sum over raw PR-AUC is not
  meaningful. MCC is bounded and prevalence-robust at every prevalence here.

Usage:
    python3 recommend.py --kb kb/kb_configs.csv --props dataset_properties.csv
    python3 recommend.py --kb kb/kb_configs.csv --props dataset_properties.csv \
        --goal G6 --dataset HIKARI-2021 --top 5
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Stage A: dataset suitability
#
# Every criterion is a property of the BENCHMARK, not of how well models score
# on it. "discriminative_capacity" uses model results but measures their SPREAD,
# not their LEVEL: a benchmark where every configuration scores 0.99 has low
# capacity, and one spanning 0.14 to 0.53 has high capacity. That is the
# opposite of rewarding ease.
# ─────────────────────────────────────────────────────────────────────────────
SUITABILITY_WEIGHTS = {
    "discriminative_capacity": 0.30,   # MCC spread over VALID configurations
    "cleanliness":             0.20,   # 1 - duplicate rate
    "prevalence_balance":      0.20,   # how far from a degenerate class split
    "defect_freedom":          0.15,   # inverse of documented defect burden
    "audit_status":            0.10,   # has it been audited for leakage
    "recency":                 0.05,   # release year, normalised
}

# Balanced accuracy at or below this is chance: the configuration is constant.
BACC_FLOOR = 0.5 + 1e-6
MCC_FLOOR = 1e-9

# Anchor for the recency criterion. Fixed, not derived from the pool.
RECENCY_EPOCH, RECENCY_HORIZON = 2000, 2030
# Tolerance for the constrained goal profiles: a configuration counts as
# matching the best if its MCC is within this of the dataset's best.
EPSILON_MCC = 0.05

# Goal profiles. MCC replaces raw PR-AUC throughout (see module docstring).
# Each returns a Series aligned to the input frame.
GOALS = {
    "G1": ("Detection quality (F1)",
           lambda d: d["f1_mean"]),
    "G2": ("Minimise false negatives (0.7*Recall + 0.3*F1)",
           lambda d: 0.7 * d["recall_mean"] + 0.3 * d["f1_mean"]),
    "G3": ("Training efficiency (MCC per second of training)",
           lambda d: d["mcc_mean"] / d["train_time_s_mean"].clip(lower=0.5)),
    "G4": ("Deployment cost (0.4*MCC + 0.4*Recall + 0.2*(1 - normalised inference time))",
           lambda d: 0.4 * d["mcc_mean"] + 0.4 * d["recall_mean"]
                     + 0.2 * (1 - d["_infer_norm"])),
    "G5": ("Prevalence-robust detection (MCC)",
           lambda d: d["mcc_mean"]),
    "G6": ("Default (0.5*MCC + 0.3*Recall + 0.2*F1)",
           lambda d: 0.5 * d["mcc_mean"] + 0.3 * d["recall_mean"]
                     + 0.2 * d["f1_mean"]),
}

# Constrained replacements for the two weighted sums that admit degenerate
# optima. Each maximises one quantity SUBJECT TO a floor on another, which is
# the form the conceptual paper's own future work proposes for G4.
#
#   G2w on HIKARI-2021 selects recall 0.9939 at precision 0.3281 — three
#   flagged flows per true attack — because 0.7*Recall + 0.3*F1 rewards
#   near-indiscriminate flagging.
#   G3w on CSE-CIC-IDS2018 selects MCC 0.4869 because MCC/time bounds the
#   denominator (the 0.5 s floor) but never the numerator.
CONSTRAINED = {
    "G2c": ("Maximise recall subject to precision >= 0.5",
            dict(maximise="recall_mean", floor_col="precision_mean",
                 floor_abs=0.5)),
    "G3c": (f"Cheapest to train among configurations within {EPSILON_MCC} MCC "
            f"of the dataset best",
            dict(minimise="train_time_s_mean", floor_col="mcc_mean",
                 floor_rel=EPSILON_MCC)),
    "G4c": (f"Cheapest to infer among configurations within {EPSILON_MCC} MCC "
            f"of the dataset best",
            dict(minimise="infer_time_per_1k_rows_s_mean", floor_col="mcc_mean",
                 floor_rel=EPSILON_MCC)),
}


def apply_constrained(g: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Filter by the floor, then order by the objective."""
    g = g.copy()
    if "floor_rel" in spec:
        thresh = g[spec["floor_col"]].max() - spec["floor_rel"]
    else:
        thresh = spec["floor_abs"]
    g = g[g[spec["floor_col"]] >= thresh]
    if g.empty:
        return g
    if "minimise" in spec:
        g["score"] = -g[spec["minimise"]]
    else:
        g["score"] = g[spec["maximise"]]
    return g.sort_values(["score", "mcc_mean"], ascending=[False, False])


def minmax(s: pd.Series) -> pd.Series:
    """Retained for diagnostics only. NOT used for suitability — see stage_a."""
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def validity_gate(cfg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split configurations into rankable and constant-classifier."""
    bad = (cfg["balanced_accuracy_mean"] <= BACC_FLOOR) | \
          (cfg["mcc_mean"].abs() <= MCC_FLOOR)
    return cfg[~bad].copy(), cfg[bad].copy()


def apply_context(sa: pd.DataFrame, contexts: pd.DataFrame | None,
                  wanted: str | None) -> tuple[pd.DataFrame, str]:
    """Filter the dataset ranking to a deployment context.

    Major Comment 4 notes that the published filter "is described but never
    defined: there is no statement of which datasets carry which context tags,
    nor of what happens when a user's context matches nothing." The tags live
    in dataset_contexts.csv with a justification per dataset, and the
    no-match case is handled explicitly here rather than silently falling
    back to the global ranking.
    """
    if not wanted:
        return sa, "no context requested; all datasets ranked"
    if contexts is None:
        return sa, "WARNING: no context table supplied; filter not applied"
    tags = {r.dataset: set(str(r.contexts).split(";")) for r in
            contexts.itertuples()}
    want = {t.strip().lower() for t in wanted.split(";") if t.strip()}
    keep = [d for d in sa.dataset
            if want & {t.strip().lower() for t in tags.get(d, set())}]
    if not keep:
        avail = sorted({t.strip().lower() for v in tags.values() for t in v})
        return sa.iloc[0:0], (
            f"NO MATCH for context {sorted(want)}. The suite contains no "
            f"benchmark carrying that tag, so no recommendation is made. "
            f"Available tags: {avail}. Choosing the globally best-suited "
            f"dataset instead would answer a question the user did not ask.")
    return (sa[sa.dataset.isin(keep)].reset_index(drop=True),
            f"context {sorted(want)} matched {len(keep)} of {len(sa)} datasets")


def stage_a(cfg_valid: pd.DataFrame, props: pd.DataFrame,
            weights: dict | None = None) -> pd.DataFrame:
    """Rank datasets by suitability. No criterion rewards high scores."""
    w = weights or SUITABILITY_WEIGHTS
    rows = []
    for ds, g in cfg_valid.groupby("dataset"):
        p = props[props.dataset == ds]
        p = p.iloc[0] if len(p) else None
        prev = float(g["prevalence_test"].iloc[0])
        rows.append(dict(
            dataset=ds,
            # spread over VALID configurations only: a degenerate model must
            # not be allowed to manufacture apparent discriminative capacity
            mcc_spread=float(g["mcc_mean"].max() - g["mcc_mean"].min()),
            best_mcc=float(g["mcc_mean"].max()),
            n_valid_configs=int(len(g)),
            prevalence=prev,
            duplicate_rate=float(p.duplicate_rate) if p is not None else np.nan,
            documented_defects=int(p.documented_defects) if p is not None else 0,
            audited=int(p.audited_for_leakage) if p is not None else 0,
            release_year=int(p.release_year) if p is not None else 2000,
        ))
    d = pd.DataFrame(rows)

    # ANCHORED normalisation. Every criterion maps to [0, 1] against a fixed
    # reference, never against the current pool. Min-max would make each score
    # depend on which other datasets happen to be present, so onboarding a
    # dataset would silently re-rank the ones already in the knowledge base —
    # unacceptable for a framework whose claim is self-extension, and it would
    # also confound the leave-one-dataset-out evaluation.
    d["discriminative_capacity"] = d["mcc_spread"].clip(0, 1)
    d["cleanliness"] = (1 - d["duplicate_rate"].fillna(1.0)).clip(0, 1)
    # Distance from a degenerate split: 2*min(pi, 1-pi) is 1 at balance, 0 at 0/1.
    d["prevalence_balance"] = (2 * np.minimum(d["prevalence"],
                                              1 - d["prevalence"])).clip(0, 1)
    # Diminishing penalty per documented defect; 0 defects -> 1, 4 defects -> 0.2.
    d["defect_freedom"] = 1.0 / (1.0 + d["documented_defects"].astype(float))
    d["audit_status"] = d["audited"].astype(float)
    d["recency"] = ((d["release_year"].astype(float) - RECENCY_EPOCH)
                    / (RECENCY_HORIZON - RECENCY_EPOCH)).clip(0, 1)

    d["suitability"] = sum(d[k] * v for k, v in w.items())
    return d.sort_values("suitability", ascending=False).reset_index(drop=True)


def stage_b(cfg_valid: pd.DataFrame, dataset: str, goal: str,
            top: int = 3) -> pd.DataFrame:
    """Rank configurations within one dataset under one goal."""
    g = cfg_valid[cfg_valid.dataset == dataset].copy()
    if g.empty:
        return g
    t = g["infer_time_per_1k_rows_s_mean"]
    g["_infer_norm"] = (t - t.min()) / (t.max() - t.min()) if t.max() > t.min() \
        else pd.Series(0.5, index=g.index)
    if goal in CONSTRAINED:
        g = apply_constrained(g, CONSTRAINED[goal][1])
        return g.head(top) if not g.empty else g
    g["score"] = GOALS[goal][1](g)
    # Deterministic tie-break: cheaper to train, then fewer features.
    g = g.sort_values(["score", "train_time_s_mean", "n_features"],
                      ascending=[False, True, True])
    return g.head(top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/kb_configs.csv")
    ap.add_argument("--props", default="dataset_properties.csv")
    ap.add_argument("--goal", default=None, help="G1..G6; default reports all")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--contexts", default="dataset_contexts.csv")
    ap.add_argument("--context", default=None,
                    help="deployment context, e.g. iot or 'enterprise;cloud'")
    a = ap.parse_args()

    for f in (a.kb, a.props):
        if not Path(f).exists():
            sys.exit(f"{f} does not exist")
    cfg = pd.read_csv(a.kb)
    props = pd.read_csv(a.props)
    pd.set_option("display.width", 250)

    valid, constant = validity_gate(cfg)
    print("=" * 100)
    print("VALIDITY GATE")
    print("=" * 100)
    print(f"configurations in knowledge base   {len(cfg)}")
    print(f"excluded as constant classifiers   {len(constant)}")
    if len(constant):
        print("\nThese predict a single class. Under the ORIGINAL G6 "
              "(0.5*PR-AUC + 0.3*Recall + 0.2*F1) they score near 1.0:\n")
        for _, x in constant.iterrows():
            orig = 0.5 * x.pr_auc_attack_mean + 0.3 * x.recall_mean + 0.2 * x.f1_mean
            print(f"  {x.dataset}|{x.model}|{x.feature_set}|{x.balancing}   "
                  f"original G6 {orig:.6f}   MCC {x.mcc_mean:.6f}   "
                  f"balanced acc {x.balanced_accuracy_mean:.4f}")
    print(f"\nrankable configurations            {len(valid)}")

    print("\n" + "=" * 100)
    print("STAGE A — DATASET SUITABILITY  (no criterion rewards high scores)")
    print("=" * 100)
    sa = stage_a(valid, props)
    contexts = pd.read_csv(a.contexts) if Path(a.contexts).exists() else None
    sa, ctx_note = apply_context(sa, contexts, a.context)
    print(f"context filter: {ctx_note}\n")
    if sa.empty:
        print("No dataset satisfies the requested context. Stopping.")
        return
    cols = ["dataset", "suitability", "discriminative_capacity", "cleanliness",
            "prevalence_balance", "defect_freedom", "audit_status", "recency",
            "mcc_spread", "best_mcc", "prevalence", "duplicate_rate"]
    print(sa[cols].round(4).to_string(index=False))
    print("\nWeights: " + ", ".join(f"{k} {v}" for k, v in SUITABILITY_WEIGHTS.items()))
    sa.to_csv("stage_a_dataset_suitability.csv", index=False)

    print("\nContrast with ranking by best achievable detection score, which is")
    print("what the single-stage engine effectively did:")
    old = valid.groupby("dataset")["pr_auc_attack_mean"].max().sort_values(
        ascending=False)
    print(f"\n  {'by suitability (Stage A)':34s} {'by best PR-AUC (old)':34s}")
    for i, (new_ds, old_ds) in enumerate(zip(sa.dataset, old.index), 1):
        print(f"  {i}. {new_ds:31s} {i}. {old_ds:31s}")

    goals = [a.goal] if a.goal else list(GOALS) + list(CONSTRAINED)
    datasets = [a.dataset] if a.dataset else list(sa.dataset)

    print("\n" + "=" * 100)
    print("STAGE B — CONFIGURATION RANKING WITHIN A DATASET")
    print("=" * 100)
    allrecs = []
    for goal in goals:
        label = GOALS[goal][0] if goal in GOALS else CONSTRAINED[goal][0]
        print(f"\n--- {goal}: {label} ---")
        for ds in datasets:
            t = stage_b(valid, ds, goal, a.top)
            if t.empty:
                continue
            for rank, (_, x) in enumerate(t.iterrows(), 1):
                allrecs.append(dict(goal=goal, dataset=ds, rank=rank,
                                    model=x.model, feature_set=x.feature_set,
                                    balancing=x.balancing, score=x.score,
                                    mcc=x.mcc_mean, mcc_sd=x.mcc_std,
                                    f1=x.f1_mean, recall=x.recall_mean,
                                    train_time_s=x.train_time_s_mean))
                if rank == 1:
                    sd = (f" +/- {x.mcc_std:.4f}" if pd.notna(x.mcc_std)
                          else "  [single run, no variance estimate]")
                    print(f"  {ds:17s} {x.model:10s} {x.feature_set:7s} "
                          f"{x.balancing:6s}  score {x.score:8.4f}  "
                          f"MCC {x.mcc_mean:.4f}{sd}")
    rec = pd.DataFrame(allrecs)
    rec.to_csv("stage_b_recommendations.csv", index=False)

    print("\n" + "=" * 100)
    print("RANK-1 COUNT BY MODEL FAMILY  (Major Comment 4 asks for this table)")
    print("=" * 100)
    r1 = rec[rec["rank"] == 1]
    ct = pd.crosstab(r1["model"], r1["goal"])
    ct["TOTAL"] = ct.sum(axis=1)
    print(ct.sort_values("TOTAL", ascending=False).to_string())
    print(f"\nTotal rank-1 slots: {len(r1)} ({len(goals)} goals x "
          f"{len(datasets)} datasets)")

    print("\nWritten: stage_a_dataset_suitability.csv, stage_b_recommendations.csv")


if __name__ == "__main__":
    main()
