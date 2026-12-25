"""
Major Comment 4: evaluate the recommender AS a recommender.

The reviewer's objection is that no experiment tests whether the
recommendations are correct or useful: "no leave-one-dataset-out test (does the
knowledge base built from seven datasets predict the best model family or
feature regime on the eighth?), no comparison with simple baselines (always
Random Forest; most-cited dataset; literature-based choice)".

PROTOCOL
  For each dataset D in turn:
    - the knowledge base is restricted to the other seven datasets
    - each arm proposes ONE configuration for D, using only information
      available before any experiment is run on D
    - the proposal is then looked up in D's own results

  The measure is MCC REGRET:  best achievable MCC on D  -  MCC actually obtained
  Zero regret means the arm proposed the best available configuration.

A NOTE ON WHAT IS BEING TESTED
  The published engine is a lookup over datasets it has already measured; it
  has no mechanism for proposing a configuration for a dataset not yet in the
  knowledge base. Testing it under leave-one-dataset-out therefore requires
  naming a transfer rule. We use nearest-neighbour transfer over dataset
  properties that are knowable without running anything: prevalence, feature
  count, training-set size and duplicate rate. Using any property derived from
  D's own model results would be circular.

ARMS
  oracle            the best configuration on D. Regret 0 by construction; the
                    ceiling, not a competitor.
  recommender       nearest-neighbour transfer (above).
  always_rf         ignore the knowledge base, always Random Forest. A STRONG
                    baseline: RF takes 36 of 71 rank-1 slots.
  most_frequent     the configuration winning most often across the seven
                    training datasets, applied blindly.
  literature        Random Forest, all features, no balancing: the field's
                    conventional default.
  random            mean regret over all valid configurations on D. The floor.

Usage:
    python3 lodo.py --kb kb/kb_configs.csv --props dataset_properties.csv
    python3 lodo.py --kb kb/kb_configs.csv --props dataset_properties.csv --goal G5
"""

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

# Properties usable for transfer: all knowable before any model is trained on D.
SIM_FEATURES = ["prevalence_test", "n_features", "log_n_test", "duplicate_rate"]


def dataset_vectors(valid: pd.DataFrame, props: pd.DataFrame) -> pd.DataFrame:
    """One property vector per dataset, standardised."""
    rows = []
    for ds, g in valid.groupby("dataset"):
        p = props[props.dataset == ds]
        rows.append(dict(
            dataset=ds,
            prevalence_test=float(g["prevalence_test"].iloc[0]),
            n_features=float(g["n_features"].max()),
            log_n_test=float(np.log10(g["n_test"].iloc[0])),
            duplicate_rate=float(p.duplicate_rate.iloc[0]) if len(p) else np.nan,
        ))
    d = pd.DataFrame(rows).set_index("dataset")
    d = d.fillna(d.mean())
    return (d - d.mean()) / d.std(ddof=0).replace(0, 1)


def config_key(row) -> tuple:
    return (row["model"], row["feature_set"], row["balancing"])


def lookup(target: pd.DataFrame, key: tuple) -> float | None:
    """MCC of a configuration on the held-out dataset, or None if absent."""
    m = target[(target.model == key[0]) & (target.feature_set == key[1])
               & (target.balancing == key[2])]
    return float(m["mcc_mean"].iloc[0]) if len(m) else None


def best_available(target: pd.DataFrame, model: str) -> float | None:
    """Fallback: best MCC for a model family when the exact config is absent."""
    m = target[target.model == model]
    return float(m["mcc_mean"].max()) if len(m) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/kb_configs.csv")
    ap.add_argument("--props", default="dataset_properties.csv")
    ap.add_argument("--goal", default="G5",
                    help="goal used to pick each training dataset's winner")
    a = ap.parse_args()
    for f in (a.kb, a.props):
        if not Path(f).exists():
            sys.exit(f"{f} does not exist")

    cfg = pd.read_csv(a.kb)
    props = pd.read_csv(a.props)
    valid, _ = validity_gate(cfg)
    vecs = dataset_vectors(valid, props)
    datasets = sorted(valid.dataset.unique())
    pd.set_option("display.width", 250)

    goal_label = GOALS[a.goal][0] if a.goal in GOALS else CONSTRAINED[a.goal][0]
    print("=" * 104)
    print(f"LEAVE-ONE-DATASET-OUT   goal for selecting winners: {a.goal} ({goal_label})")
    print("=" * 104)
    print("Regret = best achievable MCC on the held-out dataset minus MCC obtained.\n")

    results = []
    for held in datasets:
        train = valid[valid.dataset != held]
        target = valid[valid.dataset == held]
        oracle = float(target["mcc_mean"].max())

        # winner of each training dataset under the chosen goal
        winners = {}
        for ds in train.dataset.unique():
            t = stage_b(train, ds, a.goal, top=1)
            if not t.empty:
                winners[ds] = config_key(t.iloc[0])

        arms = {}

        # --- recommender: nearest training dataset in property space ---------
        if held in vecs.index and winners:
            dists = {ds: float(np.linalg.norm(vecs.loc[held] - vecs.loc[ds]))
                     for ds in winners}
            nearest = min(dists, key=dists.get)
            arms["recommender"] = (winners[nearest], nearest,
                                   round(dists[nearest], 3))
        # --- always Random Forest --------------------------------------------
        arms["always_rf"] = ((("RF", "all", "none")), "fixed rule", None)
        # --- most frequent winner across the seven training datasets ---------
        if winners:
            freq = pd.Series([f"{m}|{f}|{b}" for m, f, b in winners.values()])
            top = freq.value_counts().idxmax()
            arms["most_frequent"] = (tuple(top.split("|")),
                                     f"{freq.value_counts().max()}/{len(freq)} datasets",
                                     None)
        # --- literature default ----------------------------------------------
        arms["literature"] = (("RF", "all", "none"), "convention", None)

        row = dict(held_out=held, oracle_mcc=round(oracle, 4))
        for name, (key, why, dist) in arms.items():
            mcc = lookup(target, key)
            note = ""
            if mcc is None:
                mcc = best_available(target, key[0])
                note = " (exact config unavailable; best in family used)"
                if mcc is None:
                    row[f"{name}_regret"] = np.nan
                    row[f"{name}_cfg"] = f"{'|'.join(key)} UNAVAILABLE"
                    continue
            row[f"{name}_regret"] = round(oracle - mcc, 4)
            row[f"{name}_cfg"] = "|".join(key) + note
            row[f"{name}_why"] = why
        row["random_regret"] = round(oracle - float(target["mcc_mean"].mean()), 4)
        results.append(row)

    R = pd.DataFrame(results)
    arms_list = ["recommender", "always_rf", "most_frequent", "literature", "random"]

    print(f"{'held out':17s} {'oracle':>7s} " +
          " ".join(f"{n:>14s}" for n in arms_list))
    for _, x in R.iterrows():
        print(f"{x.held_out:17s} {x.oracle_mcc:7.4f} " +
              " ".join(f"{x.get(n + '_regret', np.nan):14.4f}" for n in arms_list))
    print("-" * 104)
    means = {n: R[f"{n}_regret"].mean() for n in arms_list}
    print(f"{'MEAN REGRET':17s} {'':7s} " +
          " ".join(f"{means[n]:14.4f}" for n in arms_list))
    meds = {n: R[f"{n}_regret"].median() for n in arms_list}
    print(f"{'MEDIAN REGRET':17s} {'':7s} " +
          " ".join(f"{meds[n]:14.4f}" for n in arms_list))

    print("\nWhat each arm proposed:\n")
    for _, x in R.iterrows():
        print(f"  {x.held_out}")
        for n in ["recommender", "always_rf", "most_frequent", "literature"]:
            why = x.get(f"{n}_why", "")
            print(f"    {n:14s} {str(x.get(f'{n}_cfg', '-')):52s} "
                  f"regret {x.get(f'{n}_regret', np.nan):7.4f}   {why}")

    print("\n" + "=" * 104)
    print("VERDICT")
    print("=" * 104)
    best = min(means, key=means.get)
    rec, rf = means["recommender"], means["always_rf"]
    print(f"  lowest mean regret: {best} ({means[best]:.4f})")
    if rec < rf:
        wins = int((R["recommender_regret"] < R["always_rf_regret"]).sum())
        print(f"  The recommender beats always-RF by {rf - rec:.4f} mean MCC, "
              f"winning on {wins} of {len(R)} datasets.")
    elif abs(rec - rf) < 1e-9:
        print("  The recommender TIES always-RF. The knowledge base adds nothing")
        print("  a one-line heuristic does not already provide. Report this.")
    else:
        wins = int((R["recommender_regret"] < R["always_rf_regret"]).sum())
        print(f"  always-RF BEATS the recommender by {rec - rf:.4f} mean MCC.")
        print(f"  The recommender wins on only {wins} of {len(R)} datasets.")
        print("  This is a negative result and belongs in the paper, not a drawer:")
        # Derived from the knowledge base rather than hardcoded: the figure read
        # "960 runs" against an earlier grid and disagreed with the paper's
        # 1,368 (456 configurations x 3 seeds) once the grid was finalised.
        print(f"  with {len(cfg) * 3:,} runs behind it the engine does not "
              f"outperform 'use")
        print("  Random Forest'. The defensible contribution is then the knowledge")
        print("  base and the audit agent, not the ranking engine.")

    R.to_csv(f"lodo_{a.goal}.csv", index=False)
    print(f"\nWritten: lodo_{a.goal}.csv")


if __name__ == "__main__":
    main()
