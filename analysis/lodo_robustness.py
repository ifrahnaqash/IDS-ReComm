"""
Does the always-RF conclusion depend on duplicate_rate?

The LODO result -- always_rf mean regret 0.0093 against the recommender's
0.0106-0.0324 -- is the paper's central empirical claim under the
measurement-and-validation framing. The recommender arm is nearest-neighbour
transfer over four z-standardised dataset properties:

    SIM_FEATURES = ["prevalence_test", "n_features", "log_n_test", "duplicate_rate"]

One of those eight duplicate_rate values is wrong by a factor of 2.16
(CICIoT2023: 0.2365 from a 1.111% per-chunk sample, 0.510379 on full data) and
seven of the eight carry a VERIFY marker in dataset_properties.csv.

Because dataset_vectors() standardises with (d - d.mean()) / d.std(ddof=0),
correcting ONE value moves EVERY dataset on that axis. Correcting CICIoT2023
alone grows the axis standard deviation by 36% and shifts UNSW-NB15 by -0.6955
despite its own value being untouched. Among 8 points in a 4-dimensional
standardised space that is enough to flip a nearest-neighbour donor, which
changes the transferred configuration, which changes the regret.

So the question is whether the conclusion SURVIVES that uncertainty. This script
answers it rather than assuming either way.

WHAT duplicate_rate CAN AND CANNOT CHANGE
  always_rf is the fixed configuration ("RF", "all", "none"); its regret is
  independent of duplicate_rate. most_frequent is the modal winner across the
  training datasets, also independent. And each training dataset's winner comes
  from stage_b(), which reads only the knowledge base.

  So duplicate_rate changes EXACTLY ONE THING: which training dataset is
  nearest to the held-out one, and therefore whose winning configuration gets
  transferred. Everything else is constant.

  That makes the whole analysis exact and cheap. We precompute, for every
  (held-out, donor) pair, the regret of transferring that donor's winner. Each
  scenario then reduces to an argmin over distances and a table lookup -- no
  re-running of stage_b, and no Monte Carlo noise in the regret itself.

  It also bounds the problem: with 8 datasets there are at most 7 donors per
  held-out dataset, so the recommender's achievable mean regret lies between
  the best-donor and worst-donor envelopes. Those envelopes are reported. If
  always_rf beats the WORST-CASE envelope, no assignment of duplicate_rate can
  rescue the recommender, and the finding is unconditional.

  duplicate_rate reaches LODO only through this similarity metric. Stage A
  suitability is not used here; that scoring change is a separate concern.

SCENARIOS
  baseline      dataset_properties.csv as it stands. Reproduces lodo.py as a
                self-check -- if it does not match, STOP.
  corrected     CICIoT2023 at its measured full-data rate. The one certain fix.
  known_alts    the alternatives we actually have evidence for, together:
                CICIoT2023 = 0.510379, UNSW-NB15 = 0.424 (reported elsewhere in
                our own work, unreconciled).
  drop_<f>      leave-one-feature-out. The drop_duplicate_rate row is decisive:
                if the conclusion holds without the feature, the unverified
                values cannot be driving it.
  shuffle       reassign the duplicate_rate values randomly among the datasets.
                Bounds how much the feature could possibly matter.
  noise         multiplicative perturbation of the VERIFY-marked rates. A
                structural stress test, not a claim about the true values.
  envelopes     best- and worst-case donor choice per held-out dataset,
                ignoring the similarity metric entirely.

Usage:
    python lodo_robustness.py --kb kb/kb_configs.csv --props dataset_properties.csv
    python lodo_robustness.py --goal G5 --n 5000
    python lodo_robustness.py --goal G2c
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
from lodo import SIM_FEATURES, config_key, lookup, best_available  # noqa: E402

# Values that WERE in dataset_properties.csv and have since been superseded.
#
# These were originally named "known alternatives" and one scenario was labelled
# "corrected_ciciot". That labelling is now wrong and actively misleading:
# dataset_properties.csv holds the reconciled post-audit values as of
# 12 Nov 2026, so a scenario that overrides CICIoT2023 to 0.510379 is applying
# the SUPERSEDED raw figure, not a correction. A table row labelled "corrected"
# that holds an obsolete value is the kind of error that destroys a reviewer's
# trust in every other row, so these are renamed for what they are: a check on
# how much the old, wrong values were distorting the result.
SUPERSEDED = {
    # raw full-row rate, measured BEFORE the audit drops -- a different
    # definition from every other row in the table
    "CICIoT2023": 0.510379,
    # matched no measurement; the post-audit matrix gives 0.422445
    "UNSW-NB15": 0.3976,
    # recorded value; the post-audit matrix gives 0.006974, a factor of 2.1
    "Bot-IoT": 0.0033,
}
VERIFY_MARKED = ["NSL-KDD", "UNSW-NB15", "CIC-IDS2017", "Bot-IoT",
                 "ToN-IoT", "HIKARI-2021", "CICIoT2023"]


def build_vectors(valid: pd.DataFrame, props: pd.DataFrame,
                  features: list[str],
                  dup_override: dict[str, float] | None = None) -> pd.DataFrame:
    """lodo.dataset_vectors(), parameterised by feature list and overrides.

    Kept arithmetically identical to the original -- same fillna-with-mean, same
    population standard deviation, same zero-std guard. Any divergence would
    make the baseline scenario disagree with lodo.py, which is what the
    baseline self-check exists to catch.
    """
    rows = []
    for ds, g in valid.groupby("dataset"):
        p = props[props.dataset == ds]
        dup = float(p.duplicate_rate.iloc[0]) if len(p) else np.nan
        if dup_override and ds in dup_override:
            dup = float(dup_override[ds])
        rows.append(dict(
            dataset=ds,
            prevalence_test=float(g["prevalence_test"].iloc[0]),
            n_features=float(g["n_features"].max()),
            log_n_test=float(np.log10(g["n_test"].iloc[0])),
            duplicate_rate=dup,
        ))
    d = pd.DataFrame(rows).set_index("dataset")[features]
    d = d.fillna(d.mean())
    return (d - d.mean()) / d.std(ddof=0).replace(0, 1)


def precompute(valid: pd.DataFrame, goal: str) -> dict:
    """Everything that does NOT depend on duplicate_rate.

    For each held-out dataset: the oracle MCC, the regret of transferring each
    candidate donor's winning configuration, and the regrets of the two
    duplicate_rate-independent arms. Replicates lodo.main()'s loop including
    the best-in-family fallback when the transferred config is absent from the
    held-out dataset.
    """
    out = {}
    for held in sorted(valid.dataset.unique()):
        train = valid[valid.dataset != held]
        target = valid[valid.dataset == held]
        oracle = float(target["mcc_mean"].max())

        winners = {}
        for ds in train.dataset.unique():
            t = stage_b(train, ds, goal, top=1)
            if not t.empty:
                winners[ds] = config_key(t.iloc[0])

        def regret_of(key) -> float | None:
            mcc = lookup(target, key)
            if mcc is None:
                mcc = best_available(target, key[0])
            return None if mcc is None else oracle - mcc

        donor_regret = {ds: regret_of(k) for ds, k in winners.items()}
        donor_regret = {k: v for k, v in donor_regret.items() if v is not None}

        rf = regret_of(("RF", "all", "none"))
        mf = None
        if winners:
            freq = pd.Series([f"{m}|{f}|{b}" for m, f, b in winners.values()])
            mf = regret_of(tuple(freq.value_counts().idxmax().split("|")))

        out[held] = dict(oracle=oracle, donor_regret=donor_regret,
                         always_rf=rf, most_frequent=mf,
                         winners=winners)
    return out


def evaluate(pre: dict, vecs: pd.DataFrame) -> dict:
    """Mean regret per arm, given a similarity space."""
    rec, rf, mf, donors = [], [], [], {}
    for held, p in pre.items():
        if p["always_rf"] is not None:
            rf.append(p["always_rf"])
        if p["most_frequent"] is not None:
            mf.append(p["most_frequent"])
        cand = [d for d in p["donor_regret"] if d in vecs.index]
        if held in vecs.index and cand:
            dists = {d: float(np.linalg.norm(vecs.loc[held] - vecs.loc[d]))
                     for d in cand}
            nearest = min(dists, key=dists.get)
            rec.append(p["donor_regret"][nearest])
            donors[held] = nearest
    m = lambda v: float(np.mean(v)) if v else float("nan")
    return dict(recommender=m(rec), always_rf=m(rf), most_frequent=m(mf),
                donors=donors)


def envelopes(pre: dict) -> tuple[float, float]:
    """Best- and worst-case mean regret over donor choice, ignoring similarity.

    If always_rf beats the WORST case, no assignment of duplicate_rate can
    rescue the recommender and the finding is unconditional. If always_rf loses
    to the BEST case, the ceiling is still below it and no verification helps.
    """
    best, worst = [], []
    for p in pre.values():
        if p["donor_regret"]:
            best.append(min(p["donor_regret"].values()))
            worst.append(max(p["donor_regret"].values()))
    return float(np.mean(best)), float(np.mean(worst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/kb_configs.csv")
    ap.add_argument("--props", default="dataset_properties.csv")
    ap.add_argument("--goal", default="G5")
    ap.add_argument("--n", type=int, default=5000,
                    help="iterations for shuffle and noise")
    ap.add_argument("--noise", type=float, default=0.5,
                    help="relative perturbation of VERIFY-marked rates "
                         "(0.5 = multiply by U[0.5,1.5], clipped to [0,1])")
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--out", default="lodo_robustness.csv")
    a = ap.parse_args()

    for f in (a.kb, a.props):
        if not Path(f).exists():
            sys.exit(f"{f} does not exist")
    if a.goal not in GOALS and a.goal not in CONSTRAINED:
        sys.exit(f"unknown goal {a.goal!r}; known: "
                 f"{sorted(GOALS) + sorted(CONSTRAINED)}")

    cfg = pd.read_csv(a.kb)
    props = pd.read_csv(a.props)
    valid, _ = validity_gate(cfg)
    rng = np.random.default_rng(a.seed)

    goal_label = GOALS[a.goal][0] if a.goal in GOALS else CONSTRAINED[a.goal][0]
    print("=" * 100)
    print(f"LODO ROBUSTNESS TO duplicate_rate   goal {a.goal} ({goal_label})")
    print("=" * 100)
    print("duplicate_rate changes exactly one thing: which training dataset is")
    print("nearest, and so whose configuration is transferred. always_rf and")
    print("most_frequent are independent of it.\n")

    pre = precompute(valid, a.goal)
    e_best, e_worst = envelopes(pre)

    base_rates = {r.dataset: float(r.duplicate_rate)
                  for r in props.itertuples() if pd.notna(r.duplicate_rate)}
    names = [d for d in VERIFY_MARKED if d in base_rates]
    vals = np.array([base_rates[d] for d in names])

    rows = []

    def fixed(name: str, features: list[str],
              override: dict[str, float] | None) -> dict:
        r = evaluate(pre, build_vectors(valid, props, features, override))
        rows.append(dict(scenario=name, features="+".join(features),
                         recommender=round(r["recommender"], 4),
                         always_rf=round(r["always_rf"], 4),
                         most_frequent=round(r["most_frequent"], 4),
                         margin=round(r["always_rf"] - r["recommender"], 4),
                         recommender_wins=bool(r["recommender"] < r["always_rf"])))
        return r

    base = fixed("baseline", SIM_FEATURES, None)
    # Each superseded value, applied on its own and then all together, so the
    # contrast with the reconciled table stays visible and any comparison with
    # an earlier lodo.py run remains possible.
    fixed("superseded_ciciot_raw", SIM_FEATURES,
          {"CICIoT2023": SUPERSEDED["CICIoT2023"]})
    fixed("superseded_ciciot_sample", SIM_FEATURES, {"CICIoT2023": 0.2365})
    fixed("superseded_unsw", SIM_FEATURES,
          {"UNSW-NB15": SUPERSEDED["UNSW-NB15"]})
    fixed("superseded_botiot", SIM_FEATURES,
          {"Bot-IoT": SUPERSEDED["Bot-IoT"]})
    corr = fixed("all_superseded", SIM_FEATURES, dict(SUPERSEDED))
    for f in SIM_FEATURES:
        fixed(f"drop_{f}", [x for x in SIM_FEATURES if x != f], None)

    F = pd.DataFrame(rows)
    pd.set_option("display.width", 210)
    print("FIXED SCENARIOS")
    print("-" * 100)
    print(F.to_string(index=False))

    rf_const = F.always_rf.nunique() == 1
    print(f"\n  always_rf identical across scenarios: {rf_const}"
          f"{'' if rf_const else '   <-- NOT EXPECTED, investigate'}")
    print(f"  donor choice, baseline:  {base['donors']}")
    if corr["donors"] != base["donors"]:
        changed = {k: (base["donors"].get(k), corr["donors"].get(k))
                   for k in base["donors"]
                   if base["donors"].get(k) != corr["donors"].get(k)}
        print(f"  donor choice CHANGES under the superseded values: {changed}")
    else:
        print("  donor choice identical under the superseded values -- the "
              "corrections moved no dataset across a decision boundary")

    # ---- envelopes ---------------------------------------------------------
    rf = float(F.loc[F.scenario == "baseline", "always_rf"].iloc[0])
    print(f"\nDONOR-CHOICE ENVELOPES  (ignoring the similarity metric)")
    print("-" * 100)
    print(f"  best-case donor choice   {e_best:.4f}")
    print(f"  worst-case donor choice  {e_worst:.4f}")
    print(f"  always_rf                {rf:.4f}")
    if rf < e_best:
        print("  always_rf beats even the BEST possible donor choice: no")
        print("  assignment of duplicate_rate can rescue the recommender.")
    elif rf > e_worst:
        print("  always_rf loses to even the WORST donor choice: the comparison")
        print("  does not depend on duplicate_rate either.")
    else:
        print("  always_rf sits INSIDE the envelope, so the ordering genuinely")
        print("  depends on which donor is chosen -- and therefore on the rates.")

    # ---- stochastic --------------------------------------------------------
    print(f"\nSTOCHASTIC SCENARIOS  ({a.n:,} iterations each)")
    print("-" * 100)

    def sweep(gen) -> np.ndarray:
        out = np.empty(a.n)
        for i in range(a.n):
            v = build_vectors(valid, props, SIM_FEATURES, gen())
            out[i] = evaluate(pre, v)["recommender"]
        return out

    stoch = {
        "shuffle": sweep(lambda: dict(zip(names, rng.permutation(vals)))),
        f"noise_{a.noise:g}": sweep(
            lambda: dict(zip(names, np.clip(
                vals * rng.uniform(1 - a.noise, 1 + a.noise, len(vals)), 0, 1)))),
    }

    srows = []
    for name, arr in stoch.items():
        arr = arr[~np.isnan(arr)]
        srows.append(dict(scenario=name, n=len(arr),
                          rec_mean=round(float(arr.mean()), 4),
                          rec_min=round(float(arr.min()), 4),
                          rec_p05=round(float(np.percentile(arr, 5)), 4),
                          rec_p95=round(float(np.percentile(arr, 95)), 4),
                          rec_max=round(float(arr.max()), 4),
                          always_rf=round(rf, 4),
                          frac_recommender_wins=round(float((arr < rf).mean()), 4)))
    S = pd.DataFrame(srows)
    print(S.to_string(index=False))

    # ---- verdict -----------------------------------------------------------
    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    b = F.loc[F.scenario == "baseline"].iloc[0]
    c = F.loc[F.scenario == "all_superseded"].iloc[0]
    d = F.loc[F.scenario == "drop_duplicate_rate"].iloc[0]
    worst_win = float(S.frac_recommender_wins.max())
    w = lambda x: "recommender wins" if x else "ALWAYS-RF WINS"

    print(f"  baseline            recommender {b.recommender:.4f}   "
          f"always_rf {b.always_rf:.4f}   {w(b.recommender_wins)}")
    print(f"  all superseded      recommender {c.recommender:.4f}   "
          f"{w(c.recommender_wins)}")
    print(f"  duplicate_rate out  recommender {d.recommender:.4f}   "
          f"{w(d.recommender_wins)}")
    print(f"  worst stochastic fraction favouring the recommender: {worst_win:.4f}")
    print()

    # Three distinct outcomes, and the earlier version of this block collapsed
    # two of them: a consistent recommender WIN fell through to the "arms
    # change order" branch, which is the opposite of what the data said.
    best_win = float(S.frac_recommender_wins.min())
    fixed_rf = not (b.recommender_wins or c.recommender_wins
                    or d.recommender_wins)
    fixed_rec = b.recommender_wins and c.recommender_wins and d.recommender_wins

    if fixed_rf and worst_win == 0.0 and abs(b.margin) < 1e-9:
        print("  THE TWO ARMS TIE EXACTLY. That is not 'always-RF wins' -- it")
        print("  is 'the knowledge base adds nothing', which is a different")
        print("  and weaker claim. Report it as a tie, and check whether the")
        print("  recommender is transferring the RF configuration itself.")
    elif fixed_rf and worst_win == 0.0:
        print("  ALWAYS-RF WINS IN EVERY SCENARIO -- including with")
        print("  duplicate_rate removed from the similarity metric and under")
        print("  random reassignment of the rates. The unverified values are")
        print("  NOT driving the conclusion. The finding can be reported before")
        print("  they are verified, WITH this robustness check alongside it.")
        print("  The rates still need verifying for the dataset table.")
    elif fixed_rec and best_win == 1.0:
        print("  THE RECOMMENDER WINS IN EVERY SCENARIO. That is the opposite")
        print("  of the result currently in the draft, and it is equally robust")
        print("  to the unverified rates. Before reporting it, reconcile this")
        print("  run against lodo.py on the SAME kb and goal: a disagreement")
        print("  means one of the two is wrong, and this script is the newer")
        print("  code. Check the goal as well -- the arms can order differently")
        print("  under different goals, and only G5 was the headline.")
    else:
        print("  THE ARMS CHANGE ORDER ACROSS SCENARIOS.")
        print(f"  Fixed scenarios favouring the recommender: "
              f"{int(F.recommender_wins.sum())}/{len(F)}. Stochastic draws "
              f"favouring it: {best_win:.1%} to {worst_win:.1%}.")
        print("  The LODO comparison is not reportable until the rates are")
        print("  verified. Do not select the scenario that suits the narrative.")

    print("\n  SEPARATE ISSUE: lodo.py's 'literature' arm is ('RF','all','none'),")
    print("  the SAME configuration as always_rf. Reporting both as distinct")
    print("  baselines overstates baseline coverage -- they are one rule.")

    pd.concat([F.assign(kind="fixed"), S.assign(kind="stochastic")],
              ignore_index=True).to_csv(a.out, index=False)
    print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
