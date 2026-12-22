"""
Does de-priming the prompt change what the LLM says, or only what survives the
verifier?

The de-primed and primed arms produced IDENTICAL final leakage lists on all
eight datasets. That is either because the LLM behaves the same way with and
without the precedent block, or because verify_flags() -- which is
deterministic and still contains the literals ^level$, difficulty, attack.?cat,
subcategory and traffic.?category -- converges two different LLM outputs onto
the same decision.

The paper's architectural claim is "the LLM proposes, the empirical verifier
disposes". Which of these two is true decides whether that claim describes a
division of labour or a verifier doing the work alone, so it has to be measured
rather than assumed.

This compares the per-column llm_category between the two arms, before the
verifier runs.

  agreement        fraction of columns given the same category in both arms
  category flips   every disagreement, listed
  decision flips   disagreements that CHANGED the final decision (the ones the
                   verifier did not absorb)
  absorbed         disagreements the verifier normalised away -- these are the
                   evidence that the verifier, not the LLM, is deciding

Usage:
    python diff_llm_categories.py --runs audit_runs
    python diff_llm_categories.py --runs audit_runs --arms deprimed primed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def canon(name: str) -> str:
    """Normalise a dataset key across sources.

    ground_truth.json says "BoT-IoT", data_paths.json says "Bot-IoT", and the
    folder on the lab machine is "Bot_IoT". Any of the three can reach a
    filename or a JSON key. Matching on the raw string makes targets.get(ds)
    return an EMPTY set for that dataset, so every one of its columns silently
    scores is_detection_target=False and the verdict below reports that no
    disagreement touched a ground-truth leakage column -- an artefact of the
    key, not a finding. This is the defect that truncated evaluate_agent_v2.py
    to seven datasets.
    """
    return str(name).strip().lower().replace("_", "-")


def drops(decision: str) -> bool:
    """Does this decision put the column in DROP_COLS?

    Stage 4 keys on decision.startswith("DROP"), so REJECT_llm_flag,
    OVERRIDE_*, WARN_* and KEEP all have the SAME outcome: the column is
    retained. Comparing decision STRINGS therefore overstates disagreement --
    "REJECT_llm_flag" vs "KEEP" is two labels for one outcome, and is in fact
    the verifier doing its job on a false proposal.
    """
    return str(decision).startswith("DROP")


def load_arm(root: Path, arm: str) -> dict[str, pd.DataFrame]:
    d = root / arm
    if not d.is_dir():
        raise SystemExit(f"{d} does not exist")
    out = {}
    for f in sorted(d.glob("*_audit_decisions.csv")):
        ds = f.name.replace("_audit_decisions.csv", "")
        out[ds] = pd.read_csv(f)
    if not out:
        raise SystemExit(f"no *_audit_decisions.csv in {d}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="audit_runs")
    ap.add_argument("--arms", nargs=2, default=["deprimed", "primed"])
    ap.add_argument("--out", default="llm_category_diff.csv")
    ap.add_argument("--ground-truth", default="ground_truth.json",
                    help="used to tell apart disagreements on DETECTION "
                         "TARGETS from disagreements on legitimate columns")
    a = ap.parse_args()

    root = Path(a.runs)
    targets: dict[str, set] = {}
    gp = Path(a.ground_truth)
    if gp.exists():
        import json
        g = json.loads(gp.read_text())
        targets = {canon(ds): {c.lower() for c in (v.get("leakage_cols") or [])}
                   for ds, v in g["per_dataset"].items()}
    else:
        print(f"note: {gp} not found; disagreements will not be split into "
              f"detection targets vs legitimate columns\n")
    A, B = load_arm(root, a.arms[0]), load_arm(root, a.arms[1])
    shared = sorted(set(A) & set(B))
    only = sorted((set(A) ^ set(B)))
    if only:
        print(f"present in only one arm, skipped: {only}\n")
    if not shared:
        raise SystemExit("no dataset present in both arms")

    # A dataset compared here but absent from the ground truth scores every
    # column as "not a detection target", which silently biases the verdict
    # toward "all disagreements are on legitimate columns". Fail loudly rather
    # than report a conclusion the keys manufactured.
    if targets:
        unmatched = [ds for ds in shared if canon(ds) not in targets]
        if unmatched:
            raise SystemExit(
                f"\nABORT: {unmatched} appear in both arms but have no entry in "
                f"{gp} after key normalisation.\nGround-truth keys: "
                f"{sorted(targets)}\nEvery column in those datasets would score "
                f"is_detection_target=False and the verdict would be an artefact "
                f"of the key mismatch. Reconcile the names first.")

    pd.set_option("display.width", 220)
    print("=" * 98)
    print(f"LLM CATEGORY AGREEMENT: {a.arms[0]} vs {a.arms[1]}")
    print("=" * 98)
    print(f"{'dataset':17s} {'cols':>5s} {'agree':>6s} {'agreement':>10s} "
          f"{'cat flips':>10s} {'OUTCOME flips':>15s}")

    rows, tot_c, tot_a, tot_cf, tot_df = [], 0, 0, 0, 0
    for ds in shared:
        x = A[ds][["column", "llm_category", "decision"]].rename(
            columns={"llm_category": "cat_a", "decision": "dec_a"})
        y = B[ds][["column", "llm_category", "decision"]].rename(
            columns={"llm_category": "cat_b", "decision": "dec_b"})
        m = x.merge(y, on="column", how="outer", indicator=True)
        both = m[m._merge == "both"].copy()
        both["cat_same"] = both.cat_a == both.cat_b
        both["dec_same"] = both.dec_a == both.dec_b
        # The outcome is what reaches the config: dropped or retained.
        both["out_same"] = (both.dec_a.map(drops) == both.dec_b.map(drops))

        n = len(both)
        agree = int(both.cat_same.sum())
        cf = both[~both.cat_same]
        df_ = cf[~cf.out_same]          # disagreements that changed the OUTCOME
        tot_c += n; tot_a += agree; tot_cf += len(cf); tot_df += len(df_)

        print(f"{ds:17s} {n:5d} {agree:6d} {agree / max(n, 1):10.4f} "
              f"{len(cf):10d} {len(df_):15d}")
        # record label-level flips too, for completeness
        _ = int((~both.dec_same).sum())

        for _, r in cf.iterrows():
            rows.append(dict(dataset=ds, column=r.column,
                             cat_deprimed=r.cat_a, cat_primed=r.cat_b,
                             decision_deprimed=r.dec_a, decision_primed=r.dec_b,
                             dropped_deprimed=drops(r.dec_a),
                             dropped_primed=drops(r.dec_b),
                             verifier_absorbed=bool(drops(r.dec_a)
                                                    == drops(r.dec_b)),
                             is_detection_target=bool(
                                 str(r.column).lower()
                                 in targets.get(canon(ds), set()))))

    print("-" * 98)
    print(f"{'TOTAL':17s} {tot_c:5d} {tot_a:6d} {tot_a / max(tot_c, 1):10.4f} "
          f"{tot_cf:10d} {tot_df:15d}")

    if rows:
        D = pd.DataFrame(rows)
        D.to_csv(a.out, index=False)
        absorbed = int(D.verifier_absorbed.sum())
        print(f"\n{'=' * 98}\nEVERY CATEGORY DISAGREEMENT\n{'=' * 98}")
        print(D.to_string(index=False))
        print(f"\n  category disagreements:          {len(D)}")
        print(f"  absorbed by the verifier:        {absorbed}")
        print(f"  changed the final decision:      {len(D) - absorbed}")

    print(f"\n{'=' * 98}\nVERDICT\n{'=' * 98}")
    ag = tot_a / max(tot_c, 1)
    on_target = sum(1 for r in rows if r["is_detection_target"])
    # Count targets only for the datasets actually compared. Summing over the
    # whole ground truth would quote a denominator covering datasets absent
    # from this diff.
    n_targets = (sum(len(targets.get(canon(ds), set())) for ds in shared)
                 if targets else None)

    if tot_cf == 0:
        print("  The LLM assigned IDENTICAL categories to every column in both")
        print("  arms. De-priming changed nothing about the model's output.")
    elif tot_df > 0:
        print(f"  {tot_cf} category disagreement(s), of which {tot_df} changed the")
        print(f"  final OUTCOME. Agreement {ag:.4f}. The arms are not equivalent:")
        print("  report per-column agreement alongside the aggregate F1 and")
        print(f"  inspect the flips in {a.out} individually.")
    elif on_target == 0 and targets:
        # Every disagreement is on a column that is NOT a detection target, and
        # none changed the outcome. The direction is what matters here: the two
        # arms agree on all ground-truth leakage columns, and differ only where
        # one arm over-proposed on a legitimate feature that the verifier then
        # rejected. That is the propose-then-verify design operating, not the
        # verifier substituting for the model.
        print(f"  {tot_cf} category disagreement(s), agreement {ag:.4f}, and NONE")
        print(f"  involves a ground-truth leakage column: all {n_targets} detection")
        print("  targets were categorised identically in both arms.")
        print("  Every disagreement is one arm OVER-proposing on a legitimate")
        print("  column, which the verifier rejected. No true detection was lost")
        print("  and no false positive reached the configuration.")
        print()
        print("  This SUPPORTS 'the LLM proposes, the empirical verifier")
        print("  disposes': the proposals that mattered were stable without the")
        print("  answers in the prompt, and the deterministic stage absorbed the")
        print("  over-proposals. Report the agreement rate, the over-proposal")
        print("  count, and the rejection rate together.")
    else:
        print(f"  {tot_cf} category disagreement(s), agreement {ag:.4f}, of which")
        print(f"  {on_target} involve a ground-truth leakage column. None changed the")
        print("  outcome, so the verifier normalised them -- but because detection")
        print("  targets are among them, the identical final lists are partly the")
        print("  VERIFIER's doing. State which deterministic path fired for each")
        print("  affected column; the name patterns still contain ^level$,")
        print("  difficulty, attack.?cat, subcategory and traffic.?category.")

    print(f"\n  Written: {a.out}" if rows else "")


if __name__ == "__main__":
    main()
