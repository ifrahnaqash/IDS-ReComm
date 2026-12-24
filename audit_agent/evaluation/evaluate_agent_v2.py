"""
Corrected evaluation of the audit agent's leakage detection.

Replaces the aggregate figures the manuscript currently reports. Addresses the
reviewer's Major Comment 5 ("the evaluation set is small, the verifier was
tuned on the data it is evaluated on, and the reported figures are too coarse")
and the macro-average objection.

WHAT THIS DOES THAT THE OLD EVALUATOR DID NOT

1. Reports TP/FP/FN per dataset AND pooled, naming every false positive and
   false negative, rather than a precision/recall/F1 triple per dataset.

2. Handles the undefined-F1 case explicitly. CIC-IDS2017 has no ground-truth
   leakage columns and the agent flagged none, so tp=fp=fn=0 and F1 is 0/0.
   The old evaluator scored that 1.0, which inflates every macro average. Here
   it is excluded from macro and the exclusion is stated.

3. Gives interval estimates, using the right method for each quantity:

   * Precision and recall are single proportions, so they get EXACT
     Clopper-Pearson binomial intervals. This matters because recall is 23/23.
     A bootstrap over a sample with zero failures resamples zero failures every
     time and returns the degenerate interval [1.000, 1.000], which would be a
     false claim of certainty. Clopper-Pearson on 23/23 gives [0.852, 1.000] --
     the honest statement that perfect recall on 23 columns is consistent with
     a true recall as low as 85%.

   * F1 is a ratio of two correlated proportions with no closed form, so it
     gets a bootstrap over column decisions.

4. Reports macro under every defensible denominator rather than picking one.

5. Supports a sensitivity check on a disputed column. Pass --adjudicate to
   move a column into the ground truth and see the effect.

   NO REPORTED FIGURE USES THIS FLAG. Every precision, recall and F1 in the
   paper is scored against the frozen pre-agent ground truth exactly as
   committed. Amending that ground truth with a column the agent itself raised
   would make the denominator depend on the system being scored, which is why
   Bot-IoT's 'seq' stays a false positive in the headline numbers even though
   the dataset's own documentation describes it as a collection artefact.
   The flag exists so a reader can quantify that choice, not to replace it.

RESAMPLING UNIT
  The bootstrap resamples COLUMN DECISIONS, not datasets. With eight datasets
  there is no useful dataset-level interval -- which is also why the manuscript
  is right that a Wilcoxon test over these pairs has no power.

Usage:
    python evaluate_agent_v2.py --configs audit_runs/deprimed
    python evaluate_agent_v2.py --configs audit_runs/deprimed \\
        --compare audit_runs/primed
    python evaluate_agent_v2.py --configs audit_runs/deprimed \\
        --adjudicate "Bot-IoT:seq"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import beta
except ImportError:
    sys.exit("scipy required: pip install scipy")


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial confidence interval for k successes in n trials.

    Correct at the boundaries, where the normal approximation and the bootstrap
    both fail: k == n gives an upper bound of exactly 1.0 and a lower bound that
    reflects the sample size rather than collapsing to 1.0.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def f1_of(tp: int, fp: int, fn: int) -> float | None:
    if tp + fp + fn == 0:
        return None
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def canon(name: str) -> str:
    """Canonical dataset key.

    Dataset names are spelled inconsistently across artifacts -- the frozen
    ground truth says "BoT-IoT", data_paths.json says "Bot-IoT". Keying on the
    raw string silently drops a whole dataset from the evaluation, which is
    exactly what happened on the first run of this script.
    """
    return str(name).strip().lower().replace("_", "-")


def load_predictions(d: Path) -> dict[str, set]:
    out = {}
    for f in sorted(d.glob("*_verified_config.json")):
        cfg = json.loads(f.read_text())
        ds = cfg.get("DATASET") or f.name.split("_verified_config")[0]
        out[canon(ds)] = {c.strip().lower()
                          for c in (cfg.get("leakage_columns") or [])}
    if not out:
        sys.exit(f"no *_verified_config.json in {d}")
    return out


def score(pred: dict[str, set], gt: dict[str, set],
          adjudicated: dict[str, set]) -> pd.DataFrame:
    """Per-dataset confusion counts, with disputed columns reclassified."""
    rows = []
    missing = [ds for ds in gt if canon(ds) not in pred]
    if missing:
        # Hard stop. A dataset absent from the predictions is not a row in a
        # table, it is a silently truncated evaluation: every pooled figure
        # below would be computed over the wrong denominator.
        raise SystemExit(
            f"\nABORT: no prediction found for {missing}.\n"
            f"  ground truth keys:  {sorted(gt)}\n"
            f"  prediction keys:    {sorted(pred)}\n"
            f"  Dataset names are matched case-insensitively with '_' treated\n"
            f"  as '-', so this means the run genuinely did not produce a\n"
            f"  verified_config.json for those datasets. Re-run them before\n"
            f"  scoring, or the pooled figures will be wrong.")
    for ds in sorted(gt):
        g = set(gt[ds]) | adjudicated.get(canon(ds), set())
        p = pred[canon(ds)]
        tp, fp, fn = sorted(g & p), sorted(p - g), sorted(g - p)
        rows.append(dict(dataset=ds, status="ok", tp=len(tp), fp=len(fp),
                         fn=len(fn), f1=f1_of(len(tp), len(fp), len(fn)),
                         false_positives="; ".join(fp),
                         false_negatives="; ".join(fn)))
    return pd.DataFrame(rows)


def bootstrap_f1(decisions: list[str], n_boot: int = 10_000,
                 seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap over column decisions ('tp' / 'fp' / 'fn')."""
    rng = np.random.default_rng(seed)
    arr = np.array(decisions)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n_boot):
        s = rng.choice(arr, size=len(arr), replace=True)
        tp = int((s == "tp").sum()); fp = int((s == "fp").sum())
        fn = int((s == "fn").sum())
        v = f1_of(tp, fp, fn)
        if v is not None:
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def report(name: str, S: pd.DataFrame, held_out: str = "CICIoT2023") -> dict:
    pd.set_option("display.width", 240)
    ok = S[S.status == "ok"].copy()
    TP, FP, FN = int(ok.tp.sum()), int(ok.fp.sum()), int(ok.fn.sum())

    print("=" * 100)
    print(f"{name}  —  PER-DATASET LEAKAGE DETECTION")
    print("=" * 100)
    disp = ok.copy()
    disp["F1"] = disp.f1.map(lambda v: "undefined" if v is None else f"{v:.4f}")
    print(disp[["dataset", "tp", "fp", "fn", "F1", "false_positives",
                "false_negatives"]].to_string(index=False))

    undef = ok[ok.f1.isna()].dataset.tolist()
    print(f"\n  F1 undefined (no ground-truth leakage, none predicted): {undef}")

    prec = TP / (TP + FP) if TP + FP else float("nan")
    rec = TP / (TP + FN) if TP + FN else float("nan")
    pl, ph = clopper_pearson(TP, TP + FP)
    rl, rh = clopper_pearson(TP, TP + FN)
    f1p = f1_of(TP, FP, FN)
    dec = ["tp"] * TP + ["fp"] * FP + ["fn"] * FN
    bl, bh = bootstrap_f1(dec)

    # The micro pool must be reported under BOTH denominators. Pooling all
    # eight datasets is asymmetric, not merely stricter: the held-out dataset
    # has no manual ground truth, so its false positives are counted while its
    # true positives cannot be, and it can only lower the score however the
    # agent behaves. Reporting only the all-eight figure understates precision
    # for a reason unconnected to accuracy; reporting only the audited-seven
    # figure conceals the agent's weakest behaviour. So: both, always.
    hk_m = canon(held_out)
    aud = ok[ok.dataset.map(canon) != hk_m]
    aTP, aFP, aFN = int(aud.tp.sum()), int(aud.fp.sum()), int(aud.fn.sum())
    apl, aph = clopper_pearson(aTP, aTP + aFP)
    arl, arh = clopper_pearson(aTP, aTP + aFN)
    abl, abh = bootstrap_f1(["tp"] * aTP + ["fp"] * aFP + ["fn"] * aFN)

    print("\n" + "=" * 100)
    print("POOLED (MICRO), WITH INTERVALS — BOTH DENOMINATORS")
    print("=" * 100)
    print(f"  [A] AUDITED ONLY (excludes held-out {held_out}) — report this as the headline")
    print(f"      tp {aTP}   fp {aFP}   fn {aFN}   decisions scored {aTP + aFP + aFN}")
    print(f"      precision {aTP/(aTP+aFP):.4f}   95% CI [{apl:.4f}, {aph:.4f}]   "
          f"(Clopper-Pearson, {aTP}/{aTP + aFP})")
    print(f"      recall    {aTP/(aTP+aFN):.4f}   95% CI [{arl:.4f}, {arh:.4f}]   "
          f"(Clopper-Pearson, {aTP}/{aTP + aFN})")
    print(f"      F1        {f1_of(aTP, aFP, aFN):.4f}   95% CI [{abl:.4f}, {abh:.4f}]")
    print(f"\n  [B] ALL DATASETS (counts {held_out} false positives; its true")
    print(f"      positives are unscoreable) — state this alongside [A], never alone")
    print(f"      tp {TP}   fp {FP}   fn {FN}   decisions scored {TP + FP + FN}")
    print(f"      precision {prec:.4f}   95% CI [{pl:.4f}, {ph:.4f}]   "
          f"(Clopper-Pearson, {TP}/{TP + FP})")
    print(f"      recall    {rec:.4f}   95% CI [{rl:.4f}, {rh:.4f}]   "
          f"(Clopper-Pearson, {TP}/{TP + FN})")
    print(f"      F1        {f1p:.4f}   95% CI [{bl:.4f}, {bh:.4f}]   "
          f"(percentile bootstrap, 10,000 resamples of column decisions)")
    if aFN == 0:
        print(f"\n  Recall is {aTP}/{aTP} — perfect on this sample. The interval is")
        print(f"  what makes that reportable: a true recall as low as {arl:.3f} is")
        print(f"  consistent with observing no misses in {aTP} columns. A bootstrap")
        print("  would have returned [1.000, 1.000] here, which would be wrong.")

    print("\n" + "=" * 100)
    print("MACRO, UNDER EVERY DEFENSIBLE DENOMINATOR")
    print("=" * 100)
    defined = ok[ok.f1.notna()]

    # Match the held-out dataset through canon() like every other dataset key.
    # A raw string comparison here fails silently in the one way that looks
    # plausible on screen: the two "excluding held-out" rows simply duplicate
    # the two "all datasets" rows, and nothing says the filter matched nothing.
    hk = canon(held_out)
    keep = ok.dataset.map(canon) != hk
    keep_d = defined.dataset.map(canon) != hk
    n_dropped = int((~keep).sum())
    if n_dropped != 1:
        raise SystemExit(
            f"\nABORT: held-out dataset {held_out!r} matched {n_dropped} rows, "
            f"expected exactly 1.\n  datasets present: "
            f"{sorted(ok.dataset)}\n  Pass the right name with --held-out. "
            f"Without this check the\n  'excluding held-out' rows would "
            f"silently repeat the 'all datasets' rows.")

    variants = [
        ("all datasets, undefined scored 1.0",
         ok.f1.fillna(1.0).mean(), len(ok)),
        ("all datasets, undefined EXCLUDED",
         defined.f1.mean(), len(defined)),
        (f"excluding held-out {held_out}, undefined scored 1.0",
         ok[keep].f1.fillna(1.0).mean(), int(keep.sum())),
        (f"excluding held-out {held_out} AND undefined",
         defined[keep_d].f1.mean(), int(keep_d.sum())),
    ]
    print(f"  {'denominator':52s} {'n':>3s} {'macro F1':>9s}")
    for lab, val, n in variants:
        print(f"  {lab:52s} {n:3d} {val:9.4f}")
    print("\n  The manuscript should state which of these it reports and why.")
    print("  The spread across them is the reviewer's point, not a detail.")

    return dict(name=name, tp=TP, fp=FP, fn=FN, precision=prec, recall=rec,
                f1=f1p, precision_ci=(pl, ph), recall_ci=(rl, rh),
                f1_ci=(bl, bh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--ground-truth", default="ground_truth.json")
    ap.add_argument("--held-out", default="CICIoT2023",
                    help="dataset withheld from the manual audit; excluded in "
                         "two of the four macro denominators. Matched "
                         "case-insensitively with '_' treated as '-'.")
    ap.add_argument("--adjudicate", nargs="*", default=[],
                    help="DATASET:column pairs to treat as TRUE leakage, e.g. "
                         "\"Bot-IoT:seq\". Use for a second annotator's ruling; "
                         "both scorings are printed.")
    ap.add_argument("--out", default="mc5_agent_evaluation.csv")
    a = ap.parse_args()

    gp = Path(a.ground_truth)
    if not gp.exists():
        sys.exit(f"{gp} not found (run_audit_batch.py --make-ground-truth)")
    g = json.loads(gp.read_text())
    # ground_truth_configs.json keys its map "datasets"; the file written by
    # run_audit_batch.py --make-ground-truth keys it "per_dataset". Accept both
    # so the released ground truth is runnable as shipped.
    block = g.get("per_dataset") or g.get("datasets")
    if block is None:
        sys.exit(f"{gp} has neither a 'per_dataset' nor a 'datasets' key; "
                 f"top-level keys are {list(g)}")
    gt = {ds: {c.strip().lower() for c in (v.get("leakage_cols") or [])}
          for ds, v in block.items()}

    adj: dict[str, set] = {}
    for item in a.adjudicate:
        if ":" not in item:
            sys.exit(f"--adjudicate expects DATASET:column, got {item!r}")
        ds, col = item.split(":", 1)
        adj.setdefault(canon(ds), set()).add(col.strip().lower())

    pred = load_predictions(Path(a.configs))
    S = score(pred, gt, {})
    r1 = report(Path(a.configs).name, S, a.held_out)
    S.to_csv(a.out, index=False)
    results = [r1]

    if adj:
        print("\n" + "#" * 100)
        print("ADJUDICATION SENSITIVITY")
        print("#" * 100)
        print("  reclassified as TRUE leakage: " +
              ", ".join(f"{d}:{c}" for d, cs in adj.items() for c in cs))
        print("  Report both scorings. A disputed column resolved in the")
        print("  agent's favour is a case where an automated audit corrected a")
        print("  manual one, which is a stronger result than the F1 change.\n")
        Sa = score(pred, gt, adj)
        results.append(report(f"{Path(a.configs).name} (adjudicated)", Sa,
                              a.held_out))
        Sa.to_csv(a.out.replace(".csv", "_adjudicated.csv"), index=False)

    if a.compare:
        print("\n" + "#" * 100)
        print(f"COMPARISON ARM: {a.compare}")
        print("#" * 100)
        Sc = score(load_predictions(Path(a.compare)), gt, {})
        results.append(report(Path(a.compare).name, Sc, a.held_out))

    if len(results) > 1:
        print("\n" + "=" * 100)
        print("SUMMARY")
        print("=" * 100)
        print(f"  {'arm':44s} {'tp':>3s} {'fp':>3s} {'fn':>3s} {'P':>7s} "
              f"{'R':>7s} {'F1':>7s}")
        for r in results:
            print(f"  {r['name']:44s} {r['tp']:3d} {r['fp']:3d} {r['fn']:3d} "
                  f"{r['precision']:7.4f} {r['recall']:7.4f} {r['f1']:7.4f}")

    print(f"\nWritten: {a.out}")


if __name__ == "__main__":
    main()
