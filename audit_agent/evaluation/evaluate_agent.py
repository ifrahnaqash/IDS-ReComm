"""
IDS-ReComm Audit Agent — Evaluation

Scores automated audit outputs against the frozen manual ground truth.

Computes, per dataset and in aggregate:
  - Leakage-detection precision / recall / F1 on DROP_COLS
    (label-derived + identifier + timestamp columns)
  - CAT_COLS agreement (Jaccard)
  - Exact-config match (DROP_COLS and CAT_COLS both identical to ground truth)

Two agent modes are compared to quantify the LLM's contribution (ablation):
  - "verified": full pipeline (LLM proposes -> empirical verifier disposes)
  - "mock":     heuristic-only (MOCK_LLM=True), no semantic reasoning

Optionally also scores the raw LLM proposal (pre-verification) if the audit
report includes it, to measure how much the verifier corrects.

Usage:
    python evaluate_agent.py \
        --ground_truth ground_truth_configs.json \
        --verified_dir path/to/verified_configs \
        --mock_dir path/to/mock_configs

Each *_dir should contain files named {DATASET}_verified_config.json
(as emitted by the audit notebook's Stage 4).
"""

import argparse
import json
import os
from pathlib import Path


def _norm(name: str) -> str:
    """Normalise a column name for comparison: strip whitespace, casefold.

    Ground-truth and agent outputs can differ only by leading/trailing spaces
    (CIC-IDS2017 ships columns with leading spaces) — those should not count as
    disagreements.
    """
    return name.strip().casefold()


def _set(cols) -> set:
    return {_norm(c) for c in (cols or [])}


def prf(pred: set, truth: set) -> dict:
    """Precision, recall, F1 for a predicted set against a truth set."""
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if not truth else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else (1.0 if not truth and not pred else 0.0))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives": sorted(pred - truth),
        "false_negatives": sorted(truth - pred),
    }


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return round(len(a & b) / len(a | b), 4) if (a | b) else 1.0


def load_config(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def evaluate_dir(configs_dir: Path, ground_truth: dict) -> dict:
    """Score every {DATASET}_verified_config.json in a directory."""
    per_dataset = {}
    for name, gt in ground_truth["datasets"].items():
        candidates = [
            configs_dir / f"{name}_verified_config.json",
            configs_dir / f"{name}_config.json",
            configs_dir / f"{name}.json",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            per_dataset[name] = {"status": "MISSING"}
            continue

        cfg = load_config(found)
        pred_drop_all = _set(cfg.get("DROP_COLS"))
        pred_cat = _set(cfg.get("CAT_COLS"))
        # Columns the agent itself flagged as duplicates (redundancy), from its
        # duplicate_columns field. These must be scored ONLY against redundancy,
        # never counted as leakage errors.
        pred_dup = _set([d.get("column") for d in cfg.get("duplicate_columns", [])])

        # Ground-truth defect classes
        gt_leak = _set(gt.get("leakage_cols", gt["DROP_COLS"]))
        gt_redund = _set(gt.get("redundancy_cols", []))
        gt_pref = _set(gt.get("preference_cols", []))
        gt_cat = _set(gt["CAT_COLS"])

        # Preference columns have no objective answer — remove them from BOTH
        # predicted and truth so they neither help nor hurt the score.
        pred_drop = pred_drop_all - gt_pref

        # Leakage scoring: the agent's leakage claim is everything it dropped
        # EXCEPT what it dropped for redundancy (its own duplicate flags) and
        # except ground-truth redundancy columns. This prevents redundancy
        # detections (correct duplicate drops) from being mis-scored as leakage
        # false positives on datasets whose leakage set is empty.
        pred_leak = pred_drop - pred_dup - gt_redund
        leak = prf(pred_leak, gt_leak)

        # Redundancy scoring: the agent's duplicate flags vs ground-truth
        # redundancy. Scored only where ground truth has a redundancy set.
        if gt_redund:
            redund = prf(pred_dup, gt_redund)
        else:
            redund = None

        # Diagnostic: leakage columns the agent missed — did they go to CAT_COLS
        # (misrouted, still removed-ish) or vanish entirely (kept as features)?
        missed_leak = gt_leak - pred_leak
        misrouted_to_cat = sorted(missed_leak & pred_cat)
        missed_entirely = sorted(missed_leak - pred_cat)

        per_dataset[name] = {
            "status": "OK",
            "leakage_detection": leak,
            "redundancy_detection": redund,
            "misrouted_to_cat_cols": misrouted_to_cat,
            "missed_entirely": missed_entirely,
            "cat_cols_jaccard": jaccard(pred_cat, gt_cat),
            "exact_cat_match": pred_cat == gt_cat,
            "exact_leakage_match": pred_leak == gt_leak,
            "predicted": {"DROP_COLS": sorted(pred_drop_all), "CAT_COLS": sorted(pred_cat)},
            "ground_truth": {
                "leakage_cols": sorted(gt_leak),
                "redundancy_cols": sorted(gt_redund),
                "preference_cols": sorted(gt_pref),
                "CAT_COLS": sorted(gt_cat),
            },
        }
    return per_dataset


def aggregate(per_dataset: dict) -> dict:
    """Micro-averaged leakage detection across all scored datasets."""
    tp = fp = fn = 0
    exact = total = 0
    for name, r in per_dataset.items():
        if r.get("status") != "OK":
            continue
        total += 1
        exact += int(r["exact_leakage_match"] and r["exact_cat_match"])
        leak = r["leakage_detection"]
        tp += leak["tp"]; fp += leak["fp"]; fn += leak["fn"]
    micro_p = tp / (tp + fp) if (tp + fp) else 1.0
    micro_r = tp / (tp + fn) if (tp + fn) else 1.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)
                if (micro_p + micro_r) else 0.0)
    return {
        "datasets_scored": total,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "exact_config_match_rate": round(exact / total, 4) if total else 0.0,
        "total_tp": tp, "total_fp": fp, "total_fn": fn,
    }


def print_report(title: str, per_dataset: dict, agg: dict):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    hdr = f"{'Dataset':<18}{'Prec':>7}{'Rec':>7}{'F1':>7}{'CAT-J':>8}{'Exact':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in per_dataset.items():
        if r.get("status") != "OK":
            print(f"{name:<18}{'  — missing —':>36}")
            continue
        leak = r["leakage_detection"]
        exact = r["exact_leakage_match"] and r["exact_cat_match"]
        print(f"{name:<18}{leak['precision']:>7}{leak['recall']:>7}"
              f"{leak['f1']:>7}{r['cat_cols_jaccard']:>8}"
              f"{'✓' if exact else '✗':>7}")
    print("-" * len(hdr))
    print(f"{'MICRO AVG':<18}{agg['micro_precision']:>7}"
          f"{agg['micro_recall']:>7}{agg['micro_f1']:>7}"
          f"{'':>8}{agg['exact_config_match_rate']:>7}")
    print(f"\nDatasets scored: {agg['datasets_scored']}  |  "
          f"TP={agg['total_tp']} FP={agg['total_fp']} FN={agg['total_fn']}  |  "
          f"Exact-config matches: "
          f"{int(agg['exact_config_match_rate']*agg['datasets_scored'])}"
          f"/{agg['datasets_scored']}")

    # Surface disagreements for the paper's error analysis
    print("\nDisagreements:")
    any_disagree = False
    for name, r in per_dataset.items():
        if r.get("status") != "OK":
            continue
        leak = r["leakage_detection"]
        if leak["false_positives"] or leak["false_negatives"]:
            any_disagree = True
            print(f"  {name}:")
            if leak["false_negatives"]:
                print(f"    MISSED (in ground truth, not flagged): {leak['false_negatives']}")
            if leak["false_positives"]:
                print(f"    EXTRA  (flagged, not in ground truth): {leak['false_positives']}")
    if not any_disagree:
        print("  none — perfect agreement on all scored datasets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ground_truth", default="ground_truth_configs.json")
    ap.add_argument("--verified_dir", required=True,
                    help="Directory of {DATASET}_verified_config.json from full pipeline")
    ap.add_argument("--mock_dir", default=None,
                    help="Optional: directory of heuristic-only configs for ablation")
    ap.add_argument("--out", default="evaluation_results.json")
    args = ap.parse_args()

    ground_truth = load_config(Path(args.ground_truth))

    verified = evaluate_dir(Path(args.verified_dir), ground_truth)
    verified_agg = aggregate(verified)
    print_report("FULL PIPELINE (LLM + empirical verifier)", verified, verified_agg)

    output = {
        "verified": {"per_dataset": verified, "aggregate": verified_agg},
    }

    if args.mock_dir:
        mock = evaluate_dir(Path(args.mock_dir), ground_truth)
        mock_agg = aggregate(mock)
        print_report("ABLATION: HEURISTIC-ONLY (MOCK_LLM=True, no LLM)", mock, mock_agg)
        output["mock"] = {"per_dataset": mock, "aggregate": mock_agg}

        print(f"\n{'=' * 72}\nABLATION SUMMARY — contribution of the LLM layer\n{'=' * 72}")
        print(f"{'Metric':<24}{'Heuristic':>12}{'Full':>12}{'Δ':>10}")
        for k, label in [("micro_precision", "Precision"),
                         ("micro_recall", "Recall"),
                         ("micro_f1", "F1"),
                         ("exact_config_match_rate", "Exact-match rate")]:
            h, f = mock_agg[k], verified_agg[k]
            print(f"{label:<24}{h:>12}{f:>12}{f-h:>+10.4f}")

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWritten: {args.out}")


if __name__ == "__main__":
    main()
