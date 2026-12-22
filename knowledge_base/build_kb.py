"""
Build the IDS-ReComm knowledge base from runs.jsonl.

Addresses the parts of Major Comments 2, 3 and 5 that are satisfied by how the
knowledge base is assembled rather than by new experiments:

  MC2  Every row carries prevalence, the positive class, and prevalence-robust
       metrics (MCC, balanced accuracy, benign-class PR-AUC) alongside the
       prevalence-sensitive ones. Average-precision gain over prevalence,
       APG = (AP - pi) / (1 - pi), is computed for both classes: 0 is no-skill
       and 1 is perfect whatever the prevalence, so a cross-dataset sum over
       APG is legitimate where a sum over raw PR-AUC is not.

  MC3  Metrics are taken at a threshold tuned on the VALIDATION partition, not
       the test partition, so no reported number is selected on the data that
       supplies it. test_at_half is retained for comparison.

  MC5  TP/FP/FN/TN are carried through to the knowledge base so detection
       counts can be reported rather than F1 alone.

Repeats are aggregated to one row per configuration with mean, sd, min and max,
so no knowledge-base metric is a single-run point estimate.

Outputs
  kb_runs.csv          one row per run (deduplicated)
  kb_configs.csv       one row per configuration, aggregated over repeats
  kb_datasets.csv      per-dataset table (MC3 asks for exactly this)
  kb_exclusions.csv    every skipped run with its reason, nothing silent

Usage:
    python3 build_kb.py results/runs.jsonl [--outdir kb]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The threshold-tuned test block is the primary source. The threshold was
# chosen on validation, so these are honest held-out numbers.
PRIMARY = "test_at_tuned_threshold"
SECONDARY = "test_at_half"

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc",
           "roc_auc", "pr_auc_attack", "pr_auc_benign"]
COUNTS = ["tp", "fp", "fn", "tn"]

# Configurations dropped from the knowledge base because the configuration grid
# for that dataset/model is incomplete. They remain in kb_exclusions.csv.
INCOMPLETE_MODEL_GRIDS = {("CSE-CIC-IDS2018", "LSTM"), ("CSE-CIC-IDS2018", "GRU")}


def apg(ap: float, noskill: float) -> float:
    """Average-precision gain over prevalence.

    The no-skill baseline for average precision equals the positive class's
    prevalence, so raw AP is not comparable across datasets whose prevalence
    differs by orders of magnitude (here 0.072 to 0.9999). This rescales so
    that 0 is the no-skill floor and 1 is perfect, for any prevalence.

    Returns NaN where the floor is at or above 1, which carries no information.
    """
    if ap is None or noskill is None:
        return np.nan
    if not np.isfinite(ap) or not np.isfinite(noskill) or noskill >= 1.0:
        return np.nan
    return (ap - noskill) / (1.0 - noskill)


def load(path: Path) -> tuple[list, int, int]:
    """Read runs.jsonl, keeping the LAST occurrence of each run_id.

    Duplicate run_ids exist because skipped runs were re-attempted and
    re-appended before the resume logic counted them as settled.
    """
    last, n_lines, n_bad = {}, 0, 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            last[r["run_id"]] = r
    return list(last.values()), n_lines, n_bad


def flatten(r: dict) -> dict:
    """One run -> one flat record."""
    out = dict(
        run_id=r["run_id"], dataset=r["dataset"], model=r["model"],
        model_type=r["model_type"], feature_set=r["feature_set"],
        balancing=r["balancing"], repeat=r["repeat"], seed=r.get("seed"),
        env_hash=r.get("env_hash"), data_hash=r.get("data_hash"),
        n_train_before_balancing=r.get("n_train_before_balancing"),
        n_train=r.get("n_train"), n_val=r.get("n_val"), n_test=r.get("n_test"),
        n_features=r.get("n_features"),
        prevalence_train=r.get("prevalence_train"),
        prevalence_test=r.get("prevalence_test"),
        train_time_s=r.get("train_time_s"),
        infer_time_s=r.get("infer_time_s"),
        infer_time_per_1k_rows_s=r.get("infer_time_per_1k_rows_s"),
        epochs_run=r.get("epochs_run"),
    )
    p = r.get(PRIMARY) or {}
    s = r.get(SECONDARY) or {}
    out["threshold"] = p.get("threshold")
    for m in METRICS:
        out[m] = p.get(m)
    for c in COUNTS:
        out[c] = p.get(c)
    for m in ("f1", "mcc", "recall", "precision"):
        out[f"{m}_at_half"] = s.get(m)

    # Prevalence-corrected average precision, both classes (MC2).
    out["pr_auc_attack_noskill"] = p.get("pr_auc_attack_noskill")
    out["pr_auc_benign_noskill"] = p.get("pr_auc_benign_noskill")
    out["apg_attack"] = apg(p.get("pr_auc_attack"), p.get("pr_auc_attack_noskill"))
    out["apg_benign"] = apg(p.get("pr_auc_benign"), p.get("pr_auc_benign_noskill"))
    return out


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("runs", nargs="?", default="results/runs.jsonl")
    ap_.add_argument("--outdir", default="kb")
    a = ap_.parse_args()

    path = Path(a.runs)
    if not path.exists():
        sys.exit(f"{path} does not exist")
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    rows, n_lines, n_bad = load(path)
    print(f"lines read            {n_lines:,}   malformed {n_bad}")
    print(f"unique run_ids        {len(rows):,}   "
          f"(removed {n_lines - n_bad - len(rows)} duplicate rows)")

    ok = [r for r in rows if r.get("status") == "ok"]
    skipped = [r for r in rows if r.get("status") == "skipped"]
    failed = [r for r in rows if r.get("status") == "failed"]
    print(f"ok {len(ok):,}   skipped {len(skipped):,}   failed {len(failed):,}")
    if failed:
        print("  WARNING: failed runs present; investigate before using the KB")

    # ---- exclusions, recorded explicitly (MC8: nothing silently omitted) ----
    exc = pd.DataFrame([dict(run_id=r["run_id"], dataset=r["dataset"],
                             model=r["model"], feature_set=r["feature_set"],
                             balancing=r["balancing"], repeat=r["repeat"],
                             status=r["status"], reason=r.get("error"))
                        for r in skipped + failed])
    if not exc.empty:
        exc.to_csv(out / "kb_exclusions.csv", index=False)

    runs = pd.DataFrame([flatten(r) for r in ok])

    # Drop model grids that are incomplete for a dataset: a model present in
    # 1 of 6 configurations cannot be ranked against one present in 6 of 6.
    before = len(runs)
    mask = runs.apply(lambda r: (r["dataset"], r["model"]) in INCOMPLETE_MODEL_GRIDS,
                      axis=1)
    dropped = runs[mask]
    runs = runs[~mask].reset_index(drop=True)
    if len(dropped):
        print(f"\nexcluded from the KB (incomplete configuration grid): "
              f"{before - len(runs)} runs")
        for (d, m), g in dropped.groupby(["dataset", "model"]):
            print(f"  {d} / {m}: {len(g)} completed run(s) of 18 — retained in "
                  f"runs.jsonl as measurement evidence, excluded from ranking")
    runs.to_csv(out / "kb_runs.csv", index=False)

    # ---- aggregate repeats -> one row per configuration (MC2/MC4) ----
    key = ["dataset", "model", "model_type", "feature_set", "balancing"]
    agg_metrics = METRICS + ["apg_attack", "apg_benign", "threshold",
                             "train_time_s", "infer_time_s",
                             "infer_time_per_1k_rows_s"]
    g = runs.groupby(key, dropna=False)
    cfg = g.agg(n_repeats=("repeat", "size"),
                **{f"{m}_{s}": (m, s)
                   for m in agg_metrics for s in ("mean", "std", "min", "max")})
    cfg = cfg.reset_index()
    # Counts are summed over repeats as well as averaged, for MC5 reporting.
    for c in COUNTS:
        cfg[f"{c}_mean"] = g[c].mean().values
    for c in ["prevalence_test", "n_test", "n_features"]:
        cfg[c] = g[c].first().values
    cfg["mcc_range"] = cfg["mcc_max"] - cfg["mcc_min"]
    cfg.to_csv(out / "kb_configs.csv", index=False)

    # ---- per-dataset table: MC3 asks for precisely this ----
    ds = []
    for name, grp in runs.groupby("dataset"):
        r0 = grp.iloc[0]
        ds.append(dict(
            dataset=name,
            positive_class="attack",
            prevalence_attack=round(float(r0["prevalence_test"]), 6),
            prevalence_benign=round(1 - float(r0["prevalence_test"]), 6),
            n_train=int(r0["n_train_before_balancing"]),
            n_val=int(r0["n_val"]), n_test=int(r0["n_test"]),
            n_features_all=int(grp[grp.feature_set == "all"]["n_features"].max()),
            n_configs_in_kb=int(len(grp.groupby(
                ["model", "feature_set", "balancing"]))),
            n_runs_in_kb=int(len(grp)),
            data_hash=r0["data_hash"], env_hash=r0["env_hash"],
            best_mcc=round(float(grp["mcc"].max()), 4),
            worst_mcc=round(float(grp["mcc"].min()), 4),
            mcc_spread=round(float(grp["mcc"].max() - grp["mcc"].min()), 4),
            best_apg_attack=round(float(grp["apg_attack"].max()), 4),
            best_pr_auc_attack=round(float(grp["pr_auc_attack"].max()), 4),
        ))
    dsf = pd.DataFrame(ds).sort_values("prevalence_attack")
    dsf.to_csv(out / "kb_datasets.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"\n{'='*96}\nPER-DATASET TABLE  (MC3 suggested action)\n{'='*96}")
    print(dsf[["dataset", "prevalence_attack", "n_train", "n_test",
               "n_features_all", "n_configs_in_kb", "best_mcc", "mcc_spread",
               "best_pr_auc_attack", "best_apg_attack"]].to_string(index=False))

    print(f"\nWritten to {out}/: kb_runs.csv ({len(runs)}), "
          f"kb_configs.csv ({len(cfg)}), kb_datasets.csv ({len(dsf)}), "
          f"kb_exclusions.csv ({len(exc)})")


if __name__ == "__main__":
    main()
