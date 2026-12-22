"""
MC3: does the audit agent's label-conditioned triage depend on test rows?

profile_dataset() computes mutual information between every column and the
label on a sample of whatever file it is pointed at. That MI gates which
columns become leakage candidates (mi_normalised >= 0.30 in
llm_auditor_core.triage). No train/test partition exists at that point, so on
datasets without a designated split the triage is label-conditioned on rows
that later land in the test partition.

The exposure is narrow, and it is worth being exact about it:

  * The agent only ever REMOVES columns it judges to be leakage or identifiers.
    Removing a too-predictive column lowers measured performance, so the usual
    direction of selection bias is inverted.
  * MI is one of five triage triggers. Name patterns, heuristic flags, string
    dtype and tiny cardinality do not use the label at all.
  * For NSL-KDD and UNSW-NB15 the audit path is the designated TRAINING file,
    so the agent never saw the test partition in the first place.

What is left is a threshold question: could a column sit close enough to 0.30
that including the future test rows changes whether it is triaged? This script
measures that directly instead of arguing about it.

For each dataset it loads the same sample the audit used (same seed, same row
budget, same file spread), holds out a stratified 20% as a stand-in for the
test partition, and profiles the full sample and the 80% remainder. It reports

  candidate-set difference   columns whose MI-gate status flips
  near-threshold columns     |MI - 0.30| < margin on either side
  largest MI shift           how far any column moved
  label-free triggers        whether heuristic flags differ (they should not)

It does not re-run the LLM. If the candidate set is identical the LLM receives
the same columns, so the downstream stages are unchanged by construction; if
it differs, re-run run_audit_batch.py on the training partition for that
dataset and diff the verified configs.

Usage:
    python profiler_split_check.py --data-map data_paths.json
    python profiler_split_check.py --data-map data_paths.json --only HIKARI-2021
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profiler_core import (_binarise_label, detect_label_column,  # noqa: E402
                           load_sample, profile_dataset)

# Must match run_audit_batch.py, or this checks a different sample from the
# one the audit actually profiled.
SEED = 42
MAX_SAMPLE_ROWS = 200_000
MAX_FILES = 20
MI_GATE = 0.30          # llm_auditor_core._MI_SUSPICION_THRESHOLD


def mi_table(profile: dict) -> dict[str, dict]:
    return {c["name"]: dict(mi=c.get("mi_normalised"),
                            flags=tuple(sorted(c.get("heuristic_flags") or [])))
            for c in profile["columns"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-map", default="data_paths.json")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--holdout", type=float, default=0.20)
    ap.add_argument("--margin", type=float, default=0.05,
                    help="report columns with |MI - gate| below this")
    ap.add_argument("--out", default="profiler_split_check.csv")
    a = ap.parse_args()

    p = Path(a.data_map)
    if not p.exists():
        sys.exit(f"{p} does not exist")
    paths = json.loads(p.read_text())

    rows, summary = [], []
    for ds, path in paths.items():
        if a.only and ds not in a.only:
            continue
        if isinstance(path, dict):
            path = path.get("all") or path.get("train") or path.get("path")
        print("=" * 100)
        print(ds)
        print("=" * 100)
        try:
            df = load_sample(str(path), max_rows=MAX_SAMPLE_ROWS, seed=SEED,
                             max_files=MAX_FILES, verbose=False)
        except Exception as exc:
            print(f"  SKIPPED: could not load ({exc})\n")
            continue

        label = detect_label_column(df)
        if label is None:
            print("  SKIPPED: no label column detected\n")
            continue
        y, _ = _binarise_label(df[label])
        if len(np.unique(y)) < 2:
            print("  SKIPPED: the sample holds a single class\n")
            continue

        idx = np.arange(len(df))
        tr, _te = train_test_split(idx, test_size=a.holdout, stratify=y,
                                   random_state=SEED)
        full = mi_table(profile_dataset(df, label_col=label, seed=SEED))
        train = mi_table(profile_dataset(df.iloc[np.sort(tr)].reset_index(drop=True),
                                         label_col=label, seed=SEED))

        flips, near, flag_diff = [], [], []
        max_shift, max_col = 0.0, None
        for col, f in full.items():
            t = train.get(col)
            if t is None or f["mi"] is None or t["mi"] is None:
                continue
            shift = abs(f["mi"] - t["mi"])
            if shift > max_shift:
                max_shift, max_col = shift, col
            gate_f, gate_t = f["mi"] >= MI_GATE, t["mi"] >= MI_GATE
            if gate_f != gate_t:
                flips.append(col)
            if min(abs(f["mi"] - MI_GATE), abs(t["mi"] - MI_GATE)) < a.margin:
                near.append(col)
            if f["flags"] != t["flags"]:
                flag_diff.append(col)
            rows.append(dict(dataset=ds, column=col, mi_full=f["mi"],
                             mi_train_only=t["mi"], shift=round(shift, 6),
                             gate_full=gate_f, gate_train_only=gate_t,
                             gate_flips=gate_f != gate_t,
                             flags_differ=f["flags"] != t["flags"]))

        n_gate = sum(1 for f in full.values()
                     if f["mi"] is not None and f["mi"] >= MI_GATE)
        print(f"  sample rows {len(df):,}   train-only rows {len(tr):,}   "
              f"columns {len(full)}")
        print(f"  columns over the MI gate on the full sample: {n_gate}")
        print(f"  largest MI shift: {max_shift:.4f} ({max_col})")
        print(f"  near the gate (within {a.margin}): {near or 'none'}")
        print(f"  heuristic flags differing: {flag_diff or 'none'}")
        if flips:
            print(f"  MI-GATE STATUS FLIPS: {flips}")
            for c in flips:
                print(f"      {c}: full {full[c]['mi']:.4f}  "
                      f"train-only {train[c]['mi']:.4f}")
        else:
            print("  MI-gate candidate set IDENTICAL with and without the "
                  "held-out rows")
        summary.append(dict(dataset=ds, columns=len(full), over_gate=n_gate,
                            flips=len(flips), near_gate=len(near),
                            max_shift=round(max_shift, 4)))
        print()

    if not summary:
        sys.exit("nothing checked")

    S = pd.DataFrame(summary)
    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(S.to_string(index=False))
    total_flips = int(S.flips.sum())
    print()
    if total_flips == 0:
        print("  No column changes MI-gate status on any dataset when the")
        print("  held-out rows are removed. The LLM would have received the")
        print("  same candidate columns from training rows alone, so the")
        print("  audit's decisions do not depend on test-partition labels.")
        print("  Report this check, the gate value and the largest MI shift.")
    else:
        print(f"  {total_flips} column(s) change MI-gate status. For each")
        print("  affected dataset, re-run run_audit_batch.py on the training")
        print("  partition and diff the verified config against the current")
        print("  one. A flip matters only if it changes a final DROP decision.")
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
