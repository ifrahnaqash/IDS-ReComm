#!/usr/bin/env python3
"""
Diffs two sets of verified audit configurations, column by column.

Written to answer the open question in Section 6.2: profiler_split_check.py
found 8 columns changing MI-gate status when the held-out rows are removed,
but the gate decides what is SENT for classification, not what is DROPPED.
Only a diff of the FINAL configurations settles whether any drop decision
actually moves.

The printed run output already shows one change -- CICIoT2023 flags
['Number', 'ack_count'] on the full sample and ['Number'] on the training
partition -- but the leakage list is only part of DROP_COLS. This reports
leakage, redundancy and the full drop set separately, because they come from
different stages and a change in each means something different:

    leakage_columns     the probe + LLM path. A change here alters the
                        paper's Table 6 scoring.
    duplicate_columns   the redundancy path. A change here alters Section 5.6.
    DROP_COLS           what the pipeline would actually remove.

USAGE
    python diff_audit_configs.py --a audit_runs/deprimed \
                                 --b audit_runs_trainonly/deprimed
    python diff_audit_configs.py --a ... --b ... --label-a full --label-b train-only
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path


def canon(n: str) -> str:
    return str(n).strip().lower().replace("_", "-")


def load_configs(d: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not d.is_dir():
        sys.exit(f"ABORT: not a directory: {d}")
    for f in sorted(d.glob("*_verified_config.json")):
        ds = f.name.replace("_verified_config.json", "")
        try:
            out[canon(ds)] = {"_name": ds, **json.loads(f.read_text())}
        except Exception as e:
            print(f"  could not read {f.name}: {e}")
    if not out:
        sys.exit(f"ABORT: no *_verified_config.json under {d}")
    return out


def dupe_names(cfg: dict) -> list[str]:
    return sorted({d.get("column") for d in cfg.get("duplicate_columns", [])
                   if isinstance(d, dict) and d.get("column")})


def show(tag: str, a: list[str], b: list[str], la: str, lb: str) -> bool:
    sa, sb = set(a), set(b)
    if sa == sb:
        print(f"    {tag:20} identical  ({len(sa)}): {sorted(sa) if sa else '[]'}")
        return False
    only_a, only_b = sorted(sa - sb), sorted(sb - sa)
    print(f"    {tag:20} CHANGED")
    print(f"        {la:<12} ({len(sa)}): {sorted(sa)}")
    print(f"        {lb:<12} ({len(sb)}): {sorted(sb)}")
    if only_a:
        print(f"        dropped only in {la}: {only_a}")
    if only_b:
        print(f"        dropped only in {lb}: {only_b}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="first config directory")
    ap.add_argument("--b", required=True, help="second config directory")
    ap.add_argument("--label-a", default="full")
    ap.add_argument("--label-b", default="train-only")
    ap.add_argument("--out", default="audit_config_diff.csv")
    args = ap.parse_args()

    A, B = load_configs(Path(args.a)), load_configs(Path(args.b))
    shared = sorted(set(A) & set(B))
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))

    print("=" * 96)
    print(f"{args.label_a}  =  {args.a}")
    print(f"{args.label_b}  =  {args.b}")
    print("=" * 96)
    if only_a:
        print(f"\nonly in {args.label_a}: {[A[k]['_name'] for k in only_a]}")
    if only_b:
        print(f"only in {args.label_b}: {[B[k]['_name'] for k in only_b]}")
    if not shared:
        sys.exit("\nABORT: no datasets in common.")

    rows, changed_any = [], []
    for k in shared:
        a, b = A[k], B[k]
        print(f"\n  {a['_name']}")
        c1 = show("leakage_columns", a.get("leakage_columns", []),
                  b.get("leakage_columns", []), args.label_a, args.label_b)
        c2 = show("duplicate_columns", dupe_names(a), dupe_names(b),
                  args.label_a, args.label_b)
        c3 = show("DROP_COLS", a.get("DROP_COLS", []), b.get("DROP_COLS", []),
                  args.label_a, args.label_b)
        if c1 or c2 or c3:
            changed_any.append(a["_name"])
        rows.append(dict(dataset=a["_name"],
                         leakage_changed=c1, redundancy_changed=c2,
                         drop_cols_changed=c3,
                         leakage_a="; ".join(sorted(a.get("leakage_columns", []))),
                         leakage_b="; ".join(sorted(b.get("leakage_columns", []))),
                         drop_a="; ".join(sorted(a.get("DROP_COLS", []))),
                         drop_b="; ".join(sorted(b.get("DROP_COLS", [])))))

    print("\n" + "=" * 96)
    print("VERDICT")
    print("=" * 96)
    if changed_any:
        print(f"  {len(changed_any)} of {len(shared)} dataset(s) change a final decision: "
              f"{changed_any}")
        print("\n  The MI-gate instability is NOT confined to triage. Section 6.2")
        print("  must say that removing the held-out rows changes what the agent")
        print("  drops, not merely what it examines.")
    else:
        print(f"  0 of {len(shared)} datasets change any final decision.")
        print("\n  The gate flips alter which columns are examined and nothing")
        print("  that is dropped. Section 6.2 can say the threat is bounded.")

    try:
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\n  Written: {args.out}")
    except Exception as e:
        print(f"\n  (csv not written: {e})")


if __name__ == "__main__":
    main()
