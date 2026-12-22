#!/usr/bin/env python3
"""
Settles why two implementations of the SAME stated duplicate definition
disagree on CSE-CIC-IDS2018 (0.2574 vs 0.2569) and CICIoT2023 (0.5334 vs
0.5104).

MECHANISM UNDER TEST. pandas infers dtypes per file and per chunk. A count
column that happens to hold no missing values in shard 03 is inferred int64;
the same column in shard 41, where one value is blank, is inferred float64.
`pd.util.hash_pandas_object` hashes a value IN ITS DTYPE, so the integer 5 and
the float 5.0 receive different hashes and two genuinely identical rows never
match.

    verify_duplicate_rates.py   hashes each chunk with ITS OWN dtypes
                                -> cross-file duplicates are MISSED
                                -> rate is UNDERSTATED

    dup_convention_check.py     concatenates first, so pandas promotes to a
                                common dtype, THEN hashes
                                -> cross-file duplicates are found

If this script reports columns whose dtype varies across shards, that is the
cause, the larger figure is the correct one, and the paper must say that a
duplicate rate depends on dtype inference as well as on the column set.

If every column is dtype-stable, the mechanism is something else and the
disagreement needs chasing before either number is reported.

USAGE
    python dtype_consistency_check.py --paths data_paths.json --only CICIoT2023 CSE-CIC-IDS2018
    python dtype_consistency_check.py --paths data_paths.json          # all of them
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from collections import defaultdict
import pandas as pd


def canon(n: str) -> str:
    return str(n).strip().lower().replace("_", "-")


def files_for(spec: str) -> list[str]:
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.csv")))
    return sorted(glob.glob(spec)) if any(c in spec for c in "*?[") else [spec]


def check(name: str, spec: str, nrows: int | None) -> dict | None:
    fs = files_for(spec)
    if not fs:
        print(f"  no files matched {spec!r}"); return None
    if len(fs) == 1:
        print(f"  single file -- dtype inference cannot vary across shards. "
              f"Not affected.")
        return dict(dataset=name, files=1, varying_columns=0, affected=False)

    # Read only the header + a slice of each shard: dtype inference on a
    # prefix is what pandas would do for the first chunk anyway, and reading
    # 45M rows to answer a dtype question would be absurd.
    seen: dict[str, set[str]] = defaultdict(set)
    for f in fs:
        try:
            df = pd.read_csv(f, nrows=nrows, low_memory=False)
        except Exception as e:
            print(f"  could not read {os.path.basename(f)}: {e}"); continue
        for c, d in zip([str(x).strip() for x in df.columns], df.dtypes):
            seen[c].add(str(d))

    varying = {c: sorted(v) for c, v in seen.items() if len(v) > 1}
    print(f"  shards {len(fs)}   columns {len(seen)}   "
          f"rows inspected per shard {nrows if nrows else 'all'}")
    if varying:
        print(f"  COLUMNS WITH INCONSISTENT DTYPE ACROSS SHARDS: {len(varying)}")
        for c, ds in sorted(varying.items()):
            print(f"      {c:28} {ds}")
        print("\n  => dtype inference varies, so per-chunk hashing misses")
        print("     cross-shard duplicates. The LARGER rate is correct.")
    else:
        print("  every column dtype-stable across shards on the rows inspected.")
        print("  => dtype inference is NOT the cause here. Try a larger")
        print("     --nrows, then look elsewhere (NaN placement, mixed")
        print("     thousands separators, trailing whitespace).")
    return dict(dataset=name, files=len(fs), varying_columns=len(varying),
                affected=bool(varying),
                columns="; ".join(sorted(varying)) if varying else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--nrows", type=int, default=200_000,
                    help="rows to inspect per shard (default 200k; 0 = all)")
    ap.add_argument("--out", default="dtype_consistency_check.csv")
    a = ap.parse_args()

    paths = json.load(open(a.paths))
    targets = list(paths)
    if a.only:
        want = {canon(x) for x in a.only}
        targets = [t for t in targets if canon(t) in want]
        if not targets:
            sys.exit(f"ABORT: --only matched nothing. keys: {sorted(paths)}")

    rows = []
    for t in targets:
        print("=" * 100); print(t); print("=" * 100)
        r = check(t, paths[t], a.nrows or None)
        if r:
            rows.append(r)
        print()

    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(a.out, index=False)
        print("=" * 100); print("SUMMARY"); print("=" * 100)
        pd.set_option("display.width", 200)
        print(out[["dataset", "files", "varying_columns", "affected"]]
              .to_string(index=False))
        print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
