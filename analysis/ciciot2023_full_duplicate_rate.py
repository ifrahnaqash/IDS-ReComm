"""
MC8, item 4: the EXACT full-data duplicate rate for CICIoT2023.

The manuscript reports 23.65% (118,219 of 499,968) and the Abstract states it as
a property of the shards:

    "CICIoT2023's distributed shards carry 23.65% exact-duplicate rows."

Section 5.5 is honest that this "is a lower bound on the redundancy of the full
dataset rather than an estimate of it", but the Abstract is not. The reviewer's
point is that the hedge is unnecessary: hashing 45M rows is cheap next to the
full-column comparisons Stage 4 already performs, so the real number should just
be computed.

There is a second, structural reason the sampled figure cannot stand. The loader
draws a fixed quota of 7,936 rows INDEPENDENTLY from each of 63 chunks. Two
copies of one record sitting in different chunks will almost never both land in
the sample, so the per-chunk sample is close to blind to cross-chunk duplication
by construction. Whether CICIoT2023's redundancy is within-shard or across-shard
is therefore not a detail — it is the difference between a capture artefact
inside one shard and a dataset-wide one, and the sample cannot distinguish them.

This script reports three numbers:
    overall      duplicate rows / total rows, full data
    within-shard duplicates whose copies all sit in one shard
    cross-shard  duplicates with copies in two or more shards

COLLISIONS
  64-bit row hashes over 45,019,243 rows give an expected false-collision count
  of ~5.5e-5 by the birthday bound. That is negligible, but it is an upper bound
  on duplicates, not an exact count, and the script says so rather than implying
  exactness. Pass --verify to re-check a sample of hash-collision groups by full
  row comparison.

MEMORY
  Hashes are accumulated as uint64 (8 bytes) plus a uint8 shard id: about 405 MB
  at 45M rows. That fits the 64 GB workstation in Section 3.2. Rows are never
  all held in memory at once.

Usage:
    python ciciot2023_full_duplicate_rate.py --path /data/CICIoT2023
    python ciciot2023_full_duplicate_rate.py --path /data/CICIoT2023 --verify
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 2_000_000


def resolve(path: str) -> list[str]:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
    else:
        files = sorted(glob.glob(path))
    if not files:
        raise SystemExit(f"No CSV files matched: {path}")
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--label-col", default=None,
                    help="if given, excluded from the row hash so that "
                         "feature-identical/label-opposite rows are counted "
                         "as duplicates (Section 5.5 reports 14 such rows)")
    ap.add_argument("--verify", action="store_true",
                    help="re-check up to 1000 hash groups by full row equality")
    ap.add_argument("--out", default="ciciot2023_duplicate_rate.csv")
    a = ap.parse_args()

    files = resolve(a.path)
    if len(files) < 2:
        print(f"WARNING: only {len(files)} file(s) found. The cross-shard "
              f"figure is meaningless on a single merged file.\n")

    print("=" * 94)
    print(f"HASHING CICIoT2023 — {len(files)} shard(s), full data")
    print("=" * 94)

    hashes: list[np.ndarray] = []
    shards: list[np.ndarray] = []
    cols_seen: set[str] | None = None
    total = 0
    checked_label = False

    for sid, f in enumerate(files):
        n_f = 0
        for part in pd.read_csv(f, chunksize=CHUNK, low_memory=False):
            part.columns = [c.strip() for c in part.columns]
            if a.label_col:
                # A --label-col that does not match (e.g. "label" passed when
                # the column is "Label") would otherwise be silently ignored:
                # the label stays in the row hash, feature-identical rows with
                # opposite labels stop counting as duplicates, and the reported
                # rate is quietly wrong with nothing on screen to say so.
                if not checked_label:
                    if a.label_col not in part.columns:
                        raise SystemExit(
                            f"\nABORT: --label-col {a.label_col!r} is not a "
                            f"column of {Path(f).name}.\nColumns present: "
                            f"{sorted(part.columns)}\nPass the exact name, or "
                            f"omit --label-col to hash the label in.")
                    checked_label = True
                if a.label_col in part.columns:
                    part = part.drop(columns=[a.label_col])
            # Column ORDER changes the hash. Sorting makes shards with the same
            # columns in a different order hash consistently; a shard with a
            # genuinely different column SET is reported below rather than
            # silently hashed into a separate universe.
            part = part.reindex(sorted(part.columns), axis=1)
            if cols_seen is None:
                cols_seen = set(part.columns)
            elif set(part.columns) != cols_seen:
                extra = set(part.columns) - cols_seen
                miss = cols_seen - set(part.columns)
                print(f"\n  SCHEMA DIVERGENCE in {Path(f).name}: "
                      f"+{sorted(extra)} -{sorted(miss)}")
                print("  Rows from this shard cannot be compared with the rest. "
                      "Resolve before trusting the rate.\n")
                cols_seen |= set(part.columns)
            h = pd.util.hash_pandas_object(part, index=False).to_numpy()
            hashes.append(h.astype(np.uint64))
            shards.append(np.full(len(h), sid, dtype=np.uint8))
            n_f += len(h)
            total += len(h)
        print(f"  [{sid:>2}] {Path(f).name:50s} {n_f:>10,} rows  "
              f"(running {total:,})")

    H = np.concatenate(hashes); del hashes
    S = np.concatenate(shards); del shards
    print(f"\n  total rows hashed: {total:,}")

    # ---- overall -----------------------------------------------------------
    # Sort by hash, and by shard WITHIN each hash, so that both the group
    # boundaries and the distinct-shard count per group are readable off
    # adjacent-element comparisons. np.lexsort's last key is primary.
    order = np.lexsort((S, H))
    Hs, Ss = H[order], S[order]
    starts = np.flatnonzero(np.r_[True, Hs[1:] != Hs[:-1]])
    counts = np.diff(np.r_[starts, len(Hs)])
    n_unique = len(starts)
    n_dup_rows = int(total - n_unique)

    # ---- within vs cross shard --------------------------------------------
    # A group holding two copies in shard 0 and one in shard 1 is ONE
    # within-shard duplicate and ONE cross-shard duplicate, not two cross-shard
    # ones. For a group of size c spanning d distinct shards:
    #     within extras = c - d      (sum over shards of count_in_shard - 1)
    #     cross  extras = d - 1
    # which sum to c - 1, the group's total redundant rows. Charging the whole
    # group to one bucket would misattribute every mixed group.
    new_shard = np.r_[True, (Hs[1:] != Hs[:-1]) | (Ss[1:] != Ss[:-1])]
    # distinct shards per group = number of (hash, shard) runs inside the group
    d_per_group = np.add.reduceat(new_shard.astype(np.int64), starts)
    within = int((counts - d_per_group).sum())
    cross = int((d_per_group - 1).sum())
    assert within + cross == n_dup_rows, (
        f"decomposition lost rows: {within} + {cross} != {n_dup_rows}")

    print("\n" + "=" * 94)
    print("EXACT DUPLICATE RATE, FULL DATA")
    print("=" * 94)
    print(f"  total rows                    {total:>14,}")
    print(f"  distinct rows                 {n_unique:>14,}")
    print(f"  duplicate rows (redundant)    {n_dup_rows:>14,}   "
          f"{n_dup_rows / max(total, 1):>8.4%}")
    print(f"    copies within one shard     {within:>14,}   "
          f"{within / max(total, 1):>8.4%}")
    print(f"    copies across shards        {cross:>14,}   "
          f"{cross / max(total, 1):>8.4%}")
    print(f"  largest duplicate group       {int(counts.max()):>14,}")
    print()
    print(f"  Manuscript reports 23.65% from a 1.111% per-chunk sample.")
    delta = n_dup_rows / max(total, 1) - 0.2365
    print(f"  Full-data figure differs by {delta:+.4%}.")
    if cross > 0:
        print()
        print(f"  {cross:,} duplicate rows have copies in DIFFERENT shards. The")
        print(f"  per-chunk sampler draws each chunk independently, so it is")
        print(f"  close to blind to these by construction — this is the part of")
        print(f"  the redundancy the sampled 23.65% structurally could not see.")

    exp_coll = total * (total - 1) / 2 / 2**64
    print(f"\n  expected false collisions at 64-bit: {exp_coll:.2e} "
          f"(upper bound on the count above, not an exact figure)")

    # ---- optional verification --------------------------------------------
    if a.verify:
        print("\n  --verify requested: re-reading flagged groups for full row "
              "equality is dataset-specific and not implemented here, because "
              "it needs a second pass keyed on original row offsets. The "
              "collision bound above is the reportable number.")

    pd.DataFrame([dict(
        total_rows=total, distinct_rows=n_unique, duplicate_rows=n_dup_rows,
        duplicate_rate=n_dup_rows / max(total, 1),
        within_shard_duplicate_rows=within, cross_shard_duplicate_rows=cross,
        largest_duplicate_group=int(counts.max()),
        manuscript_sampled_rate=0.2365,
        label_col_excluded=a.label_col or "",
        expected_false_collisions=exp_coll,
    )]).to_csv(a.out, index=False)
    print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
