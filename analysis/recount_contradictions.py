#!/usr/bin/env python3
"""Recompute the contradictory-label counts for all eight benchmarks.

Table 1 of the manuscript gives HIKARI-2021 as 68,485, which direct measurement
puts at 69,336. The published figure is almost exactly 2 x 34,246, the number of
contradicted groups, which suggests the column was produced by assuming every
contradicted group holds exactly two rows. The real mean on HIKARI is 2.0247, so
any dataset with three-row groups is undercounted by the same mechanism. This
recomputes the column from the files.

Each dataset is measured on its own frozen drop list, read from
ground_truth_configs.json, under the rows-in-groups convention, over every file
the dataset ships.

Two things the manuscript's own definition requires, and that a naive count
gets wrong, are handled here:

  * dtype unification. A column read as int in one shard and float in another
    hashes differently for the same value, so no two such rows ever match. Pass
    one decides one dtype per column across all files; pass two hashes with it.
  * embedded header rows. CSE-CIC-IDS2018 repeats its header 59 times inside
    the data. Those rows are dropped before type inference, not after.

    python recount_contradictions.py --data-map data_paths.json \
        --gt ground_truth_configs.json
    python recount_contradictions.py --dataset HIKARI-2021 \
        --csv '/data/HIKARI/*.csv' --gt ground_truth_configs.json
"""
from __future__ import annotations
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 400_000

# Table 1 as published, for comparison
PUBLISHED = {
    "NSL-KDD": 219, "UNSW-NB15": 452, "CIC-IDS2017": 1008,
    "CSE-CIC-IDS2018": 24556, "Bot-IoT": 0, "ToN-IoT": 0,
    "HIKARI-2021": 69336, "CICIoT2023": 469133,
}


def files_for(pattern: str) -> list[str]:
    p = Path(pattern)
    if p.is_dir():
        out = sorted(str(x) for x in p.glob("*.csv"))
    else:
        out = sorted(glob.glob(pattern))
    if not out:
        sys.exit(f"no CSV files matched {pattern!r}")
    return out


def drop_header_rows(part: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    c0 = part.columns[0]
    bad = part[c0].astype(str).str.strip() == str(c0).strip()
    n = int(bad.sum())
    return (part.loc[~bad] if n else part), n


def decide_dtypes(paths: list[str], label: str) -> tuple[set[str], int]:
    """Pass one: a column is numeric only if it parses as numeric everywhere."""
    numeric: set[str] | None = None
    headers = 0
    for f in paths:
        for part in pd.read_csv(f, chunksize=CHUNK, low_memory=False, dtype=str):
            part.columns = [c.strip() for c in part.columns]
            part, n = drop_header_rows(part)
            headers += n
            if part.empty:
                continue
            here = set()
            for c in part.columns:
                if c == label:
                    continue
                v = part[c].dropna()
                if v.empty or pd.to_numeric(v, errors="coerce").notna().all():
                    here.add(c)
            numeric = here if numeric is None else (numeric & here)
    return (numeric or set()), headers


BENIGN_DEFAULT = {"0", "0.0", "benign", "benigntraffic", "normal",
                  "false", "background"}


def measure(name: str, paths: list[str], keep: list[str], label: str,
            positive: str | None, benign: str | None = None) -> dict:
    numeric, headers = decide_dtypes(paths, label)
    benign_set = ({v.strip().lower() for v in benign.split(",")}
                  if benign else BENIGN_DEFAULT)
    seen: set = set()

    hashes: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    kept: list[str] | None = None
    total = 0

    for f in paths:
        for part in pd.read_csv(f, chunksize=CHUNK, low_memory=False, dtype=str):
            part.columns = [c.strip() for c in part.columns]
            part, _ = drop_header_rows(part)
            if part.empty:
                continue
            total += len(part)

            y_raw = part[label].astype(str).str.strip()
            if positive:
                pos = {v.strip().lower() for v in positive.split(",")}
                y = y_raw.str.lower().isin(pos).to_numpy()
            else:
                y = ~y_raw.str.lower().isin(benign_set)
            seen.update(y_raw.unique()[:40])

            if kept is None:
                missing = [c for c in keep if c not in part.columns]
                if missing:
                    raise KeyError(
                        f"{len(missing)} keep-list column(s) absent from the "
                        f"CSV: {missing[:6]}")
                kept = sorted(keep)
            feats = part[kept].copy()
            for c in kept:
                if c in numeric:
                    # astype is load-bearing: to_numeric alone infers int64
                    # in one chunk and float64 in another for the same
                    # value, which is the very defect this guards against
                    feats[c] = pd.to_numeric(
                        feats[c], errors="coerce").astype("float64")
            hashes.append(
                pd.util.hash_pandas_object(feats, index=False).to_numpy())
            labels.append(y)

    h = np.concatenate(hashes)
    y = np.concatenate(labels).astype(bool)
    order = np.argsort(h, kind="stable")
    hs, ys = h[order], y[order]
    starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    sizes = np.diff(np.r_[starts, hs.size])
    npos = np.add.reduceat(ys.astype(np.int64), starts)
    nneg = sizes - npos

    con = (npos > 0) & (nneg > 0)
    groups = int(con.sum())
    rows = int(sizes[con].sum())
    mean_sz = rows / groups if groups else 0.0

    return dict(dataset=name, files=len(paths), rows=total,
                positives=int(y.sum()),
                prevalence=round(float(y.mean()), 6),
                label_values=" | ".join(sorted(map(str, seen))[:8]),
                features=len(kept or []), numeric_cols=len(numeric),
                header_rows_dropped=headers, distinct_vectors=int(starts.size),
                contradicted_groups=groups, rows_in_groups=rows,
                rows_removed_convention=rows - groups,
                mean_group_size=round(mean_sz, 4),
                two_times_groups=2 * groups,
                irreducible=int(np.minimum(npos, nneg).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="ground_truth_configs.json, for LABEL_COL")
    ap.add_argument("--keep", required=True,
                    help="pipeline_keep.json, the grid's modelled feature set")
    ap.add_argument("--data-map", help='JSON of {"Dataset": "path or glob"}')
    ap.add_argument("--dataset")
    ap.add_argument("--csv")
    ap.add_argument("--positive-values")
    ap.add_argument("--benign-values",
                    help="comma-separated benign tokens; overrides the default set")
    ap.add_argument("--out", default="contradictions_recount.csv")
    a = ap.parse_args()

    gt = json.loads(Path(a.gt).read_text())["datasets"]
    keepmap = json.loads(Path(a.keep).read_text())

    # the two files disagree on one dataset's spelling
    def gt_entry(name: str):
        for k in (name, name.replace("Bot", "BoT"), name.replace("BoT", "Bot")):
            if k in gt:
                return gt[k]
        return None

    if a.data_map:
        jobs = list(json.loads(Path(a.data_map).read_text()).items())
    elif a.dataset and a.csv:
        jobs = [(a.dataset, a.csv)]
    else:
        sys.exit("pass --data-map, or both --dataset and --csv")

    out = []
    for name, pattern in jobs:
        cfg = gt_entry(name)
        if cfg is None:
            print(f"\n!! {name}: no entry in {a.gt}, skipped")
            continue
        label = cfg.get("LABEL_COL")
        keep = [c.strip() for c in (keepmap.get(name) or [])]
        if not label or not keep:
            print(f"\n!! {name}: missing LABEL_COL or keep list, skipped")
            continue
        print(f"\n{'='*70}\n{name}\n{'='*70}")
        paths = [f for f in files_for(pattern)
                 if Path(f).resolve() != Path(a.out).resolve()]
        print(f"  keep ({len(keep)}): {keep[:5]} ...")
        print(f"  label: {label!r}")
        try:
            r = measure(name, paths, keep, label, a.positive_values,
                        a.benign_values)
        except Exception as e:                      # noqa: BLE001
            print(f"  FAILED: {type(e).__name__}: {e}")
            continue
        pub = PUBLISHED.get(name)
        print(f"  {'label values seen':26s} {r['label_values']}")
        print(f"  {'positives':26s} {r['positives']:>14,}"
              f"   prevalence {r['prevalence']}")
        for k in ("files", "rows", "features", "numeric_cols",
                  "header_rows_dropped", "distinct_vectors",
                  "contradicted_groups", "rows_in_groups",
                  "rows_removed_convention", "mean_group_size",
                  "two_times_groups", "irreducible"):
            print(f"  {k:26s} {r[k]:>14,}" if isinstance(r[k], int)
                  else f"  {k:26s} {r[k]:>14}")
        if pub is not None:
            d = r["rows_in_groups"] - pub
            verdict = "MATCHES" if d == 0 else f"DIFFERS by {d:+,}"
            print(f"  {'Table 1 published':26s} {pub:>14,}   {verdict}")
            if d != 0 and r["two_times_groups"] == pub:
                print("    -> the published value equals 2 x groups exactly,")
                print("       confirming the two-rows-per-group assumption.")
        out.append(r)

    if out:
        pd.DataFrame(out).to_csv(a.out, index=False)
        print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
