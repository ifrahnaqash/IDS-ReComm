#!/usr/bin/env python3
"""
AUTHORITATIVE duplicate-rate measurement. Supersedes verify_duplicate_rates.py
and dup_convention_check.py, both of which get a piece of this wrong.

Four specifications, all of them explicit, because the reconciliation of
18-19 Nov 2026 showed that every one of them moves the number:

  1. COLUMN SET      -- the modelled features plus the label (--keep-json).
                        Leaving an identifier in forces the rate to ~0:
                        UNSW-NB15 reads 0.0000 with `id`, 0.3976 without.

  2. PARTITION       -- every file the dataset ships, not whichever one the
                        path map happened to point at. UNSW-NB15 is 0.4224 on
                        its training file and 0.3976 over train+test.

  3. CONVENTION      -- [A] every row in a duplicate group, or [B] only the
                        rows a dedup step removes (one fewer per group).
                        These differ by g/(g-1): 1.08x on CICIoT2023 (mean
                        group 13.1) and 1.91x on Bot-IoT (mean group 2.1).
                        Both are reported; [B] is the de-duplication rate.

  4. DTYPE UNIFICATION -- THE ONE EVERYONE MISSES. Row hashing is
                        dtype-sensitive: int64 5 and float64 5.0 hash
                        differently. pandas infers dtypes PER FILE and PER
                        CHUNK, so a column that is integer in one shard and
                        float in another makes identical rows unmatchable.
                        Measured effect: CICIoT2023 0.5104 -> 0.5334.
                          CICIoT2023: 4 of 40 columns vary (int64/float64)
                          CSE-CIC-IDS2018: 78 of 84 vary, AND include 'str',
                            because 59 repeated header rows put the literal
                            text "ACK Flag Cnt" inside a numeric column.
                        This script fixes both by deciding one canonical
                        dtype per column up front and casting every chunk to
                        it before hashing.

It also DROPS repeated header rows rather than counting them as data, which
verify_duplicate_rates.py reported but still included in its denominator.

Memory: two passes, chunked. The row set is never held entire.

USAGE
    python measure_duplicate_rates_final.py --paths data_paths.json \
           --keep-json pipeline_keep.json --out duplicate_rates_final.csv
    # then, to rewrite the properties file the recommender reads:
    python measure_duplicate_rates_final.py --paths data_paths.json \
           --keep-json pipeline_keep.json --update-props dataset_properties.csv
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

CHUNK = 500_000
LABEL_CANDIDATES = ["label", "Label", "attack", "attack_cat", "type", "class"]


def canon(n: str) -> str:
    return str(n).strip().lower().replace("_", "-")


def files_for(spec: str) -> list[str]:
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.csv")))
    return sorted(glob.glob(spec)) if any(c in spec for c in "*?[") else [spec]


def union_columns(files: list[str]) -> list[str]:
    """Header-only read. Intersection would silently drop Src IP / Dst IP on
    CSE-CIC-IDS2018, where one daily file carries four columns the rest lack."""
    seen: list[str] = []
    for f in files:
        try:
            cols = [str(c).strip() for c in
                    pd.read_csv(f, nrows=0).columns]
        except Exception as e:
            print(f"      header unreadable, skipping {os.path.basename(f)}: {e}")
            continue
        for c in cols:
            if c not in seen:
                seen.append(c)
    return seen


def pick_label(cols: list[str], forced: str | None) -> str | None:
    if forced:
        return forced if forced in cols else None
    for c in LABEL_CANDIDATES:
        if c in cols:
            return c
    return None


def drop_header_rows(part: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """A repeated header row has its first cell equal to the first column's
    name. 59 of these sit inside CSE-CIC-IDS2018 and are what force 78 of its
    84 columns to object dtype."""
    if part.empty:
        return part, 0
    c0 = part.columns[0]
    try:
        bad = part[c0].astype(str).str.strip() == str(c0).strip()
        n = int(bad.sum())
        return (part.loc[~bad], n) if n else (part, 0)
    except Exception:
        return part, 0


def decide_dtypes(files: list[str], kept: list[str], probe: int) -> dict[str, str]:
    """Pass 1. One canonical dtype per column, decided across ALL shards, so
    that pass 2 hashes comparable values. A column is numeric if every shard
    that has non-null values can parse them; otherwise it is a trimmed string."""
    numeric: dict[str, bool] = {c: True for c in kept}
    for f in files:
        try:
            part = pd.read_csv(f, nrows=probe, low_memory=False)
        except Exception:
            continue
        part.columns = [str(c).strip() for c in part.columns]
        part, _ = drop_header_rows(part)
        for c in kept:
            if c not in part.columns or not numeric[c]:
                continue
            s = part[c].dropna()
            if s.empty:
                continue
            if pd.to_numeric(s, errors="coerce").isna().any():
                numeric[c] = False
    return {c: ("num" if numeric[c] else "str") for c in kept}


def measure(name: str, spec: str, keep: list[str] | None,
            forced_label: str | None, probe: int, verbose: bool = True) -> dict | None:
    files = files_for(spec)
    if not files:
        print(f"  no files matched {spec!r}")
        return None

    uni = union_columns(files)
    if not uni:
        print("  no readable headers")
        return None
    label = pick_label(uni, forced_label)

    if keep:
        kept = [c for c in uni if c in set(keep)]
        if label and label not in kept:
            kept = kept + [label]
        missing = sorted(set(keep) - set(uni))
        if missing:
            print(f"  WARNING: {len(missing)} keep-list column(s) absent: {missing[:6]}")
    else:
        kept = list(uni)

    if not kept:
        print("  keep list matched nothing")
        return None

    dt = decide_dtypes(files, kept, probe)
    n_str = sum(v == "str" for v in dt.values())
    if verbose:
        print(f"  files {len(files)}   columns hashed {len(kept)}   "
              f"label {label!r}")
        print(f"  canonical dtypes: {len(kept)-n_str} numeric, {n_str} string")

    h_with: list[np.ndarray] = []
    h_feat: list[np.ndarray] = []
    total = 0
    header_rows = 0

    for f in files:
        for part in pd.read_csv(f, chunksize=CHUNK, low_memory=False):
            part.columns = [str(c).strip() for c in part.columns]
            part, nh = drop_header_rows(part)
            header_rows += nh
            if part.empty:
                continue
            part = part.reindex(columns=kept)

            # Cast to the canonical dtype. THIS is what makes the hash
            # comparable across shards.
            for c in kept:
                if dt[c] == "num":
                    part[c] = pd.to_numeric(part[c], errors="coerce").astype("float64")
                else:
                    part[c] = part[c].astype("string").str.strip()

            h_with.append(pd.util.hash_pandas_object(part, index=False)
                          .to_numpy().astype(np.uint64))
            feats = part.drop(columns=[label]) if label in part.columns else part
            h_feat.append(pd.util.hash_pandas_object(feats, index=False)
                          .to_numpy().astype(np.uint64))
            total += len(part)

    if total == 0:
        print("  zero rows after dropping header rows")
        return None

    out: dict = dict(dataset=name, files=len(files), rows=total,
                     columns_hashed=len(kept), string_columns=n_str,
                     label_col=label, header_rows_dropped=header_rows)

    for tag, H in (("with_label", np.concatenate(h_with)),
                   ("features_only", np.concatenate(h_feat))):
        vals, counts = np.unique(H, return_counts=True)
        grp = counts[counts > 1]
        rows_in_groups = int(grp.sum())
        rows_removed = int((grp - 1).sum())
        out[f"{tag}_A_rows_in_groups"] = rows_in_groups / total
        out[f"{tag}_B_rows_removed"] = rows_removed / total
        out[f"{tag}_groups"] = int(grp.size)
        out[f"{tag}_mean_group"] = (rows_in_groups / grp.size) if grp.size else float("nan")

    # Identical features, conflicting label.
    out["contradictory_rows"] = int(
        round((out["features_only_A_rows_in_groups"]
               - out["with_label_A_rows_in_groups"]) * total))

    exp = total * total / 2**64
    out["expected_false_collisions"] = exp

    if verbose:
        if header_rows:
            print(f"  repeated header rows DROPPED: {header_rows}")
        print(f"  rows {total:,}")
        print(f"  [A] rows in groups / n   {out['with_label_A_rows_in_groups']:.6f}")
        print(f"  [B] rows removed  / n    {out['with_label_B_rows_removed']:.6f}"
              "   <- the de-duplication rate")
        print(f"      groups {out['with_label_groups']:,}   "
              f"mean group size {out['with_label_mean_group']:.4f}")
        print(f"  contradictory rows       {out['contradictory_rows']:,}")
        print(f"  expected false collisions {exp:.3g}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--keep-json")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--label")
    ap.add_argument("--probe", type=int, default=200_000,
                    help="rows per shard used to decide canonical dtypes")
    ap.add_argument("--out", default="duplicate_rates_final.csv")
    ap.add_argument("--update-props", metavar="CSV",
                    help="rewrite duplicate_rate in this properties file from "
                         "convention B with_label, backing up the original")
    a = ap.parse_args()

    paths = json.load(open(a.paths))
    keeps = {canon(k): v for k, v in (json.load(open(a.keep_json)) if a.keep_json else {}).items()}
    if a.keep_json:
        print(f"keep lists loaded for {len(keeps)} dataset(s)\n")

    targets = list(paths)
    if a.only:
        want = {canon(x) for x in a.only}
        targets = [t for t in targets if canon(t) in want]
        if not targets:
            sys.exit(f"ABORT: --only matched nothing. keys: {sorted(paths)}")

    rows = []
    for t in targets:
        print("=" * 100); print(t); print("=" * 100)
        if a.keep_json and canon(t) not in keeps:
            sys.exit(f"ABORT: no keep list for {t!r}. Hashing it on raw columns "
                     f"would silently give a different definition from the rest.")
        r = measure(t, paths[t], keeps.get(canon(t)), a.label, a.probe)
        if r:
            rows.append(r)
        print()

    if not rows:
        sys.exit("nothing measured")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print("=" * 100); print("SUMMARY  (B = de-duplication rate, the one to report)")
    print("=" * 100)
    print(df[["dataset", "files", "rows", "columns_hashed", "header_rows_dropped",
              "with_label_A_rows_in_groups", "with_label_B_rows_removed",
              "with_label_mean_group", "contradictory_rows"]]
          .rename(columns={"with_label_A_rows_in_groups": "A_in_groups",
                           "with_label_B_rows_removed": "B_removed",
                           "with_label_mean_group": "mean_grp",
                           "header_rows_dropped": "hdr_dropped"})
          .to_string(index=False))
    print(f"\n  Written: {a.out}")

    if a.update_props:
        p = pd.read_csv(a.update_props)
        bak = a.update_props.replace(".csv", "_PRE_FINAL_DUPRATE.csv")
        p.to_csv(bak, index=False)
        key = {canon(r["dataset"]): r["with_label_B_rows_removed"] for _, r in df.iterrows()}
        if "dataset" not in p.columns or "duplicate_rate" not in p.columns:
            sys.exit(f"ABORT: {a.update_props} lacks 'dataset' or 'duplicate_rate'")
        before = p["duplicate_rate"].copy()
        p["duplicate_rate"] = [key.get(canon(d), r) for d, r in
                               zip(p["dataset"], p["duplicate_rate"])]
        unmatched = [d for d in p["dataset"] if canon(d) not in key]
        p["cleanliness"] = 1.0 - p["duplicate_rate"]
        p.to_csv(a.update_props, index=False)
        print(f"\n  backup: {bak}")
        print(f"  updated: {a.update_props}  (duplicate_rate and cleanliness)")
        for d, b, n in zip(p["dataset"], before, p["duplicate_rate"]):
            mark = "" if abs(b - n) < 1e-12 else "   CHANGED"
            print(f"    {d:18} {b:.6f} -> {n:.6f}{mark}")
        if unmatched:
            print(f"\n  NOT UPDATED (not measured in this run): {unmatched}")
            print("  Re-run without --only, or those rows keep their old values.")
        print("\n  Now re-run recommend.py, lodo.py and lodo_robustness.py.")


if __name__ == "__main__":
    main()
