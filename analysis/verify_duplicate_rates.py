"""
Recompute every duplicate_rate in dataset_properties.csv from the raw data.

Seven of the eight rates carry a VERIFY marker; only CSE-CIC-IDS2018 is
CONFIRMED (4,243,428 / 16,232,943 from cse_final.log). Those rates are one of
four z-standardised features in the LODO similarity metric, so they bear
directly on the paper's central claim -- and because standardisation is over
all eight datasets, a single wrong value moves every dataset's position.

UNSW-NB15 additionally carries an unreconciled conflict: 0.3976 here against
42.4% reported elsewhere in our own work. The most likely explanation is that
the two figures count different partitions, which is why this script reports
train-only, test-only and union separately for the designated-split datasets
rather than a single number.

WHAT "DUPLICATE RATE" MEANS -- reported three ways, because the pipeline's
choice is not recoverable from the CSV and the three differ materially:

  with_label      rows identical across features AND label. Full-row
                  duplication.
  features_only   rows identical across features, ignoring the label. Always
                  >= with_label.
  contradictory   feature-identical rows carrying DIFFERENT labels. These are
                  the gap between the two above, and they are a finding in
                  their own right: the same observation labelled both ways.

A pipeline that dedups on full rows gets with_label; one that dedups on the
feature matrix gets features_only. Reporting one without saying which is how
a 2x discrepancy survives review.

METHOD
  64-bit row hashing in chunks, so the row set is never held in memory. Columns
  are sorted before hashing so that shards differing only in column ORDER hash
  consistently; a shard with a genuinely different column SET is reported, not
  silently folded in. The expected false-collision count is printed: it makes
  every figure an upper bound rather than an exact count.

PATH CONFIGURATION
  Pass --paths pointing at a JSON file. Several shapes are accepted, since
  data_paths.json may already be in one of them:

    {"NSL-KDD": {"train": "KDDTrain+.txt", "test": "KDDTest+.txt",
                 "label": "label"}}
    {"CIC-IDS2017": {"all": "E:/.../MachineLearningCVE", "label": "Label"}}
    {"ToN-IoT": "E:/Datasets/ToN-IoT/data.csv"}
    {"Bot-IoT": ["shard1.csv", "shard2.csv"]}

  A value may be a file, a directory (all *.csv beneath it, recursively) or a
  glob. "label" is optional; without it the label column is auto-detected from
  a candidate list and the choice is PRINTED, never applied silently.

Usage:
    python verify_duplicate_rates.py --paths data_paths.json
    python verify_duplicate_rates.py --paths data_paths.json --only UNSW-NB15
    python verify_duplicate_rates.py --paths data_paths.json --props dataset_properties.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 1_000_000

LABEL_CANDIDATES = [
    "label", "Label", " Label", "class", "Class", "attack", "Attack",
    "attack_cat", "type", "Type", "traffic_category", "Traffic Category",
    "category", "Category", "target", "Target",
]


def resolve(spec) -> list[str]:
    """A file, a directory, a glob, or a list of any of those."""
    if isinstance(spec, (list, tuple)):
        out: list[str] = []
        for s in spec:
            out.extend(resolve(s))
        return out
    spec = str(spec)
    if os.path.isdir(spec):
        files = sorted(glob.glob(os.path.join(spec, "**", "*.csv"), recursive=True))
        files += sorted(glob.glob(os.path.join(spec, "**", "*.txt"), recursive=True))
        return sorted(set(files))
    if os.path.isfile(spec):
        return [spec]
    g = sorted(glob.glob(spec))
    if not g:
        raise FileNotFoundError(spec)
    return g


def normalise_spec(v) -> dict:
    """Accept the several plausible shapes of a data_paths.json entry."""
    if isinstance(v, (str, list, tuple)):
        return {"all": v, "label": None}
    if isinstance(v, dict):
        out = {"label": v.get("label") or v.get("label_col")
               or v.get("target") or None}
        for k in ("train", "test", "all", "path", "paths", "files", "dir"):
            if k in v:
                out["all" if k in ("path", "paths", "files", "dir") else k] = v[k]
        if not any(k in out for k in ("train", "test", "all")):
            raise ValueError(f"no usable path key in {sorted(v)}")
        return out
    raise ValueError(f"unsupported spec type {type(v).__name__}")


def union_columns(files: list[str]) -> list[str]:
    """Column union across shards, read from headers only.

    The first version of this script hashed each chunk over ITS OWN columns.
    When a shard's schema diverged -- CSE-CIC-IDS2018's Thuesday-20-02-2018
    carries Flow ID, Src IP, Dst IP and Src Port that the other nine files lack
    -- rows from that shard were hashed in a different column space and could
    never match rows from the others. That SUPPRESSES the duplicate count
    silently, in the direction that makes a dataset look cleaner than it is.

    Reading only the header (nrows=0) makes the pre-pass almost free, so the
    union is established before any data is hashed. This also matches the
    pipeline's union-join loader (Section 6.1), where a column absent from a
    shard becomes NaN rather than removing the shard from comparison.
    """
    cols: list[str] = []
    seen: set[str] = set()
    for f in files:
        for c in pd.read_csv(f, nrows=0).columns:
            c = str(c).strip()
            if c not in seen:
                seen.add(c)
                cols.append(c)
    return sorted(cols)


def hash_partition(files: list[str], label: str | None,
                   drop: set[str] | None = None,
                   verbose: bool = True) -> dict:
    """Hash one partition twice: with and without the label column.

    `drop` holds columns to remove BEFORE hashing, matched case-insensitively.
    This is what reconciles the measurement with dataset_properties.csv: those
    recorded rates are computed on the POST-AUDIT feature matrix, after the
    audited leakage and identifier columns are removed. Dropping a column that
    duplicates another cannot change which rows are identical, but dropping a
    near-unique identifier (Flow ID, pkSeqID, uid, src_ip, id) can only
    increase the duplicate count -- which is exactly the pattern of the five
    datasets that failed to reconcile against raw files.
    """
    drop_lc = {c.strip().lower() for c in (drop or set())}
    h_with: list[np.ndarray] = []
    h_feat: list[np.ndarray] = []
    label_used: str | None = None
    total = 0
    header_rows = 0
    checked = False

    universe = union_columns(files)
    kept = [c for c in universe if c.lower() not in drop_lc]
    missing_drops = sorted(drop_lc - {c.lower() for c in universe})
    if verbose and drop_lc:
        print(f"      dropping {len(universe) - len(kept)} of {len(universe)} "
              f"columns before hashing")
        if missing_drops:
            print(f"      WARNING: {len(missing_drops)} requested drop(s) are "
                  f"not columns here: {missing_drops}")

    for f in files:
        n_f = 0
        for part in pd.read_csv(f, chunksize=CHUNK, low_memory=False):
            part.columns = [str(c).strip() for c in part.columns]
            if not checked:
                if label and label not in part.columns:
                    raise SystemExit(
                        f"\nABORT: label column {label!r} absent from "
                        f"{Path(f).name}.\nColumns: {sorted(part.columns)}")
                if not label:
                    found = [c for c in LABEL_CANDIDATES if c in part.columns]
                    if found:
                        label_used = found[0]
                        if verbose:
                            print(f"      label auto-detected: {label_used!r}"
                                  + (f"  (also present: {found[1:]})"
                                     if len(found) > 1 else ""))
                    elif verbose:
                        print("      no label column found; features_only and "
                              "with_label will be identical")
                else:
                    label_used = label
                checked = True

            # Repeated header rows are a known CSE-CIC-IDS2018 artefact: the
            # header line recurs mid-file and pandas parses it as data. Counted
            # and reported rather than silently inflating the row total.
            c0 = part.columns[0]
            try:
                header_rows += int((part[c0].astype(str).str.strip()
                                    == c0).sum())
            except Exception:
                pass

            # Reindex to the shared universe so divergent shards are comparable.
            part = part.reindex(columns=kept)
            lab = label_used if label_used in part.columns else None
            h_with.append(pd.util.hash_pandas_object(part, index=False)
                          .to_numpy().astype(np.uint64))
            feats = part.drop(columns=[lab]) if lab else part
            h_feat.append(pd.util.hash_pandas_object(feats, index=False)
                          .to_numpy().astype(np.uint64))
            n_f += len(part)
            total += len(part)
        if verbose:
            print(f"      {Path(f).name:52s} {n_f:>12,} rows")

    if total == 0:
        raise SystemExit("ABORT: zero rows read")

    HW, HF = np.concatenate(h_with), np.concatenate(h_feat)
    u_with = int(np.unique(HW).size)
    u_feat = int(np.unique(HF).size)
    dup_with, dup_feat = total - u_with, total - u_feat
    return dict(
        rows=total, label_col=label_used or "",
        distinct_with_label=u_with, distinct_features_only=u_feat,
        dup_rows_with_label=dup_with, dup_rows_features_only=dup_feat,
        rate_with_label=dup_with / total,
        rate_features_only=dup_feat / total,
        # Feature-identical rows whose labels disagree show up as rows that are
        # duplicates on features but not on the full row.
        contradictory_rows=dup_feat - dup_with,
        repeated_header_rows=header_rows,
        columns_hashed=len(kept),
        columns_dropped=len(universe) - len(kept),
        expected_false_collisions=total * (total - 1) / 2 / 2**64,
    )


def load_drops(drops_json: str | None, config_dir: str | None) -> dict[str, set]:
    """Per-dataset columns to remove before hashing.

    Either an explicit JSON mapping, or the audit agent's own verified configs,
    which is the stronger option: it ties the duplicate rate to the exact
    feature matrix the experiments ran on rather than to a hand-maintained list.

    Note the coupling this exposes. A duplicate rate measured post-drop is not
    an intrinsic property of the dataset -- it is a property of (dataset, audit
    decision). Since duplicate_rate is also a LODO similarity feature, the
    recommender's input depends on the auditor's output. The paper should
    disclose that rather than present duplicate_rate as a dataset constant.
    """
    out: dict[str, set] = {}
    if drops_json:
        p = Path(drops_json)
        if not p.exists():
            sys.exit(f"{p} does not exist")
        for ds, cols in json.loads(p.read_text()).items():
            out.setdefault(ds, set()).update(str(c) for c in cols)
    if config_dir:
        d = Path(config_dir)
        if not d.is_dir():
            sys.exit(f"{d} is not a directory")
        found = sorted(d.glob("*_verified_config.json"))
        if not found:
            sys.exit(f"no *_verified_config.json in {d}")
        for f in found:
            ds = f.name.replace("_verified_config.json", "")
            cfg = json.loads(f.read_text())
            cols: set[str] = set()
            for k, v in cfg.items():
                if isinstance(v, list) and any(
                        t in k.lower() for t in ("drop", "leak", "ident",
                                                 "redund", "exclude")):
                    cols.update(str(c) for c in v)
            if cols:
                out.setdefault(ds, set()).update(cols)
            print(f"  drops for {ds}: {len(cols)} column(s) from {f.name}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True,
                    help="JSON mapping dataset -> path spec (see docstring)")
    ap.add_argument("--props", default="dataset_properties.csv")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these datasets")
    ap.add_argument("--keep-json", default=None,
                    help="JSON {dataset: [feature columns to keep]}. Rows are "
                         "hashed on exactly these columns plus the label, "
                         "which reproduces the experiment pipeline's own "
                         "de-duplication when the list is its modelled "
                         "feature set (see pipeline_keep.json).")
    ap.add_argument("--drops", default=None,
                    help="JSON {dataset: [columns to drop before hashing]}")
    ap.add_argument("--drop-from-configs", default=None,
                    help="directory of *_verified_config.json from the audit "
                         "agent, e.g. audit_runs/deprimed. Measures the rate on "
                         "the POST-AUDIT feature matrix, which is what "
                         "dataset_properties.csv records.")
    ap.add_argument("--out", default="duplicate_rates_verified.csv")
    a = ap.parse_args()

    drops = load_drops(a.drops, a.drop_from_configs)
    keeps = {}
    if a.keep_json:
        kp = Path(a.keep_json)
        if not kp.exists():
            sys.exit(f"{kp} does not exist")
        keeps = {k: {str(c).strip().lower() for c in v}
                 for k, v in json.loads(kp.read_text()).items()}
        print(f"keep lists loaded for {len(keeps)} dataset(s): rows are hashed "
              f"on exactly the modelled features plus the label\n")
    if drops:
        print(f"\ndrop lists loaded for {len(drops)} dataset(s)\n")

    p = Path(a.paths)
    if not p.exists():
        sys.exit(f"{p} does not exist")
    try:
        spec = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        sys.exit(f"{p} is not valid JSON: {e}")
    if not isinstance(spec, dict):
        sys.exit(f"{p} must be a JSON object keyed by dataset name")

    wanted = set(a.only) if a.only else None
    results = []

    for ds, raw in spec.items():
        if wanted and ds not in wanted:
            continue
        print("=" * 100)
        print(ds)
        print("=" * 100)
        try:
            s = normalise_spec(raw)
        except ValueError as e:
            print(f"  SKIPPED: {e}\n")
            continue

        parts: dict[str, list[str]] = {}
        for key in ("train", "test", "all"):
            if key in s and s[key] is not None:
                try:
                    parts[key] = resolve(s[key])
                except FileNotFoundError as e:
                    print(f"  {key}: NOT FOUND {e}")
        if not parts:
            print("  SKIPPED: no readable paths\n")
            continue

        # Match the drop list by canonical name, so Bot_IoT / Bot-IoT / BoT-IoT
        # all find the same entry. The same key mismatch silently truncated
        # evaluate_agent_v2.py and mis-scored diff_llm_categories.py.
        ck = lambda n: str(n).strip().lower().replace("_", "-")
        ds_drops = next((v for k, v in drops.items() if ck(k) == ck(ds)), set())
        ds_keep = next((v for k, v in keeps.items() if ck(k) == ck(ds)), None)
        if ds_keep is not None:
            uni = union_columns([f for fl in parts.values() for f in fl])
            lab_name = s.get("label") or next(
                (c for c in LABEL_CANDIDATES if c in uni), None)
            absent = sorted(ds_keep - {c.lower() for c in uni})
            if absent:
                print(f"  WARNING: {len(absent)} keep-list column(s) not in "
                      f"the files: {absent}")
            ds_drops = {c for c in uni
                        if c.lower() not in ds_keep and c != lab_name}
        elif keeps:
            print(f"  NOTE: no keep list matched {ds!r}")
        if drops and not ds_drops:
            print(f"  NOTE: no drop list matched {ds!r}; measuring raw columns. "
                  f"Available: {sorted(drops)}")

        measured = {}
        for key, files in parts.items():
            print(f"  [{key}]  {len(files)} file(s)")
            measured[key] = hash_partition(files, s.get("label"), ds_drops)
            m = measured[key]
            print(f"      rows {m['rows']:,}   cols {m['columns_hashed']} "
                  f"(-{m['columns_dropped']})   "
                  f"with_label {m['rate_with_label']:.4%}   "
                  f"features_only {m['rate_features_only']:.4%}   "
                  f"contradictory {m['contradictory_rows']:,}")
            if m["repeated_header_rows"]:
                print(f"      REPEATED HEADER ROWS: {m['repeated_header_rows']:,} "
                      f"-- parsed as data, so the row total above is inflated "
                      f"by that much")

        # Union of designated partitions: what the pipeline loads when it uses
        # the shipped train/test split and dedups before re-splitting.
        if "train" in parts and "test" in parts:
            print("  [union of train+test]")
            measured["union"] = hash_partition(
                parts["train"] + parts["test"], s.get("label"), ds_drops,
                verbose=False)
            m = measured["union"]
            print(f"      rows {m['rows']:,}   "
                  f"with_label {m['rate_with_label']:.4%}   "
                  f"features_only {m['rate_features_only']:.4%}   "
                  f"contradictory {m['contradictory_rows']:,}")

        for key, m in measured.items():
            results.append(dict(dataset=ds, partition=key, **m))
        print()

    if not results:
        sys.exit("nothing measured")

    R = pd.DataFrame(results)
    pd.set_option("display.width", 220)
    print("=" * 100)
    print("ALL MEASUREMENTS")
    print("=" * 100)
    show = ["dataset", "partition", "rows", "columns_hashed", "columns_dropped",
            "label_col", "rate_with_label", "rate_features_only",
            "contradictory_rows", "repeated_header_rows"]
    print(R[[c for c in show if c in R.columns]].to_string(index=False))

    # ---- comparison against the recorded values ---------------------------
    pp = Path(a.props)
    props = None
    if pp.exists():
        try:
            props = pd.read_csv(pp)
            if "dataset" not in props.columns or "duplicate_rate" not in props.columns:
                print(f"\n  {pp} has no dataset/duplicate_rate columns; "
                      f"skipping the comparison")
                props = None
        except Exception as exc:
            print(f"\n  could not read {pp} ({exc}); skipping the comparison")
    if props is not None:
        rec = {r.dataset: float(r.duplicate_rate) for r in props.itertuples()
               if pd.notna(r.duplicate_rate)}
        print("\n" + "=" * 100)
        print("AGAINST dataset_properties.csv")
        print("=" * 100)
        print(f"{'dataset':18s} {'recorded':>10s} {'which measurement matches it':>46s}")
        rows = []
        for ds in sorted(set(R.dataset)):
            if ds not in rec:
                print(f"{ds:18s} {'ABSENT':>10s}")
                continue
            r0 = rec[ds]
            cands = []
            for _, m in R[R.dataset == ds].iterrows():
                for col in ("rate_with_label", "rate_features_only"):
                    cands.append((abs(m[col] - r0), m.partition, col, m[col]))
            cands.sort()
            diff, part, col, val = cands[0]
            # An ABSOLUTE threshold alone is wrong for small rates: it called
            # Bot-IoT's recorded 0.0033 against a measured 0.0070 "close"
            # because the gap is only 0.0037, when the measured value is 2.1x
            # the recorded one. A rate that is out by a factor of two is not
            # close, however small both numbers are. Require both tests.
            rel = diff / max(abs(r0), 1e-12)
            tag = ("EXACT" if diff < 5e-4 else
                   "close" if (diff < 5e-3 and rel < 0.10) else "NO MATCH")
            print(f"{ds:18s} {r0:10.4f}   {part}/{col} = {val:.4f}  "
                  f"(diff {diff:.4f}, {rel:>6.1%})  {tag}")
            rows.append(dict(dataset=ds, recorded=r0, best_match_partition=part,
                             best_match_measure=col, best_match_value=val,
                             abs_diff=diff, rel_diff=rel, verdict=tag))
        if rows:
            D = pd.DataFrame(rows)
            bad = D[D.verdict == "NO MATCH"]
            print()
            if len(bad):
                print(f"  {len(bad)} dataset(s) match NO measurement: "
                      f"{list(bad.dataset)}")
                print("  Those recorded rates cannot be reproduced from the raw")
                print("  data by any partition or either definition. Resolve")
                print("  before the LODO comparison is reported.")
            else:
                print("  Every recorded rate is reproducible from the raw data.")
            print()
            print("  Replace duplicate_rate with ONE definition applied")
            print("  consistently across all eight datasets, and state in the")
            print("  paper which one and which partition.")
            D.to_csv("duplicate_rates_reconciliation.csv", index=False)
            print("  Written: duplicate_rates_reconciliation.csv")

    R.to_csv(a.out, index=False)
    print(f"\n  Written: {a.out}")
    print(f"  Max expected false collisions in any partition: "
          f"{R.expected_false_collisions.max():.2e}")


if __name__ == "__main__":
    main()
