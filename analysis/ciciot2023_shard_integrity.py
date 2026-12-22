"""
Is the CICIoT2023 MERGED_CSV download complete?

WHY THIS EXISTS

Our MERGED_CSV holds 45,019,243 rows across 63 shards. Published work reports
46,686,579 rows (169 files) and 46,776,700 (309 files). Two of our shards are
extreme outliers in size:

    Merged51.csv   214,394 rows   robust-z -12.87   0.301x the median
    Merged52.csv    65,724 rows   robust-z -16.71   0.092x the median

Excluding those two, the other 60 body files span 601,085-920,543 rows, a ratio
of 1.53 -- exactly what a BYTE-uniform split over variable-length label strings
produces. Including them the span is 14x, which no splitting scheme explains.
Restoring both to the median would add 1,144,413 rows and close roughly
two-thirds of the gap to either published total.

Two explanations fit, and they have opposite consequences:

  (a) The download of those shards is incomplete or truncated. Then every
      CICIoT2023 number in the paper -- the 51.58% duplicate rate, the
      experiment results, the comparison against Tolay's 54.82% -- was computed
      on a partial dataset.

  (b) The official split genuinely contains two short shards. Then the row
      count is correct and the difference from the published totals lies
      elsewhere, in which case it still has to be explained, but nothing needs
      recomputing.

THE DECISIVE TEST
  The dataset README states that MERGED_CSV contains "the same exact data as
  within each of the attack folders under CSV subfolder, except they have been
  merged, shuffled and split into multiple files". If that holds, the two
  folders must contain the SAME NUMBER OF ROWS. Pass --csv to check it. That
  single comparison settles (a) versus (b) and nothing else does.

THE SUPPORTING SIGNALS
  Without the CSV subfolder, three weaker checks still discriminate:

  bytes per row   A byte-uniform split gives nearly constant bytes/row across
                  shards. A TRUNCATED file keeps normal bytes/row but has too
                  few bytes. A genuinely short shard also keeps normal
                  bytes/row, so this alone cannot separate them -- but a wildly
                  different bytes/row points at a different problem entirely.
  final newline   A file cut mid-transfer usually does not end with a newline.
  last-line arity A truncated file's final line usually has fewer fields than
                  the header. This is the strongest local signal: a complete
                  file has no reason to end mid-record.

  None of these is conclusive on its own. A clean truncation at a record
  boundary leaves no local trace at all, which is why the row-count comparison
  is the test that matters.

Usage:
    python ciciot2023_shard_integrity.py --merged "E:/Datasets/CICIoT2023/MERGED_CSV"
    python ciciot2023_shard_integrity.py --merged ".../MERGED_CSV" --csv ".../CSV"
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 8 << 20


def csv_files(path: str) -> list[str]:
    if os.path.isdir(path):
        f = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
    else:
        f = sorted(glob.glob(path))
    if not f:
        raise SystemExit(f"No CSV files matched: {path}")
    return f


def scan(path: str) -> dict:
    """Row count and truncation signals, without parsing the CSV.

    Counting newlines in binary is far cheaper than pandas for 45M rows, and it
    also lets us see the things a parser hides: whether the file ends mid-line,
    and whether the final record has the right number of fields.
    """
    size = os.path.getsize(path)
    newlines = 0
    tail = b""
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(CHUNK)
            if not buf:
                break
            newlines += buf.count(b"\n")
            tail = buf[-4096:] if len(buf) >= 4096 else (tail + buf)[-4096:]

    ends_nl = tail.endswith(b"\n") if tail else False
    # Rows excluding the header. A file not ending in a newline still has a
    # final record, so it counts.
    rows = newlines - 1 + (0 if ends_nl else 1)

    with open(path, "rb") as fh:
        header = fh.readline()
    header_fields = header.count(b",") + 1

    last = tail.rstrip(b"\r\n").split(b"\n")[-1] if tail else b""
    last_fields = last.count(b",") + 1 if last else 0

    return dict(file=Path(path).name, bytes=size, rows=max(rows, 0),
                bytes_per_row=size / max(rows, 1),
                header_fields=header_fields, last_line_fields=last_fields,
                ends_with_newline=ends_nl,
                last_line_complete=(last_fields == header_fields))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="the MERGED_CSV folder")
    ap.add_argument("--csv", default=None,
                    help="the CSV subfolder of per-attack files. The README "
                         "says it holds the same data, so the row totals must "
                         "match. This is the decisive test.")
    ap.add_argument("--out", default="ciciot2023_shard_integrity.csv")
    a = ap.parse_args()

    files = csv_files(a.merged)
    print("=" * 104)
    print(f"MERGED_CSV — {len(files)} shard(s)")
    print("=" * 104)
    recs = [scan(f) for f in files]
    R = pd.DataFrame(recs)

    pd.set_option("display.width", 210)
    print(R[["file", "bytes", "rows", "bytes_per_row", "ends_with_newline",
             "last_line_complete"]].to_string(index=False))

    total = int(R.rows.sum())
    print(f"\n  total rows: {total:,}")

    # ---- outliers, excluding the final shard ------------------------------
    body = R.iloc[:-1]
    med = float(np.median(body.rows))
    mad = float(np.median(np.abs(body.rows - med))) or 1.0
    R["robust_z"] = 0.6745 * (R.rows - med) / mad
    short = R.iloc[:-1][R.iloc[:-1].robust_z < -3.5]

    print(f"  median body shard: {med:,.0f} rows   MAD {mad:,.0f}")
    print(f"  final shard: {int(R.rows.iloc[-1]):,} — a short tail shard is "
          f"expected and is not counted as an outlier")

    if len(short):
        print(f"\n  ANOMALOUSLY SHORT SHARDS ({len(short)}):")
        for _, r in short.iterrows():
            print(f"    {r.file:<18s} {int(r.rows):>10,} rows  "
                  f"robust-z {r.robust_z:7.2f}  {r.rows/med:.3f}x median  "
                  f"{r.bytes:>14,} bytes")
    else:
        print("\n  No anomalously short shards. The row-count gap to the "
              "published totals lies elsewhere.")

    # ---- truncation signals ------------------------------------------------
    bad_nl = R[~R.ends_with_newline]
    bad_last = R[~R.last_line_complete]
    bpr = R.bytes_per_row
    bpr_med = float(np.median(bpr))
    odd_bpr = R[np.abs(bpr - bpr_med) / bpr_med > 0.25]

    print("\n" + "-" * 104)
    print("TRUNCATION SIGNALS")
    print("-" * 104)
    print(f"  shards not ending in a newline:     "
          f"{list(bad_nl.file) if len(bad_nl) else 'none'}")
    print(f"  shards whose last line is short:    "
          f"{list(bad_last.file) if len(bad_last) else 'none'}")
    print(f"  bytes/row median {bpr_med:.1f}; shards more than 25% off: "
          f"{list(odd_bpr.file) if len(odd_bpr) else 'none'}")
    if len(short) and not len(bad_last) and not len(bad_nl):
        print()
        print("  The short shards end cleanly at a record boundary. That does")
        print("  NOT clear them: a transfer cut between records leaves no local")
        print("  trace. Only the row-count comparison below settles it.")

    # ---- the decisive comparison -------------------------------------------
    print("\n" + "=" * 104)
    print("AGAINST THE CSV SUBFOLDER (the decisive test)")
    print("=" * 104)
    if not a.csv:
        print("  --csv not given. The README states MERGED_CSV holds the same")
        print("  data as the CSV subfolder, so their row totals must be equal.")
        print("  Re-run with --csv pointing at that folder; it is the only")
        print("  check that distinguishes an incomplete download from a")
        print("  genuinely uneven official split.")
    else:
        cfiles = csv_files(a.csv)
        print(f"  scanning {len(cfiles)} per-attack file(s) ...")
        ctotal = 0
        for f in cfiles:
            ctotal += scan(f)["rows"]
        print(f"\n  CSV subfolder : {ctotal:,} rows ({len(cfiles)} files)")
        print(f"  MERGED_CSV    : {total:,} rows ({len(files)} files)")
        diff = ctotal - total
        print(f"  difference    : {diff:+,}   "
              f"({abs(diff)/max(ctotal,1):.4%} of the CSV subfolder)")
        print()
        if diff == 0:
            print("  EQUAL. MERGED_CSV is complete, and the official split")
            print("  genuinely contains two short shards. The row count is")
            print("  correct; the difference from the published 46.69M/46.78M")
            print("  totals is a difference between RELEASES, not a defect in")
            print("  this copy. State which release the paper used and move on.")
        elif diff > 0:
            print("  MERGED_CSV IS SHORT. The README says the two folders hold")
            print("  the same data, so this copy is incomplete. Every")
            print("  CICIoT2023 figure in the paper was computed on a partial")
            print("  dataset: the duplicate rate, the experiment results and")
            print("  the comparison against published rates.")
            if len(short):
                recover = med * len(short) - short.rows.sum()
                print(f"\n  Restoring the {len(short)} short shard(s) to the median")
                print(f"  would add {recover:,.0f} rows, which is "
                      f"{recover/diff:.0%} of the shortfall.")
                print("  Re-download them, verify against the publisher's")
                print("  checksums if any are provided, and recompute.")
        else:
            print("  MERGED_CSV HAS MORE ROWS than the CSV subfolder, which the")
            print("  README does not allow. Check that --csv pointed at the")
            print("  per-attack folder and not at a parent containing both.")

    R.to_csv(a.out, index=False)
    print(f"\n  Written: {a.out}")


if __name__ == "__main__":
    main()
