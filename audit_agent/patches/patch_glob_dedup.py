#!/usr/bin/env python3
"""
Fixes a file-enumeration bug in profiler_core._resolve_csv_paths that halves
the audit's effective sample on Windows and macOS.

THE BUG

    files = sorted(
        glob.glob(os.path.join(path, "*.csv"))
        + glob.glob(os.path.join(path, "*.CSV"))
    )

Windows and macOS filesystems are case-insensitive, so BOTH globs match the
same files and every file is listed twice. On Linux the second glob matches
nothing and the bug is invisible, which is why it survived.

OBSERVED

    CIC-IDS2017      8 files -> reported as 16
    CSE-CIC-IDS2018 10 files -> reported as 20
    Bot-IoT          4 files -> reported as  8
    CICIoT2023      63 files -> reported as 126

CONSEQUENCE. load_sample picks min(max_files=20, len(files)) entries spread by
linspace over the list. When the doubled count is <= 20 every entry is picked,
so each real file is read TWICE at max_rows/len(files) rows, and the duplicate
rows are then removed by the drop_duplicates() at the end. The sample is
therefore half the intended size:

    CIC-IDS2017      intended 200,000 -> ~100,000 distinct (observed 97,804)
    CSE-CIC-IDS2018  intended 200,000 -> ~100,000 distinct
    Bot-IoT          intended 200,000 -> ~100,000 distinct
    CICIoT2023       unaffected: linspace over 126 lands on 20 distinct files

Single-file datasets (ToN-IoT, HIKARI-2021, NSL-KDD, UNSW-NB15 as configured)
are unaffected -- they take the len(files) == 1 branch.

WHAT THIS DOES NOT CHANGE. The agent still recovered all 23 ground-truth
leakage columns at recall 1.000 on the halved samples, so no conclusion in the
manuscript depends on the fix. What it changes is the sample size the paper
reports, and whether the released artefact contains a known defect.

USAGE
    python patch_glob_dedup.py --dry-run
    python patch_glob_dedup.py
    python patch_glob_dedup.py --revert

AFTER PATCHING, re-run the audit for the three affected datasets so the
configurations match the sample size the paper states:

    python run_audit_batch.py --data-map data_paths.json --arms deprimed \
           --datasets CIC-IDS2017 CSE-CIC-IDS2018 Bot-IoT \
           --outdir audit_runs_fixedglob
    python diff_audit_configs.py --a audit_runs/deprimed \
           --b audit_runs_fixedglob/deprimed --label-a half --label-b full
"""
from __future__ import annotations
import argparse, shutil, sys
from pathlib import Path

OLD = (
    '        files = sorted(\n'
    '            glob.glob(os.path.join(path, "*.csv"))\n'
    '            + glob.glob(os.path.join(path, "*.CSV"))\n'
    '        )\n'
)
NEW = (
    '        # set() because Windows and macOS globbing is case-insensitive:\n'
    '        # without it both patterns match the same files and every file is\n'
    '        # enumerated twice, halving the effective sample for any directory\n'
    '        # holding <= max_files CSVs.\n'
    '        files = sorted(set(\n'
    '            glob.glob(os.path.join(path, "*.csv"))\n'
    '            + glob.glob(os.path.join(path, "*.CSV"))\n'
    '        ))\n'
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="profiler_core.py")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tgt = Path(a.target)
    bak = Path(a.target + ".pre_glob_backup")

    if a.revert:
        if not bak.exists():
            sys.exit(f"ABORT: no backup at {bak}")
        shutil.copy2(bak, tgt)
        print(f"restored {tgt} from {bak}")
        return

    if not tgt.exists():
        sys.exit(f"ABORT: {tgt} not found. Run from the folder holding it.")

    src = tgt.read_text(encoding="utf-8")

    # Test the actual anchor, not a substring that occurs elsewhere in the
    # file (sorted(set(pick_idx)) in load_sample would false-positive).
    if OLD not in src and NEW in src:
        print("Already patched; nothing to do. --revert to undo.")
        return

    n = src.count(OLD)
    if n != 1:
        print(f"ABORT: anchor matched {n} times, expected 1.")
        print("The file has diverged from the version this patch targets.")
        print("Send me profiler_core.py and I will rewrite it.")
        sys.exit(2)

    out = src.replace(OLD, NEW, 1)

    if a.dry_run:
        print("will replace the *.csv / *.CSV glob pair with a set()-deduplicated version")
        print("\n--dry-run: nothing written.")
        return

    try:
        compile(out, str(tgt), "exec")
    except SyntaxError as e:
        sys.exit(f"ABORT: patched source does not compile ({e}). Nothing written.")

    if not bak.exists():
        shutil.copy2(tgt, bak)
        print(f"backup: {bak}")
    tgt.write_text(out, encoding="utf-8")
    print(f"patched: {tgt}")
    print("\nConfirm the counts are now right:")
    print('  python -c "from profiler_core import _resolve_csv_paths as r; '
          "import json; p=json.load(open('data_paths.json')); "
          "[print(k, len(r(v))) for k,v in p.items()]\"")
    print("\nExpect: CIC-IDS2017 8, CSE-CIC-IDS2018 10, Bot-IoT 4, CICIoT2023 63.")


if __name__ == "__main__":
    main()
