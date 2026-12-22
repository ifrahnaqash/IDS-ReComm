#!/usr/bin/env python3
"""
Adds a --holdout flag to run_audit_batch.py so the audit can be run on the
TRAINING PARTITION ONLY.

WHY. profiler_split_check.py found that the MI gate at 0.30 is not a stable
triage rule: 8 columns change gate status when the held-out rows are removed
-- 6 on CIC-IDS2017 (all between 0.24 and 0.32), `dns_qclass` on ToN-IoT, and
`Rate` on CICIoT2023, which moves from 0.0000 to 0.5348. The gate decides
which columns are SENT for semantic classification, not which are dropped, so
the open question is whether any FINAL drop decision moves. Answering it needs
the audit re-run without the held-out rows, which the script could not do.

WHAT IT CHANGES. Three surgical edits:
  1. `audit_one(...)` takes a `holdout: float = 0.0` parameter.
  2. Immediately after `load_sample(...)`, if holdout > 0, the sample is cut
     to a stratified (1 - holdout) training portion under the module SEED, so
     the profiler, the LLM and the verifier all see training rows only.
  3. `--holdout` is added to argparse and threaded to the call site.

Nothing else moves. The default is 0.0, so existing invocations behave
identically and the runs already recorded stay valid.

USAGE
    python patch_audit_holdout.py                 # apply
    python patch_audit_holdout.py --revert        # restore the backup
    python patch_audit_holdout.py --dry-run       # show what would change

AFTER PATCHING
    python run_audit_batch.py --data-map data_paths.json --arms deprimed \
           --datasets CIC-IDS2017 ToN-IoT CICIoT2023 \
           --outdir audit_runs_trainonly --holdout 0.20
    python evaluate_agent_v2.py --configs audit_runs_trainonly/deprimed \
           --compare audit_runs/deprimed --held-out CICIoT2023 \
           --out mc5_trainonly_vs_full.csv

  Then diff the DROP_COLS of the two config sets. If they match, the MI-gate
  flips change no final decision and Section 6.2 can say so. If they differ,
  that is a real finding and the section says that instead.
"""
from __future__ import annotations
import argparse
import shutil
import sys
from pathlib import Path

TARGET = "run_audit_batch.py"
BACKUP = "run_audit_batch.py.pre_holdout_backup"

EDITS: list[tuple[str, str, str]] = [
    (
        "audit_one signature",
        'def audit_one(ds: str, path: str, arm: str, prompt: str, outdir: Path,\n'
        '              model: str) -> dict:',
        'def audit_one(ds: str, path: str, arm: str, prompt: str, outdir: Path,\n'
        '              model: str, holdout: float = 0.0) -> dict:',
    ),
    (
        "stratified training-partition cut after load_sample",
        '    df = load_sample(path, max_rows=MAX_SAMPLE_ROWS, seed=SEED,\n'
        '                     max_files=MAX_FILES)\n',
        '    df = load_sample(path, max_rows=MAX_SAMPLE_ROWS, seed=SEED,\n'
        '                     max_files=MAX_FILES)\n'
        '\n'
        '    # --holdout: restrict the audit to a stratified training portion so\n'
        '    # that profiling, classification and verification never see the\n'
        '    # held-out rows. Added to test whether the MI-gate flips found by\n'
        '    # profiler_split_check.py change any FINAL drop decision.\n'
        '    if holdout and holdout > 0.0:\n'
        '        from profiler_core import detect_label_column\n'
        '        _lc = detect_label_column(df)\n'
        '        if _lc is None:\n'
        '            raise SystemExit(\n'
        '                f"ABORT: --holdout given but no label column detected for "\n'
        '                f"{ds!r}; cannot stratify. Re-run without --holdout.")\n'
        '        _y, _ = _binarise_label(df[_lc])\n'
        '        import numpy as _np\n'
        '        if len(_np.unique(_y)) < 2:\n'
        '            raise SystemExit(\n'
        '                f"ABORT: --holdout given but {ds!r} sample holds a single "\n'
        '                f"class, so a stratified split is undefined. This is the "\n'
        '                f"same reason profiler_split_check.py skips Bot-IoT.")\n'
        '        from sklearn.model_selection import train_test_split as _tts\n'
        '        _tr, _ = _tts(_np.arange(len(df)), test_size=holdout,\n'
        '                      random_state=SEED, stratify=_y)\n'
        '        _before = len(df)\n'
        '        df = df.iloc[_np.sort(_tr)].reset_index(drop=True)\n'
        '        print(f"  --holdout {holdout:.2f}: {_before:,} -> {len(df):,} rows "\n'
        '              f"(stratified on {_lc!r}, seed {SEED})")\n',
    ),
    (
        "--holdout CLI flag",
        '    ap.add_argument("--outdir", default="audit_runs")',
        '    ap.add_argument("--outdir", default="audit_runs")\n'
        '    ap.add_argument("--holdout", type=float, default=0.0,\n'
        '                    help="fraction of the loaded sample to WITHHOLD "\n'
        '                         "before profiling, so the audit sees training "\n'
        '                         "rows only (e.g. 0.20). Default 0.0 reproduces "\n'
        '                         "the original behaviour exactly.")',
    ),
    (
        "thread holdout to the call site",
        'rec = audit_one(ds, paths[ds], arm, prompt, outdir, a.model)',
        'rec = audit_one(ds, paths[ds], arm, prompt, outdir, a.model,\n'
        '                                holdout=a.holdout)',
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tgt = Path(a.target)
    bak = Path(a.target + ".pre_holdout_backup")

    if a.revert:
        if not bak.exists():
            sys.exit(f"ABORT: no backup at {bak}")
        shutil.copy2(bak, tgt)
        print(f"restored {tgt} from {bak}")
        return

    if not tgt.exists():
        sys.exit(f"ABORT: {tgt} not found. Run this from the folder holding it.")

    src = tgt.read_text(encoding="utf-8")

    if "--holdout" in src and "holdout: float = 0.0" in src:
        print("Already patched; nothing to do. --revert to undo.")
        return

    # Verify every anchor matches exactly once BEFORE changing anything.
    problems = []
    for name, old, _ in EDITS:
        n = src.count(old)
        if n != 1:
            problems.append(f"  {name}: anchor found {n} times, expected 1")
    if problems:
        print("ABORT: anchors do not match this copy of the file.\n"
              + "\n".join(problems))
        print("\nThe file has diverged from the version this patch was written\n"
              "against. Send me run_audit_batch.py and I will rewrite the patch.")
        sys.exit(2)

    out = src
    for name, old, new in EDITS:
        out = out.replace(old, new, 1)
        print(f"  will edit: {name}")

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    # Compile the patched text before it touches disk.
    try:
        compile(out, str(tgt), "exec")
    except SyntaxError as e:
        sys.exit(f"ABORT: patched source does not compile ({e}). Nothing written.")

    if not bak.exists():
        shutil.copy2(tgt, bak)
        print(f"\nbackup: {bak}")
    tgt.write_text(out, encoding="utf-8")
    print(f"patched: {tgt}")
    print("\nVerify, then run:")
    print("  python run_audit_batch.py --help | Select-String holdout")
    print("  python run_audit_batch.py --data-map data_paths.json --arms deprimed \\")
    print("         --datasets CIC-IDS2017 ToN-IoT CICIoT2023 \\")
    print("         --outdir audit_runs_trainonly --holdout 0.20")


if __name__ == "__main__":
    main()
