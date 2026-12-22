#!/usr/bin/env python3
"""
Adds an --llm-off arm to run_audit_batch.py: the audit pipeline with the
language-model stage removed and nothing else changed.

WHY
    Dr. Mir's reviews ask what the language model contributes beyond the
    deterministic verifier. The contamination control in Section 5.4 bounds it
    but does not measure it, because it still runs the LLM. The measurement
    needs an arm in which the LLM stage is the ONLY thing that differs.

WHAT THE ARM DOES
    `audit_schema` is replaced by `deterministic_audit`, which keeps:
      * the same triage      -- select_columns_for_llm(profile), so the MI gate
                                at 0.30 and the auto-legitimate set are identical
      * the same sample      -- load_sample with MAX_SAMPLE_ROWS, SEED, MAX_FILES
      * the same verifier    -- verify_flags, same probe, same STRONG_T/WEAK_T
      * the same downstream  -- duplicate path, DROP_COLS assembly, config write
    and changes only where each column's category comes from. Instead of the
    LLM, the category is read off the deterministic evidence the verifier
    already corroborates with: verifier_core's own name regexes plus the
    profiler's heuristic flags.

    Mapping, in order of precedence:
      _LABEL_DERIVED_NAME_RE matches             -> label_derived
      _IDENTIFIER_NAME_RE, near_unique_values,
        or values_look_like_ip_addresses         -> identifier
      name_suggests_timestamp                    -> timestamp
      otherwise                                  -> legitimate

    No pre-filtering of behavioural names is done here on purpose:
    verify_flags already overrides an identifier call on a behavioural-looking
    column, and letting it do so keeps the two arms comparable.

WHAT IT CANNOT TELL YOU
    This isolates the LLM's contribution GIVEN this verifier and these name
    regexes. A column whose leakage is visible only semantically, with a
    non-matching name and a sub-threshold probe, is invisible to both arms. The
    arm bounds the LLM's marginal contribution inside the pipeline; it is not a
    general statement about language models and schema auditing.

ROBUST TO THE --holdout PATCH
    Anchors avoid every region patch_audit_holdout.py touches (the audit_one
    signature, the call site, and the line after --outdir), and the flag is
    carried in a module-level global rather than a new parameter. Applies
    cleanly whether or not --holdout is already in place, in either order.

USAGE
    python patch_audit_llm_off.py --dry-run
    python patch_audit_llm_off.py
    python patch_audit_llm_off.py --revert

THEN
    python run_audit_batch.py --data-map data_paths.json --arms deprimed \
           --outdir audit_runs_llmoff --llm-off
    python diff_audit_configs.py --a audit_runs/deprimed \
           --b audit_runs_llmoff/deprimed --label-a with-llm --label-b llm-off
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

TARGET = "run_audit_batch.py"

# ---------------------------------------------------------------- edit 1 -----
# Imports, the global, and the stand-in. Anchored on the SEED block, which
# neither the holdout patch nor anything else touches.
A1_OLD = '''SEED = 42
MAX_SAMPLE_ROWS = 200_000'''
A1_NEW = '''from llm_auditor_core import select_columns_for_llm  # noqa: E402
from verifier_core import (  # noqa: E402
    _IDENTIFIER_NAME_RE,
    _LABEL_DERIVED_NAME_RE,
)

# --llm-off: set from the CLI in main(). Carried as a module global rather than
# an audit_one parameter so this patch does not collide with --holdout.
LLM_OFF = False


def deterministic_audit(profile: dict) -> dict:
    """Stand in for audit_schema with no language model in the loop.

    Same triage, same column set, same downstream contract. The only thing that
    changes is where a column's category comes from: verifier_core's own name
    regexes and the profiler's heuristic flags, instead of the LLM.
    """
    llm_cols, auto_legit = select_columns_for_llm(profile)
    triaged = {c["name"] for c in llm_cols}

    print(f"  [--llm-off] triage unchanged: {len(llm_cols)} columns would have "
          f"gone to the LLM, {len(auto_legit)} auto-legitimate")

    columns = []
    for c in profile["columns"]:
        name = c["name"]
        flags = c.get("heuristic_flags", []) or []
        if name not in triaged:
            cat = "legitimate"
        elif _LABEL_DERIVED_NAME_RE.search(name):
            cat = "label_derived"
        elif "name_suggests_timestamp" in flags:
            # Before the identifier branch: a timestamp is monotonic and so
            # near-unique, and would otherwise be miscalled an identifier.
            cat = "timestamp"
        elif (_IDENTIFIER_NAME_RE.search(name)
              or "name_suggests_identifier" in flags
              or "values_look_like_ip_addresses" in flags):
            # near_unique_values is deliberately NOT a trigger on its own: any
            # continuous measurement is near-unique, so using it would propose
            # identifier for most numeric features and leave verify_flags'
            # behavioural-name guard to undo the damage. That would show up as
            # false positives attributable to this mapping rather than to the
            # absence of the LLM, which is the thing being measured.
            cat = "identifier"
        else:
            cat = "legitimate"
        columns.append({
            "name": name,
            "llm_category": cat,
            "reason": "deterministic: name regex + profiler heuristic flags",
            "confidence": None,
        })

    n = sum(1 for c in columns if c["llm_category"] != "legitimate")
    print(f"  [--llm-off] {n} column(s) categorised non-legitimate without an LLM")

    return {
        "columns": columns,
        "proposed_config": {"LABEL_COL": profile["label_col"]},
        "llm_off": True,
        "model": None,
    }


SEED = 42
MAX_SAMPLE_ROWS = 200_000'''

# ---------------------------------------------------------------- edit 2 -----
# The single LLM call site.
A2_OLD = '''    audit = audit_schema(profile, model=model, verbose=True, system=prompt)'''
A2_NEW = '''    if LLM_OFF:
        audit = deterministic_audit(profile)
    else:
        audit = audit_schema(profile, model=model, verbose=True, system=prompt)'''

# ---------------------------------------------------------------- edit 3 -----
# Provenance in the written config, so a later diff is never ambiguous.
A3_OLD = '''        "LABEL_COL": audit["proposed_config"]["LABEL_COL"],'''
A3_NEW = '''        "LABEL_COL": audit["proposed_config"]["LABEL_COL"],
        "llm_off": bool(audit.get("llm_off", False)),'''

# ---------------------------------------------------------------- edit 4 -----
# The flag. Anchored on --model, NOT on --outdir, which --holdout follows.
A4_OLD = '''    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()'''
A4_NEW = '''    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--llm-off", action="store_true",
                    help="run the audit with the language-model stage removed. "
                         "Triage, sample, verifier and thresholds are unchanged; "
                         "column categories come from the name regexes and "
                         "profiler heuristics instead. Use a separate --outdir.")
    a = ap.parse_args()

    global LLM_OFF
    LLM_OFF = bool(a.llm_off)
    if LLM_OFF:
        print("=" * 78)
        print("--llm-off: NO language model will be called. Categories are")
        print("           deterministic (name regexes + profiler heuristics).")
        print("=" * 78)'''

EDITS = [
    ("imports, global and deterministic_audit", A1_OLD, A1_NEW),
    ("the LLM call site", A2_OLD, A2_NEW),
    ("llm_off provenance in the config", A3_OLD, A3_NEW),
    ("--llm-off flag and global wiring", A4_OLD, A4_NEW),
]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tgt = Path(a.target)
    bak = Path(a.target + ".pre_llmoff_backup")

    if a.revert:
        if not bak.exists():
            sys.exit(f"ABORT: no backup at {bak}")
        shutil.copy2(bak, tgt)
        print(f"restored {tgt} from {bak}")
        return

    if not tgt.exists():
        sys.exit(f"ABORT: {tgt} not found. Run this from the folder holding it.")

    src = tgt.read_text(encoding="utf-8")

    if "def deterministic_audit" in src and "--llm-off" in src:
        print("Already patched; nothing to do. --revert to undo.")
        return

    problems = []
    for name, old, _ in EDITS:
        n = src.count(old)
        if n != 1:
            problems.append(f"  {name}: anchor found {n} times, expected 1")
    if problems:
        print("ABORT: anchors do not match this copy.\n" + "\n".join(problems))
        print("\nNothing was written. Send me run_audit_batch.py as it stands\n"
              "and I will re-anchor the patch.")
        sys.exit(2)

    out = src
    for name, old, new in EDITS:
        out = out.replace(old, new, 1)
        print(f"  will edit: {name}")

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return

    try:
        compile(out, str(tgt), "exec")
    except SyntaxError as e:
        sys.exit(f"ABORT: patched source does not compile ({e}). Nothing written.")

    if not bak.exists():
        shutil.copy2(tgt, bak)
        print(f"\nbackup: {bak}")
    tgt.write_text(out, encoding="utf-8")
    print(f"patched: {tgt}")
    print("\nCheck the flag is there, then run the arm:")
    print("  python run_audit_batch.py --help | Select-String llm-off")
    print("  python run_audit_batch.py --data-map data_paths.json --arms deprimed \\")
    print("         --outdir audit_runs_llmoff --llm-off")


if __name__ == "__main__":
    main()
