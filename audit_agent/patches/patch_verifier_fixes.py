#!/usr/bin/env python3
"""
Three fixes to verifier_core.py, found by the --llm-off ablation.

All three are in the VERIFICATION layer, after the language model. The LLM's
proposals are unchanged (confirmed deterministic over three identical runs), so
any change in the re-run is attributable to these fixes and nothing else.

-----------------------------------------------------------------------------
FIX 1  Probe metric: F1 -> MCC
-----------------------------------------------------------------------------
probe_column scored with f1_score against STRONG_T = 0.98. F1 on the positive
class is near-ceiling by construction when the positive class is the majority:
a constant always-attack predictor scores F1 = 2p/(p+1), which is

    Bot-IoT     p=0.9999  ->  0.9999   ABOVE the 0.98 threshold
    CICIoT2023  p=0.9699  ->  0.9847   ABOVE the 0.98 threshold
    ToN-IoT     p=0.7713  ->  0.8709   below

so on the two majority-attack benchmarks the probe certified ANY column as
'label_determining'. That is the mechanism behind the Time_To_Live false
positive and behind the two CICIoT2023 false positives in both arms.

MCC is 0 for a constant predictor at every prevalence, which removes the
artefact at its root, and it is already this study's primary metric. Both
scores are reported; only MCC drives the verdict.

THRESHOLDS ARE CHOSEN, NOT DERIVED. 0.95 / 0.70 on MCC stand in for 0.98 /
0.90 on F1. They are module constants so they can be sensitivity-checked, and
the manuscript should say they were set by judgement.

-----------------------------------------------------------------------------
FIX 2  Label-derived name evidence may propose, not only corroborate
-----------------------------------------------------------------------------
verify_flags gave structural identifier evidence (IP values, near-uniqueness)
the power to PROPOSE a drop before the category branches, explicitly so the
LLM could not override it. Label-derived NAME evidence had no such power: it
was read only inside the `label_derived` branch, which is entered on the LLM's
say-so. A column the model called legitimate never had its name consulted.

NSL-KDD `level` is that case. `^level$` is a literal alternative in this
file's own _LABEL_DERIVED_NAME_RE, and the verifier's docstring says of
metadata leakage that "the PROBE CANNOT confirm it; the column NAME does" --
yet the name could not act unless the model spoke first. The deterministic arm
recovered `level`; the LLM arm did not, giving recall 22/23 against 23/23.

This is a design asymmetry, not a missing pattern: the pattern was already
there. The fix lets it propose, guarded by the behavioural check so that a
measurement whose name happens to contain a label-ish token (e.g. a column
named `detection_rate`) is still protected, exactly as the identifier branch
is guarded.

-----------------------------------------------------------------------------
FIX 3  The existing TTL guard misses the spelled-out form
-----------------------------------------------------------------------------
The timestamp branch already carries the comment "TTL and duration are not
timestamps despite 'time' substrings", and overrides to KEEP when the name
looks behavioural. _BEHAVIOURAL_NAME_RE contains `ttl` but not `time_to_live`,
so CICIoT2023's `Time_To_Live` -- flagged a timestamp by the profiler, whose
TS_HINTS matches the bare substring "time" -- was not caught by the guard the
author wrote for it.

-----------------------------------------------------------------------------
NOT FIXED HERE, deliberately
-----------------------------------------------------------------------------
profiler_core.TS_HINTS and ID_HINTS match bare substrings, so "time" flags
Time_To_Live as a timestamp and "id" flags every CICFlowMeter `Idle *` column
as an identifier. The `Idle *` cases are currently rescued by the behavioural
guard and cause no drops. Fixing the profiler would change what the LLM is
shown, which would make the re-run no longer attributable to these three
fixes. It belongs in a separate change, and meanwhile it is a limitation worth
stating.

USAGE
    python patch_verifier_fixes.py --dry-run
    python patch_verifier_fixes.py
    python patch_verifier_fixes.py --revert
    python verifier_core.py          # the file's own self-test, extended
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

TARGET = "verifier_core.py"

# ------------------------------------------------------------- FIX 1 --------
E1_OLD = '''from sklearn.metrics import f1_score'''
E1_NEW = '''from sklearn.metrics import f1_score, matthews_corrcoef'''

E2_OLD = '''STRONG_T = 0.98   # single column F1 above this = empirically label-determining
WEAK_T = 0.90     # above this = suspicious'''
E2_NEW = '''# Probe verdict thresholds, on MCC.
#
# These replace F1 thresholds of 0.98 / 0.90. F1 on the positive class is
# near-ceiling by construction when the positive class is the majority: a
# constant always-attack predictor scores 2p/(p+1), which is 0.9847 at
# CICIoT2023's prevalence and 0.9999 at Bot-IoT's, both above the old 0.98
# cutoff. The probe therefore certified any column on those benchmarks. MCC is
# 0 for a constant predictor at every prevalence.
#
# The values below are set by judgement, not derived, and are kept as module
# constants so they can be sensitivity-checked.
STRONG_T = 0.95   # single-column MCC above this = empirically label-determining
WEAK_T = 0.70     # above this = suspicious

# Retained for reference and reporting: the old F1 cutoffs.
STRONG_T_F1_LEGACY = 0.98
WEAK_T_F1_LEGACY = 0.90'''

E3_OLD = '''    clf = DecisionTreeClassifier(max_depth=8, random_state=seed)
    clf.fit(Xtr, ytr)
    f1 = f1_score(yte, clf.predict(Xte), zero_division=0)

    if f1 >= STRONG_T:
        verdict = "label_determining"
    elif f1 >= WEAK_T:
        verdict = "suspicious"
    else:
        verdict = "no_leakage_evidence"
    return {"f1": round(float(f1), 6), "verdict": verdict}'''
E3_NEW = '''    clf = DecisionTreeClassifier(max_depth=8, random_state=seed)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    # MCC drives the verdict; F1 is kept for continuity and for the record.
    # A constant predictor scores MCC 0 at any prevalence, where its F1 on the
    # positive class approaches 1 as prevalence approaches 1.
    mcc = float(matthews_corrcoef(yte, pred))
    f1 = float(f1_score(yte, pred, zero_division=0))

    if mcc >= STRONG_T:
        verdict = "label_determining"
    elif mcc >= WEAK_T:
        verdict = "suspicious"
    else:
        verdict = "no_leakage_evidence"
    return {"mcc": round(mcc, 6), "f1": round(f1, 6),
            "metric": "mcc", "verdict": verdict}'''

# ------------------------------------------------------------- FIX 3 --------
E4_OLD = '''    r"rerror|login|shell|root|compromised|failed|fragment|urgent|hot|"
    r"num_|_num|per_sec|iat)",'''
E4_NEW = '''    r"rerror|login|shell|root|compromised|failed|fragment|urgent|hot|"
    r"num_|_num|per_sec|iat|time.?to.?live)",'''

# ------------------------------------------------------------- FIX 2 --------
E5_OLD = '''        elif cat == "legitimate" and probe.get("verdict") == "label_determining":
            decision = "WARN_separable_or_missed_leakage"
        else:
            decision = "KEEP"'''
E5_NEW = '''        elif cat == "legitimate" and name_label and not name_behav:
            # Label-derived NAME evidence proposes on its own, in the same way
            # structural identifier evidence does above. _LABEL_DERIVED_NAME_RE
            # matches only names that ARE the attack class/type/category or a
            # label-assigned metadata score; such a column is not a legitimate
            # feature whatever the model called it. The behavioural guard keeps
            # a measurement whose name merely contains a label-ish token (say
            # `detection_rate`) safe, mirroring the identifier branch.
            #
            # Without this, NSL-KDD `level` was unrecoverable: its probe is only
            # moderate, so the probe could not confirm it, and the name could
            # not act unless the model proposed first.
            decision = "DROP_label_metadata"

        elif cat == "legitimate" and probe.get("verdict") == "label_determining":
            decision = "WARN_separable_or_missed_leakage"
        else:
            decision = "KEEP"'''

# -------------------------------------------- extend the file's self-test ---
E6_OLD = '''    for r in verify_flags(df, attack, flags):
        p = r["probe"]
        print(f"{r['name']:<18} llm={r['llm_category']:<14} "
              f"probe_f1={p['f1'] if p else None:<9} → {r['decision']}")'''
E6_NEW = '''    for r in verify_flags(df, attack, flags):
        p = r["probe"]
        print(f"{r['name']:<18} llm={r['llm_category']:<14} "
              f"mcc={p['mcc'] if p else None:<9} f1={p['f1'] if p else None:<9} "
              f"→ {r['decision']}")

    # ---- the three fixed cases ----------------------------------------
    print("\\n--- FIX 2: name evidence proposes even when the LLM says legitimate ---")
    for r in verify_flags(df, attack, [{"name": "level", "llm_category": "legitimate"}]):
        print(f"  level (llm=legitimate) → {r['decision']}   "
              f"(expect DROP_label_metadata)")

    print("\\n--- FIX 3: Time_To_Live is not a timestamp ---")
    df2 = df.copy()
    df2["Time_To_Live"] = rng.integers(32, 255, n)
    for r in verify_flags(df2, attack, [{"name": "Time_To_Live",
                                         "llm_category": "timestamp"}]):
        print(f"  Time_To_Live (llm=timestamp) → {r['decision']}   "
              f"(expect OVERRIDE_timestamp_to_keep)")

    print("\\n--- FIX 1: a constant predictor at 97% prevalence ---")
    nn = 20_000
    y97 = np.ones(nn, dtype=int)
    y97[: int(nn * 0.0301)] = 0
    const = pd.Series(np.ones(nn))          # one value: predicts the majority
    pr = probe_column(const, y97, seed=0)
    print(f"  constant column, prevalence {y97.mean():.4f}")
    print(f"    MCC {pr['mcc']}  F1 {pr['f1']}  verdict {pr['verdict']}")
    print(f"    (old logic: F1 {pr['f1']} >= {STRONG_T_F1_LEGACY} would have said "
          f"label_determining)")'''

EDITS = [
    ("FIX 1a  import matthews_corrcoef", E1_OLD, E1_NEW),
    ("FIX 1b  thresholds on MCC", E2_OLD, E2_NEW),
    ("FIX 1c  probe scores with MCC", E3_OLD, E3_NEW),
    ("FIX 3   behavioural pattern catches time_to_live", E4_OLD, E4_NEW),
    ("FIX 2   name_label proposes independently", E5_OLD, E5_NEW),
    ("self-test extended to the three cases", E6_OLD, E6_NEW),
]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tgt = Path(a.target)
    bak = Path(a.target + ".pre_fixes_backup")

    if a.revert:
        if not bak.exists():
            sys.exit(f"ABORT: no backup at {bak}")
        shutil.copy2(bak, tgt)
        print(f"restored {tgt} from {bak}")
        return

    if not tgt.exists():
        sys.exit(f"ABORT: {tgt} not found. Run this from the folder holding it.")

    src = tgt.read_text(encoding="utf-8")

    if "matthews_corrcoef" in src and "DROP_label_metadata\"\n\n        elif" in src:
        print("Already patched; nothing to do. --revert to undo.")
        return

    problems = []
    for name, old, _ in EDITS:
        n = src.count(old)
        if n != 1:
            problems.append(f"  {name}: anchor found {n} times, expected 1")
    if problems:
        print("ABORT: anchors do not match this copy.\n" + "\n".join(problems))
        print("\nNothing written. Send me verifier_core.py as it stands and I\n"
              "will re-anchor.")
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
    print("\nRun the self-test first -- it exercises all three fixes:")
    print("  python verifier_core.py")


if __name__ == "__main__":
    main()
