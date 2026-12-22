"""
Batch driver for the IDS-ReComm audit agent.

Replaces 16 manual notebook executions (8 datasets x 2 prompt arms) with one
command. The notebook remains useful for inspecting a single dataset; this is
for producing the evaluation.

WHAT IT ADDS OVER THE NOTEBOOK
  * Runs both prompt arms. "deprimed" is the detection measurement; "primed"
    reproduces the published prompt for comparison. Both run under the SAME
    code version, which the published results did not -- the CSE-CIC-IDS2018
    arms were run before and after the v12 union-loading fix, so that
    comparison measured a loader change, not a prompt change.
  * Calls assert_unprimed() before every LLM call. A primed prompt cannot
    reach a run labelled "deprimed".
  * Records provenance per run: ollama version, model digest, prompt variant,
    prompt SHA-256, profiler sample size, seed. LLM inference is not perfectly
    reproducible across model or runtime versions, so the digest is what makes
    a result citable.
  * Writes one folder per arm so evaluate_agent.py can score them separately.

PREREQUISITES
  pip install pandas numpy scikit-learn
  Ollama running, with the model pulled:  ollama pull qwen2.5:14b

USAGE
  1. Write data_paths.json mapping each dataset to its CSV file or directory:

       {
         "NSL-KDD":         "E:/Datasets/NSL-KDD/NSL-KDD.csv",
         "UNSW-NB15":       "E:/Datasets/UNSW-NB15/UNSW-NB15.csv",
         "CIC-IDS2017":     "E:/Datasets/CIC-IDS2017/MachineLearningCVE",
         "CSE-CIC-IDS2018": "E:/Datasets/CSE-CIC-IDS2018/CSVs",
         "Bot-IoT":         "E:/Datasets/BoT-IoT/BoT-IoT.csv",
         "ToN-IoT":         "E:/Datasets/ToN-IoT/ToN-IoT.csv",
         "HIKARI-2021":     "E:/Datasets/HIKARI-2021/HIKARI-2021.csv",
         "CICIoT2023":      "E:/Datasets/CICIoT2023/MERGED_CSV"
       }

  2. Extract the frozen ground truth (needed by the prompt guard):
       python run_audit_batch.py --make-ground-truth evaluation_results.json

  3. Run both arms:
       python run_audit_batch.py --data-map data_paths.json --arms deprimed primed

     or one dataset while testing:
       python run_audit_batch.py --data-map data_paths.json --arms deprimed \\
           --datasets NSL-KDD

OUTPUT
  audit_runs/deprimed/<DS>_verified_config.json   feed to evaluate_agent.py
  audit_runs/deprimed/<DS>_schema_profile.json
  audit_runs/deprimed/<DS>_audit_decisions.csv    per-column decision table
  audit_runs/provenance.json                      one record per run
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_auditor_core import SYSTEM_PROMPT, audit_schema  # noqa: E402
from profiler_core import _binarise_label, load_sample, profile_dataset  # noqa: E402
from prompt_variants import assert_unprimed, get_prompt  # noqa: E402
from verifier_core import verify_flags  # noqa: E402

SEED = 42
MAX_SAMPLE_ROWS = 200_000
MAX_FILES = 20
MODEL = "qwen2.5:14b"
CANONICAL_MAPS = {"binary", "direct", "benign_zero", "nonzero_one"}


# ─────────────────────────────────────────────────────────────────────────────
def ollama_provenance(model: str) -> dict:
    """Version and model digest. These are what make a run citable."""
    out = {"ollama_version": None, "model": model, "model_digest": None}
    try:
        out["ollama_version"] = subprocess.run(
            ["ollama", "--version"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except Exception as e:
        out["ollama_version"] = f"unavailable: {type(e).__name__}"
    try:
        r = subprocess.run(["ollama", "list"], capture_output=True, text=True,
                           timeout=30).stdout
        for line in r.splitlines():
            if line.split()[:1] == [model] or line.startswith(model):
                parts = line.split()
                if len(parts) > 1:
                    out["model_digest"] = parts[1]
                break
    except Exception as e:
        out["model_digest"] = f"unavailable: {type(e).__name__}"
    return out


def make_ground_truth(eval_results: Path, out: Path) -> dict:
    """Pull the frozen manual audit out of the published evaluation file.

    MC5 asks for the ground truth to be archived with a timestamp. This writes
    it as a standalone artifact so it can be cited and so the prompt guard has
    something to check against.
    """
    d = json.loads(eval_results.read_text())
    arm = d.get("verified") or next(iter(d.values()))
    gt = {ds: v["ground_truth"] for ds, v in arm["per_dataset"].items()}
    payload = {
        "extracted_from": str(eval_results),
        "extracted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": ("Frozen pre-agent manual leakage audit. CICIoT2023 was held "
                 "out of the manual audit and carries no leakage ground truth."),
        "per_dataset": gt,
    }
    out.write_text(json.dumps(payload, indent=2))
    n_leak = sum(len(v["leakage_cols"]) for v in gt.values())
    n_cat = sum(len(v["CAT_COLS"]) for v in gt.values())
    print(f"Wrote {out}: {len(gt)} datasets, {n_leak} leakage columns, "
          f"{n_cat} CAT_COLS")
    return payload


def ground_truth_names(gt: dict) -> tuple[list, list]:
    """Split ground truth into strict and advisory guard targets.

    STRICT: leakage and redundancy columns. These are the detection targets the
    evaluation scores, so naming one in the prompt hands over the answer and
    must fail the guard.

    ADVISORY: CAT_COLS and preference columns. Four of these -- 'flag',
    'protocol', 'service', 'state' -- are also the basic vocabulary of network
    traffic. A prompt that may not use the words protocol or flag cannot
    describe the domain at all, and CAT_COLS is scored separately (by Jaccard)
    rather than as detection. These are reported, not enforced, and the overlap
    belongs in the paper's threats-to-validity rather than being hidden.
    """
    strict, advisory = set(), set()
    for v in gt["per_dataset"].values():
        for key in ("leakage_cols", "redundancy_cols"):
            strict.update(v.get(key) or [])
        for key in ("CAT_COLS", "preference_cols"):
            advisory.update(v.get(key) or [])
    return sorted(strict), sorted(advisory - strict)


# ─────────────────────────────────────────────────────────────────────────────
def is_genuinely_categorical(s: pd.Series) -> bool:
    """Notebook Stage 4 logic, verbatim in effect.

    pandas reads numeric columns as object when the CSV holds 'Infinity'/'NaN'
    strings or stray header rows (CSE-CIC-IDS2018 does both), so an
    object-dtype test alone would sweep numeric flow features into CAT_COLS and
    label-encode them.
    """
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return False
    probe = s.dropna().astype(str).str.strip().head(2000)
    if len(probe) == 0:
        return False
    norm = probe.str.lower().replace(
        {"infinity": "inf", "-infinity": "-inf", "nan": "0", "": "0"})
    return pd.to_numeric(norm, errors="coerce").notna().mean() < 0.95


def audit_one(ds: str, path: str, arm: str, prompt: str, outdir: Path,
              model: str) -> dict:
    """Profile -> LLM -> verify -> config, for one dataset under one prompt."""
    t0 = time.time()
    df = load_sample(path, max_rows=MAX_SAMPLE_ROWS, seed=SEED,
                     max_files=MAX_FILES)
    profile = profile_dataset(df, label_col=None, seed=SEED)
    (outdir / f"{ds}_schema_profile.json").write_text(
        json.dumps(profile, indent=2))

    audit = audit_schema(profile, model=model, verbose=True, system=prompt)

    y, _ = _binarise_label(df[profile["label_col"]])
    flag_map = {c["name"]: c.get("heuristic_flags", []) for c in profile["columns"]}
    for c in audit["columns"]:
        c["profiler_flags"] = flag_map.get(c["name"], [])
    verified = verify_flags(df.drop(columns=[profile["label_col"]]), y,
                            audit["columns"], seed=SEED)

    label = profile["label_col"]
    leakage_drop = sorted({r["name"] for r in verified
                           if r["decision"].startswith("DROP") and r["name"] != label})
    duplicate_drop = sorted({d["column"] for d in profile.get("duplicate_columns", [])
                             if d["column"] != label})
    final_drop = sorted(set(leakage_drop) | set(duplicate_drop))
    kept = [c for c in df.columns if c != label and c not in final_drop]
    final_cat = sorted([c for c in kept if is_genuinely_categorical(df[c])])

    raw_map = profile["inferred_label_map"]
    benign_token = None
    if raw_map in CANONICAL_MAPS:
        label_map = raw_map
    elif "(" in raw_map:
        label_map = "custom"
        benign_token = raw_map[raw_map.index("(") + 1: raw_map.rindex(")")]
    else:
        label_map = raw_map

    cfg = {
        "DATASET": ds, "PROMPT_ARM": arm,
        "LABEL_COL": audit["proposed_config"]["LABEL_COL"],
        "LABEL_MAP": label_map, "BENIGN_TOKEN": benign_token,
        "DROP_COLS": final_drop, "CAT_COLS": final_cat,
        "leakage_columns": leakage_drop,
        "duplicate_columns": profile.get("duplicate_columns", []),
        "verifier_rejected_llm_flags": sorted(
            {r["name"] for r in verified if r["decision"] == "REJECT_llm_flag"}),
        "warnings_for_human_review": sorted(
            {r["name"] for r in verified if r["decision"].startswith("WARN")}),
        "identifier_overrides_to_keep": sorted(
            {r["name"] for r in verified if r["decision"].startswith("OVERRIDE")}),
    }
    (outdir / f"{ds}_verified_config.json").write_text(json.dumps(cfg, indent=2))

    # Per-column decision table: MC7 asks which evidence confirmed each column.
    pd.DataFrame([{
        "column": r["name"], "llm_category": r["llm_category"],
        "probe_f1": (r["probe"] or {}).get("f1"),
        "probe_verdict": (r["probe"] or {}).get("verdict"),
        "name_label_signal": r.get("name_label_signal"),
        "name_identifier_signal": r.get("name_identifier_signal"),
        "name_behavioural_signal": r.get("name_behavioural_signal"),
        "unique_ratio": r.get("unique_ratio"),
        "profiler_flags": ";".join(r.get("profiler_flags") or []),
        "decision": r["decision"],
        "llm_rationale": r.get("llm_rationale", "")[:200],
    } for r in verified]).to_csv(outdir / f"{ds}_audit_decisions.csv", index=False)

    return {
        "dataset": ds, "arm": arm, "elapsed_s": round(time.time() - t0, 1),
        "rows_sampled": int(profile["n_rows_sampled"]),
        "n_columns": int(profile["n_columns"]),
        "label_col": label, "label_map": raw_map,
        "n_sent_to_llm": audit.get("n_sent_to_llm"),
        "n_auto_legitimate": audit.get("n_auto_legitimate"),
        "n_unclassified_defaulted": audit.get("n_unclassified_defaulted"),
        "system_prompt_sha256": audit.get("system_prompt_sha256"),
        "n_drop": len(final_drop), "n_cat": len(final_cat),
        "leakage_columns": leakage_drop,
    }


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-ground-truth", metavar="EVAL_RESULTS_JSON")
    ap.add_argument("--ground-truth", default="ground_truth.json")
    ap.add_argument("--data-map", default="data_paths.json")
    ap.add_argument("--arms", nargs="+", default=["deprimed"],
                    choices=["deprimed", "primed"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--outdir", default="audit_runs")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()

    gt_path = Path(a.ground_truth)
    if a.make_ground_truth:
        make_ground_truth(Path(a.make_ground_truth), gt_path)
        return
    if not gt_path.exists():
        sys.exit(f"{gt_path} not found. Run with --make-ground-truth "
                 f"evaluation_results.json first.")
    gt = json.loads(gt_path.read_text())
    gt_names, advisory_names = ground_truth_names(gt)
    ds_names = list(gt["per_dataset"])

    dm = Path(a.data_map)
    if not dm.exists():
        sys.exit(f"{dm} not found. See the docstring for its format.")
    paths = json.loads(dm.read_text())
    targets = a.datasets or list(paths)
    missing = [t for t in targets if t not in paths]
    if missing:
        sys.exit(f"No path in {dm} for: {missing}")

    root = Path(a.outdir)
    root.mkdir(parents=True, exist_ok=True)
    prov = ollama_provenance(a.model)
    print(f"ollama {prov['ollama_version']} | model {prov['model']} "
          f"| digest {prov['model_digest']}\n")

    records = []
    for arm in a.arms:
        prompt = get_prompt(arm, primed_source=SYSTEM_PROMPT)
        outdir = root / arm
        outdir.mkdir(parents=True, exist_ok=True)

        check = assert_unprimed(prompt, gt_names, ds_names, strict=False)
        adv = assert_unprimed(prompt, advisory_names, (), strict=False)
        print("=" * 78)
        print(f"ARM: {arm}   prompt clean (detection targets): {check['clean']}")
        print(f"  advisory overlap (CAT_COLS / generic networking vocabulary): "
              f"{adv['columns_named_in_prompt']}")
        if not check["clean"]:
            print(f"  LEAKAGE columns named in prompt "
                  f"({len(check['columns_named_in_prompt'])}/{len(gt_names)}): "
                  f"{check['columns_named_in_prompt'][:8]}...")
            print(f"  datasets named: {check['datasets_named_in_prompt']}")
        if arm == "deprimed":
            # Hard stop: a primed prompt must never be scored as a detection run.
            assert_unprimed(prompt, gt_names, ds_names, strict=True)
            print("  guard passed: no ground-truth column or dataset named")
        else:
            print("  EXPECTED to be primed. Results from this arm must be")
            print("  reported as 'with precedent priming', never as detection.")
        print("=" * 78)

        record_adv = adv["columns_named_in_prompt"]
        for ds in targets:
            print(f"\n[{arm}] {ds}")
            try:
                rec = audit_one(ds, paths[ds], arm, prompt, outdir, a.model)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                records.append({"dataset": ds, "arm": arm,
                                "error": f"{type(e).__name__}: {e}"})
                continue
            rec.update(prov)
            rec["prompt_clean_detection_targets"] = check["clean"]
            rec["prompt_advisory_overlap"] = record_adv
            records.append(rec)
            print(f"  {rec['elapsed_s']}s | DROP {rec['n_drop']} "
                  f"CAT {rec['n_cat']} | leakage {rec['leakage_columns']}")

    (root / "provenance.json").write_text(json.dumps({
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED, "max_sample_rows": MAX_SAMPLE_ROWS,
        "max_files": MAX_FILES, "runs": records,
    }, indent=2))

    ok = [r for r in records if "error" not in r]
    print(f"\n{len(ok)} of {len(records)} runs completed. "
          f"Provenance: {root / 'provenance.json'}")
    if ok:
        print("\nNext:")
        print(f"  python evaluation/confirm_duplicates.py --config_dir "
              f"{root}/{a.arms[0]} --data_map {dm}")
        print(f"  python evaluation/evaluate_agent.py --verified_dir "
              f"{root}/{a.arms[0]} --mock_dir mock_configs")


if __name__ == "__main__":
    main()
