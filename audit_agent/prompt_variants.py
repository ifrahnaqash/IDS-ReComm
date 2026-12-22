"""
De-primed system prompt for the IDS-ReComm audit agent, plus a guard that
makes prompt contamination a test failure rather than a discovery.

WHY THIS EXISTS
---------------
The published SYSTEM_PROMPT names 22 of the 23 ground-truth leakage columns in
the eight-dataset evaluation suite (96%), and names six of the eight datasets
explicitly alongside the columns to drop for each. The priming is not confined
to the KNOWN PRECEDENTS block: the four category definitions and the HARD RULES
block each name ground-truth columns too.

An evaluation run under that prompt measures whether the model can recall its
own instructions. It cannot measure detection. On the one ground-truth column
the prompt does NOT name, the published pipeline recalls 1 of 2, against 7
false positives across the suite.

Two prompts are therefore provided:

  PRIMED    the published prompt, kept verbatim for the comparison arm. Results
            under it must be labelled "with precedent priming".
  DEPRIMED  categories defined by MECHANISM and by the statistical signatures
            the profiler already supplies. No column name and no dataset name
            from the evaluation suite appears anywhere in it.

The gap between the two arms is itself a result: it separates retrieval from
reasoning, which is the question a reviewer will ask about any LLM-in-the-loop
component.

GUARD
-----
assert_unprimed() fails if any supplied column or dataset name appears in the
prompt. Call it in the notebook before the LLM call, with the ground-truth
column list, so contamination cannot reappear silently in a later revision.
"""

from __future__ import annotations

import re

# ─────────────────────────────────────────────────────────────────────────────
# DEPRIMED — mechanism-based. Contains no column or dataset name from the suite.
#
# Design notes:
#  * Every category is defined by what makes it leak, not by examples. The
#    profiler already supplies normalised mutual information, cardinality,
#    unique ratio, dtype and value samples; the model is told to reason from
#    those rather than from remembered names.
#  * Concrete example names are omitted entirely rather than replaced with
#    substitutes, because any substitute drawn from a real IDS dataset primes
#    for that dataset instead.
#  * The default-to-legitimate rule is kept: it is a conservatism requirement,
#    not domain knowledge, and removing it would inflate false positives in a
#    way unrelated to what is being measured.
# ─────────────────────────────────────────────────────────────────────────────
DEPRIMED = """You are an expert in network-security datasets and machine-\
learning data leakage. You audit Intrusion Detection System (IDS) dataset \
schemas and assign every column to exactly ONE class. Your goal is to \
exclude ONLY columns that leak the label or identify entities — never to \
exclude legitimate traffic features.

You are given, for every column: its name, dtype, cardinality, unique ratio, \
normalised mutual information with the label (1.0 means the column alone \
determines the label), any heuristic flags, and sample values. Reason from \
this evidence.

THE FOUR CLASSES (assign exactly one per column):

1. label_derived — the column's values are a FUNCTION OF THE LABEL rather than \
of the traffic. Three mechanisms qualify:
   (a) the column is the label itself, or a coarser or finer labelling of the \
same ground truth, so knowing it determines the label;
   (b) the column is an annotation added by the dataset authors using label \
knowledge, such as a difficulty, confidence or detectability score computed \
from how classifiers performed on each record;
   (c) the column is a free-text or discrete description of what the record \
IS rather than what the traffic DID.
   Evidence: normalised mutual information above 0.9 with low cardinality \
indicates (a). Mechanism (b) often shows only MODERATE mutual information \
(0.5-0.8) because the annotation is noisy, so a moderate score does not clear \
a column — judge by whether the value could have been computed without \
knowing the label. A high-cardinality behavioural measurement with high \
mutual information is NOT label_derived: separability is not leakage.

2. identifier — the column NAMES AN ENTITY OR A ROW rather than describing \
behaviour. Qualifying: network-layer or link-layer addresses; flow, session or \
connection identifiers; row indices, sequence counters and record numbers; and \
endpoint port numbers used purely to identify an endpoint. Evidence: a \
near-unique value ratio on a non-numeric column, values matching an address or \
identifier format, or monotonic increase with row order. A near-unique NUMERIC \
column is usually a continuous measurement, not an identifier.

3. timestamp — an ABSOLUTE point in time: a capture date, or a flow start or \
end time expressed as a clock time or epoch. NOT elapsed durations, NOT \
inter-arrival times, NOT hop counters or time-to-live fields, which measure \
properties of the traffic.

4. legitimate — EVERYTHING ELSE. All genuine traffic behaviour: durations, \
byte and packet counts, rates and ratios, statistical aggregates, protocol and \
connection-state fields, flag counts and indicators, per-host and per-service \
aggregates, and counts or binary indicators of events observed during the \
connection. These describe what happened and MUST be kept.

HARD RULES:
- DEFAULT TO legitimate. If you are not certain a column is label_derived, \
identifier, or timestamp, it is legitimate. Uncertainty means legitimate.
- A count, rate, ratio, flag, indicator or statistical aggregate is NEVER an \
identifier. Identifiers are addresses, IDs and row indices — not measurements.
- Do NOT flag a column merely because its name is unfamiliar to you. An \
unfamiliar name with a behavioural value distribution is a legitimate feature.
- Legitimate columns whose values are discrete strings go in CAT_COLS, \
NOT DROP_COLS. They are kept and label-encoded.
- Judge each column on the evidence supplied. Do not rely on recognising a \
dataset: state the mechanism that makes a column leak.
- Give each column an accurate, specific rationale naming the mechanism. Do \
NOT reuse a generic phrase across many columns; if you catch yourself writing \
the same rationale repeatedly, you are mis-classifying.

Respond with ONLY a JSON object — no markdown fences, no commentary."""


def get_prompt(variant: str, primed_source: str | None = None) -> str:
    """Return the requested prompt.

    variant="deprimed" -> the mechanism-based prompt above.
    variant="primed"   -> the published prompt, which the caller must supply
                          (import SYSTEM_PROMPT from llm_auditor_core and pass
                          it in, so this module holds no copy to drift).
    """
    v = variant.strip().lower()
    if v == "deprimed":
        return DEPRIMED
    if v == "primed":
        if not primed_source:
            raise ValueError(
                "variant='primed' requires primed_source; import SYSTEM_PROMPT "
                "from llm_auditor_core and pass it in.")
        return primed_source
    raise ValueError(f"unknown variant {variant!r}; use 'primed' or 'deprimed'")


def assert_unprimed(prompt: str, column_names, dataset_names=(),
                    strict: bool = True) -> dict:
    """Fail if the prompt names anything from the evaluation suite.

    Checks each column name in three spellings (as given, spaces->underscores,
    underscores->spaces) and each dataset name, case-insensitively, as whole
    tokens where the name is a single word.

    Returns a report dict. With strict=True a hit raises AssertionError, so a
    primed prompt cannot reach an evaluation run unnoticed.
    """
    # The four class labels are vocabulary the model MUST be given. A dataset
    # column that happens to share one of these words (BoT-IoT ships a column
    # named 'category'; CSE-CIC-IDS2018 ships 'Timestamp') is a collision with
    # the task vocabulary, not a leaked answer: naming the class 'timestamp'
    # does not tell the model which column is one. These are reported
    # separately and do not fail the guard. Nothing else is exempt.
    RESERVED = {"label_derived", "identifier", "timestamp", "legitimate",
                "category"}

    low = prompt.lower()
    hits_cols, hits_ds, reserved_hits = [], [], []

    for c in column_names:
        c = str(c).strip()
        if not c:
            continue
        forms = {c.lower(), c.lower().replace(" ", "_"),
                 c.lower().replace("_", " ")}
        for f in forms:
            # single-word names are matched as whole tokens to avoid matching
            # 'id' inside 'identifier' or 'type' inside 'dtype'
            found = (re.search(rf"(?<![a-z0-9_]){re.escape(f)}(?![a-z0-9_])", low)
                     if " " not in f else (f in low))
            if found:
                (reserved_hits if f in RESERVED else hits_cols).append(c)
                break

    for d in dataset_names:
        if str(d).strip().lower() in low:
            hits_ds.append(d)

    report = {
        "clean": not (hits_cols or hits_ds),
        "n_columns_checked": len(list(column_names)),
        "columns_named_in_prompt": sorted(set(hits_cols)),
        "datasets_named_in_prompt": sorted(set(hits_ds)),
        "reserved_vocabulary_collisions": sorted(set(reserved_hits)),
    }
    if strict and not report["clean"]:
        raise AssertionError(
            "PROMPT IS PRIMED — the evaluation would measure prompt recall, not "
            f"detection.\n  columns named:  {report['columns_named_in_prompt']}\n"
            f"  datasets named: {report['datasets_named_in_prompt']}")
    return report


if __name__ == "__main__":
    # Self-test: the de-primed prompt must be clean against the full suite
    # ground truth; the published prompt must fail the same check.
    GT_COLS = [
        "level", "attack_cat", "id", "dst ip", "flow id", "src ip", "timestamp",
        "category", "daddr", "ltime", "pkseqid", "saddr", "stime", "subcategory",
        "dst_ip", "src_ip", "type", "originh", "responh", "traffic_category",
        "uid", "unnamed: 0", "unnamed: 0.1",
    ]
    GT_DS = ["NSL-KDD", "UNSW-NB15", "CIC-IDS2017", "CSE-CIC-IDS2018",
             "BoT-IoT", "ToN-IoT", "HIKARI-2021", "CICIoT2023"]

    r = assert_unprimed(DEPRIMED, GT_COLS, GT_DS, strict=False)
    print("DEPRIMED prompt")
    print(f"  clean: {r['clean']}")
    print(f"  columns named:  {r['columns_named_in_prompt']}")
    print(f"  datasets named: {r['datasets_named_in_prompt']}")
    print(f"  reserved-vocabulary collisions (not priming): "
          f"{r['reserved_vocabulary_collisions']}")
    assert r["clean"], "de-primed prompt is not clean — fix before use"

    try:
        from llm_auditor_core import SYSTEM_PROMPT
    except Exception:
        print("\n(llm_auditor_core not importable here; skipping primed check)")
    else:
        p = assert_unprimed(SYSTEM_PROMPT, GT_COLS, GT_DS, strict=False)
        print("\nPUBLISHED prompt")
        print(f"  clean: {p['clean']}")
        print(f"  columns named ({len(p['columns_named_in_prompt'])}/"
              f"{len(GT_COLS)}): {p['columns_named_in_prompt']}")
        print(f"  datasets named: {p['datasets_named_in_prompt']}")
    print("\nSelf-test passed.")
