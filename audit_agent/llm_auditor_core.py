"""
IDS-ReComm Audit Agent — Stage 2: LLM Semantic Auditor (core logic)

Sends the schema profile to a local LLM (Ollama) and receives a structured
audit: per-column category + rationale, plus proposed dataset configuration.

The LLM PROPOSES; the empirical verifier (Stage 3) DISPOSES. Nothing the LLM
says enters the pipeline without empirical confirmation or a deterministic
rule (identifiers/timestamps are always dropped).

Requires: Ollama running locally (https://ollama.com), e.g.
    ollama pull qwen2.5:7b
    ollama serve            # usually auto-started
"""

import json
import re
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:14b"

CATEGORIES = ("label_derived", "identifier", "timestamp", "legitimate")

SYSTEM_PROMPT = """You are an expert in network-security datasets and machine-\
learning data leakage. You audit Intrusion Detection System (IDS) dataset \
schemas and assign every column to exactly ONE category. Your goal is to \
exclude ONLY columns that leak the label or identify entities — never to \
exclude legitimate traffic features.

THE FOUR CATEGORIES (assign exactly one per column):

1. label_derived — the column IS the attack label or is computed FROM it.
   Concretely: multi-class attack-category columns that parent a binary label \
(e.g. 'attack_cat', 'type', 'category', 'subcategory', 'traffic_category'), \
or metadata scores assigned from label knowledge (e.g. NSL-KDD 'level'/\
'difficulty', which encodes how many classifiers detected each record). \
Signals: the NAME refers to attack class/type/category/difficulty, AND/OR the \
normalised mutual information is very high (> 0.9). A high-cardinality \
behavioural feature with high MI is NOT label_derived — separability is not \
leakage.

2. identifier — a value that names an ENTITY or ROW, not a behaviour.
   ONLY these qualify: IP addresses (e.g. 192.168.1.5), MAC addresses, flow \
IDs / session UIDs, row-index columns (e.g. 'id', 'Unnamed: 0', 'pkSeqID'), \
and raw port numbers used purely as endpoint identifiers. An identifier \
typically has a near-unique value ratio OR values that look like addresses/IDs.

3. timestamp — an ABSOLUTE time: capture date, flow start/end epoch \
('stime', 'ltime', 'Timestamp'). NOT durations, NOT inter-arrival times, NOT \
time-to-live (TTL is a hop counter, a legitimate feature).

4. legitimate — EVERYTHING ELSE. All genuine traffic behaviour: durations, \
byte/packet counts, rates, statistical aggregates (mean/std/min/max/variance), \
TCP flag counts and flag indicators, protocol-type fields, connection-state \
fields, per-host and per-service rate features, login/shell/file COUNTS and \
binary indicator flags (e.g. 'logged_in', 'root_shell', 'is_guest_login', \
'num_failed_logins', 'wrong_fragment', 'num_compromised'). These describe what \
happened on the connection and MUST be kept.

HARD RULES:
- DEFAULT TO legitimate. If you are not certain a column is label_derived, \
identifier, or timestamp, it is legitimate. Uncertainty means legitimate.
- A count, rate, ratio, flag, or indicator is NEVER an identifier. Identifiers \
are addresses, IDs, and row indices — not measurements.
- Do NOT flag a column merely because its name is unfamiliar. Content/host/\
service features in NSL-KDD (hot, num_root, srv_count, dst_host_* rates) are \
all legitimate.
- Categorical STRING features that are legitimate (e.g. 'protocol_type', \
'service', 'flag', 'proto', 'state', 'conn_state') go in CAT_COLS, NOT \
DROP_COLS. They are kept and label-encoded.
- Give each column an accurate, specific rationale. Do NOT reuse a generic \
phrase across many columns; if you catch yourself writing the same rationale \
repeatedly, you are mis-classifying.

KNOWN PRECEDENTS (recognise but do not over-generalise):
- NSL-KDD: DROP 'level' only. 'protocol_type','service','flag' are CAT_COLS. \
Everything else is legitimate.
- UNSW-NB15: DROP 'attack_cat','id'. 'proto','service','state' are CAT_COLS.
- ToN-IoT: DROP 'type','src_ip','dst_ip'. Protocol/service/state strings are CAT_COLS.
- BoT-IoT: DROP 'category','subcategory' and identifier columns (pkSeqID, \
saddr, daddr, stime, ltime).
- HIKARI-2021: DROP 'traffic_category' and flow identifiers (uid, originh, responh).
- CSE-CIC-IDS2018: DROP 'Flow ID','Src IP','Dst IP','Timestamp'.

Respond with ONLY a JSON object — no markdown fences, no commentary."""

USER_TEMPLATE = """Audit this IDS dataset schema.

Dataset label column: {label_col}
Inferred label mapping: {label_map}
Class distribution: {label_dist}

Columns (sorted by normalised mutual information with label, descending):
{columns_block}

Classify EVERY column above. Remember: the large majority of columns in an IDS
dataset are legitimate traffic features and must be kept. Typically only a
handful of columns (the attack-category column, IP/ID/timestamp columns) are
dropped. If your DROP list has more than ~6 columns for a standard flow
dataset, re-check — you are probably mis-flagging legitimate features.

Return JSON with exactly this structure:
{{
  "columns": [
    {{"name": "<column>", "category": "label_derived|identifier|timestamp|legitimate",
      "rationale": "<one specific sentence unique to this column>"}}
  ],
  "proposed_config": {{
    "LABEL_COL": "<label column>",
    "LABEL_MAP": "<binary|direct|benign_zero|nonzero_one>",
    "DROP_COLS": ["<only label_derived + identifier + timestamp columns>"],
    "CAT_COLS": ["<legitimate STRING/categorical columns needing encoding>"]
  }}
}}
Every column listed above must appear exactly once in "columns"."""


import re as _re_triage

# Patterns that make a column worth the LLM's attention. A column is sent to the
# LLM only if it is plausibly leakage/identifier/timestamp/categorical; obvious
# benign numeric features are auto-classified 'legitimate' without an LLM call.
# This keeps the prompt small on wide datasets (CSE-CIC-IDS2018 has 84 columns,
# only ~6 of which need semantic judgement).
_SUSPICIOUS_NAME_RE = _re_triage.compile(
    r"(attack|categ|subcateg|\btype\b|\bclass\b|\blabel\b|traffic|difficulty|"
    r"\blevel\b|detection|confidence|"                        # label-derived hints
    r"\bid\b|_id\b|\buid\b|flow.?id|session|unnamed|\bindex\b|"  # identifier hints
    r"\bseq\b|addr|\bip\b|\bmac\b|\bhost\b|\bport\b|"         # identifier hints
    r"\btime\b|timestamp|\bdate\b|\bstamp\b)",                # timestamp hints
    _re_triage.IGNORECASE,
)
_MI_SUSPICION_THRESHOLD = 0.30   # columns above this MI are leakage candidates


def select_columns_for_llm(profile: dict, force_all_below: int = 25):
    """
    Split profile columns into those that need LLM judgement vs those that can
    be auto-classified legitimate.

    A column is sent to the LLM if ANY of:
      - it has a suspicious name (attack/category/id/ip/timestamp-like)
      - it carries a profiler heuristic flag
      - its normalised MI with the label exceeds the suspicion threshold
      - it is a string/object/categorical column (needs CAT_COLS vs drop routing)
      - its cardinality is very low (<=1 handled elsewhere; small categoricals
        could be attack-category columns)

    If the total column count is small (<= force_all_below), everything is sent
    to the LLM regardless — the reduction only matters for wide datasets.

    Returns (llm_columns, auto_legit_names).
    """
    cols = profile["columns"]
    if len(cols) <= force_all_below:
        return cols, []

    llm_cols, auto_legit = [], []
    for c in cols:
        name = c["name"]
        dtype = str(c.get("dtype", "")).lower()
        mi = c.get("mi_normalised") or 0
        flags = c.get("heuristic_flags") or []
        card = c.get("cardinality", 999999)

        is_stringy = ("object" in dtype or "string" in dtype or "category" in dtype)
        suspicious = (
            bool(_SUSPICIOUS_NAME_RE.search(name))
            or bool(flags)
            or mi >= _MI_SUSPICION_THRESHOLD
            or is_stringy
            or card <= 3            # tiny categorical -> possible attack-class col
        )
        if suspicious:
            llm_cols.append(c)
        else:
            auto_legit.append(name)
    return llm_cols, auto_legit


def format_columns_block(profile: dict, max_cols: int = 120, columns=None) -> str:
    lines = []
    src = columns if columns is not None else profile["columns"]
    for c in src[:max_cols]:
        flags = ",".join(c["heuristic_flags"]) if c["heuristic_flags"] else "-"
        samples = "; ".join(c["value_samples"][:5]) if c["value_samples"] else "-"
        lines.append(
            f"- {c['name']} | dtype={c['dtype']} | card={c['cardinality']} "
            f"| uniq_ratio={c['unique_ratio']} | mi_norm={c.get('mi_normalised')} "
            f"| flags={flags} | samples: {samples}"
        )
    return "\n".join(lines)


def build_prompt(profile: dict, columns=None) -> str:
    return USER_TEMPLATE.format(
        label_col=profile["label_col"],
        label_map=profile["inferred_label_map"],
        label_dist=json.dumps(profile["label_distribution"]),
        columns_block=format_columns_block(profile, columns=columns),
    )


def call_ollama(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system: str = SYSTEM_PROMPT,
    url: str = OLLAMA_URL,
    temperature: float = 0.0,
    timeout: int = 1800,
) -> str:
    """Call local Ollama; returns raw response text."""
    payload = json.dumps({
        "model": model,
        "system": system,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 16384,
                    "num_predict": 4096},
        "format": "json",
    }).encode()
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    return body["response"]


def parse_llm_response(raw: str, profile: dict, auto_legit=None) -> dict:
    """Parse and validate the LLM's JSON audit. Repairs common issues.

    auto_legit: names of columns that were deterministically classified
    legitimate and never sent to the LLM (from select_columns_for_llm). These
    are added back as legitimate and are NOT counted as LLM-skipped defaults.
    """
    auto_legit = set(auto_legit or [])
    # Strip accidental markdown fences
    raw = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    audit = json.loads(raw)

    expected = {c["name"] for c in profile["columns"]}
    seen = {}
    for entry in audit.get("columns", []):
        name = entry.get("name")
        cat = entry.get("category", "").strip().lower()
        if name in expected and cat in CATEGORIES:
            seen[name] = {
                "name": name,
                "llm_category": cat,
                "llm_rationale": entry.get("rationale", "")[:300],
            }

    # Columns triaged as obviously legitimate (never sent to LLM)
    for name in auto_legit:
        if name not in seen:
            seen[name] = {
                "name": name,
                "llm_category": "legitimate",
                "llm_rationale": "auto-classified legitimate (not sent to LLM: "
                                 "benign numeric feature, low MI, no flags)",
            }

    # Any remaining column the LLM was asked about but skipped -> legitimate
    missing = expected - set(seen)
    for name in missing:
        seen[name] = {
            "name": name,
            "llm_category": "legitimate",
            "llm_rationale": "not classified by LLM; defaulted to legitimate",
        }

    cfg = audit.get("proposed_config", {})
    return {
        "columns": list(seen.values()),
        "proposed_config": {
            "LABEL_COL": cfg.get("LABEL_COL", profile["label_col"]),
            "LABEL_MAP": cfg.get("LABEL_MAP", profile["inferred_label_map"]),
            "DROP_COLS": [c for c in cfg.get("DROP_COLS", []) if c in expected],
            "CAT_COLS": [c for c in cfg.get("CAT_COLS", []) if c in expected],
        },
        "n_unclassified_defaulted": len(missing),
        "n_auto_legitimate": len(auto_legit),
        "n_sent_to_llm": len(expected) - len(auto_legit),
    }


def audit_schema(profile: dict, model: str = DEFAULT_MODEL, verbose: bool = True,
                 system: str | None = None) -> dict:
    """End-to-end Stage 2: triage → prompt (suspicious cols only) → LLM → parse.

    Only columns that plausibly need semantic judgement are sent to the LLM;
    obvious benign numeric features are auto-classified legitimate. This keeps
    the prompt small on wide datasets, avoiding CPU-LLM timeouts.
    """
    llm_cols, auto_legit = select_columns_for_llm(profile)
    if verbose:
        print(f"  Column triage: {len(llm_cols)} sent to LLM, "
              f"{len(auto_legit)} auto-classified legitimate "
              f"(of {len(profile['columns'])} total)")
    prompt = build_prompt(profile, columns=llm_cols)
    # `system` lets the caller substitute a de-primed prompt. Defaults to the
    # published SYSTEM_PROMPT, which names 20 of the 23 ground-truth leakage
    # columns in the evaluation suite and so cannot be used for a detection
    # measurement -- see prompt_variants.py.
    raw = call_ollama(prompt, model=model, system=system or SYSTEM_PROMPT)
    out = parse_llm_response(raw, profile, auto_legit=auto_legit)
    out["system_prompt_sha256"] = _sha256(system or SYSTEM_PROMPT)
    return out


def _sha256(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    # Offline self-test: exercise the parser with a canned LLM response.
    fake_profile = {
        "label_col": "label",
        "inferred_label_map": "direct",
        "label_distribution": {"benign_0": 100, "attack_1": 100},
        "columns": [
            {"name": "type", "dtype": "object", "cardinality": 4,
             "unique_ratio": 0.0002, "mi_normalised": 1.0,
             "heuristic_flags": [], "value_samples": ["ddos", "normal"]},
            {"name": "duration", "dtype": "float64", "cardinality": 19000,
             "unique_ratio": 0.95, "mi_normalised": 0.001,
             "heuristic_flags": ["near_unique_values"], "value_samples": ["1.2"]},
        ],
    }
    fake_response = json.dumps({
        "columns": [
            {"name": "type", "category": "label_derived",
             "rationale": "Multi-class parent of the binary label."},
        ],
        "proposed_config": {
            "LABEL_COL": "label", "LABEL_MAP": "direct",
            "DROP_COLS": ["type"], "CAT_COLS": [],
        },
    })
    parsed = parse_llm_response(fake_response, fake_profile)
    print(json.dumps(parsed, indent=2))
