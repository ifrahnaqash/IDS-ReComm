"""
IDS-ReComm Audit Agent — Stage 3: Empirical Verifier (core logic)
Deterministic leakage confirmation via single-column probes. No LLM involvement.

The probe: train a shallow Decision Tree on ONE column alone.
  - F1 >= strong_threshold  → column alone nearly determines the label → LEAKAGE CONFIRMED
  - F1 >= weak_threshold    → suspicious, needs semantic judgment
  - else                    → no empirical evidence of leakage

This cannot distinguish 'legitimately separable feature' from 'label-derived
column' — that distinction is semantic and belongs to the LLM auditor. The
verifier's role is to confirm or reject the LLM's *mechanism* claim: if the
LLM says a column is label-derived, its single-column probe MUST be
near-perfect; if it is not, the LLM flag is rejected.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.preprocessing import LabelEncoder

# Probe verdict thresholds, on MCC.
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
WEAK_T_F1_LEGACY = 0.90

# sklearn tree estimators cast X to float32 internally, so any replacement
# value for inf must be safely inside the float32 range — using float64 limits
# overflows back to inf during the cast.
_F32_MAX = float(np.finfo(np.float32).max)
_SAFE_HI = _F32_MAX / 4.0
_SAFE_LO = -_SAFE_HI


def sanitise_numeric(values: np.ndarray) -> np.ndarray:
    """
    Make an array safe for sklearn: no NaN, no inf, no float64 values that
    overflow when cast to float32. Returns float32.

    Network-flow features routinely contain inf (rate columns computed as
    bytes/duration with duration == 0) and extreme finite magnitudes, so this
    has to handle both cases, not just inf.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = np.nan_to_num(v, nan=0.0, posinf=_SAFE_HI, neginf=_SAFE_LO)
    np.clip(v, _SAFE_LO, _SAFE_HI, out=v)
    return v.astype(np.float32).reshape(-1, 1)


def probe_column(
    x: pd.Series,
    y: np.ndarray,
    seed: int = 42,
    max_rows: int = 100_000,
) -> dict:
    """Train DT(depth<=8) on a single column; return test F1 and verdict."""
    s = x.copy()
    if len(s) > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(s), size=max_rows, replace=False)
        s = s.iloc[idx]
        y = y[idx]

    mask = s.notna()
    s, y = s[mask], y[mask.to_numpy()]
    if len(s) < 100 or len(np.unique(y)) < 2:
        return {"f1": None, "verdict": "insufficient_data"}

    if pd.api.types.is_numeric_dtype(s):
        X = sanitise_numeric(s.to_numpy())
    else:
        X = LabelEncoder().fit_transform(s.astype(str)).reshape(-1, 1)

    try:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=seed
        )

    clf = DecisionTreeClassifier(max_depth=8, random_state=seed)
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
            "metric": "mcc", "verdict": verdict}


import re as _re

# Column-name patterns that independently corroborate an LLM 'label_derived'
# call even when the single-column probe is only moderately predictive.
# These name the attack class/type/category or a label-assigned metadata score.
_LABEL_DERIVED_NAME_RE = _re.compile(
    r"(attack.?cat|attack.?type|^category$|subcategory|traffic.?category|"
    r"^type$|^class$|^label$|difficulty|^level$|detection|confidence)",
    _re.IGNORECASE,
)

# Column-name patterns that independently corroborate an 'identifier' call.
# A measurement (count/rate/ratio/flag/mean/...) is NEVER an identifier, so if
# the name looks behavioural we withhold corroboration and require probe/other
# evidence — this stops small models' "everything is an identifier" failure
# from silently dropping legitimate features.
_IDENTIFIER_NAME_RE = _re.compile(
    r"(^id$|_id$|^uid$|flow.?id|session|^unnamed|index|seq(uence)?|"
    r"addr|(^|_)ip($|_)|mac|host.?name)",
    _re.IGNORECASE,
)
_BEHAVIOURAL_NAME_RE = _re.compile(
    r"(count|rate|ratio|mean|std|min|max|var|sum|avg|bytes|pkts|packets|"
    r"flag|flags|duration|len|length|size|load|jit|ttl|window|srv|serror|"
    r"rerror|login|shell|root|compromised|failed|fragment|urgent|hot|"
    r"num_|_num|per_sec|iat|time.?to.?live)",
    _re.IGNORECASE,
)


_IP_VALUE_RE = _re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")


def _values_look_like_ip(series, sample_n=200) -> bool:
    """True if >50% of sampled non-null values match an IPv4 pattern."""
    try:
        vals = series.dropna().astype(str).head(sample_n)
        if len(vals) == 0:
            return False
        return vals.str.match(_IP_VALUE_RE).mean() > 0.5
    except Exception:
        return False


def verify_flags(
    df: pd.DataFrame,
    y: np.ndarray,
    flagged_columns: list[dict],
    seed: int = 42,
) -> list[dict]:
    """
    Run a single-column probe on every column and combine it with the LLM
    category and column-name evidence into a final decision.

    Two kinds of label leakage need different confirmation:
      * derivation leakage (attack_cat, type, traffic_category): the column is
        the label in disguise -> probe F1 is near-perfect -> probe confirms.
      * metadata leakage (level, difficulty, confidence): assigned using label
        knowledge but only correlated -> moderate probe F1 -> the PROBE CANNOT
        confirm it; the column NAME does. We trust a name-corroborated
        label_derived call even at moderate probe F1.

    Identifier guard: a column the LLM calls 'identifier' is only auto-dropped
    when its name actually looks like an identifier OR its value ratio is near
    unique. If the name looks behavioural (count/rate/flag/...), the identifier
    call is overridden to KEEP — this contains the failure mode where a weak
    model labels every unfamiliar feature 'identifier'.

    Decisions:
      DROP_confirmed_leakage      label_derived, probe determines the label
      DROP_label_metadata         label_derived, name-corroborated, moderate probe
      DROP_identifier             identifier, name- or uniqueness-corroborated
      DROP_timestamp              timestamp, name-corroborated
      REJECT_llm_flag             label_derived but neither probe nor name supports it
      OVERRIDE_identifier_to_keep identifier call on a behavioural-looking column
      WARN_separable_or_missed    legitimate but probe determines the label
      KEEP                        legitimate, unremarkable
    """
    results = []
    n_rows = len(df)
    for flag in flagged_columns:
        col = flag["name"]
        if col not in df.columns:
            results.append({**flag, "probe": None, "decision": "column_not_found"})
            continue

        probe = probe_column(df[col], y, seed=seed)
        cat = flag.get("llm_category", "unknown")
        f1 = probe.get("f1")
        name_label = bool(_LABEL_DERIVED_NAME_RE.search(col))
        name_ident = bool(_IDENTIFIER_NAME_RE.search(col))
        name_behav = bool(_BEHAVIOURAL_NAME_RE.search(col))

        uniq_ratio = float(df[col].nunique(dropna=True)) / max(n_rows, 1)
        looks_unique = uniq_ratio > 0.95

        # ---- decisive structural identifier detection --------------------
        # The profiler already inspects values and flags IP-address columns and
        # near-unique identifier columns. These are structural facts, not LLM
        # opinions, so a column carrying them is an identifier regardless of
        # what the LLM said or how unusual its name is (e.g. HIKARI 'originh'/
        # 'responh' are IP host columns whose names match no identifier keyword,
        # and the LLM is inconsistent about them). This runs BEFORE the
        # category branches so it cannot be overridden by them.
        pflags = flag.get("profiler_flags", []) or []
        structural_ip = ("values_look_like_ip_addresses" in pflags
                         or _values_look_like_ip(df[col]))
        structural_id = ("name_suggests_identifier" in pflags
                         and "near_unique_values" in pflags)
        is_numeric_col = pd.api.types.is_numeric_dtype(df[col])
        if (structural_ip or structural_id) and not is_numeric_col:
            results.append({
                **flag, "probe": probe,
                "name_label_signal": name_label,
                "name_identifier_signal": name_ident,
                "name_behavioural_signal": name_behav,
                "unique_ratio": round(uniq_ratio, 6),
                "decision": "DROP_identifier",
            })
            continue

        if cat == "label_derived":
            if probe.get("verdict") == "label_determining":
                decision = "DROP_confirmed_leakage"
            elif name_label:
                # metadata leakage: name corroborates, probe need not be perfect
                decision = "DROP_label_metadata"
            else:
                decision = "REJECT_llm_flag"

        elif cat == "identifier":
            # Strong data-based identifier signals that OVERRIDE the name-based
            # override: if the column's values actually look like IP addresses,
            # or a NON-NUMERIC column is highly unique, the LLM's 'identifier'
            # call is corroborated by the data even when the NAME is unusual
            # (e.g. HIKARI 'responh'/'originh' are IP columns whose names match
            # no identifier keyword). High uniqueness alone is NOT an identifier
            # signal for numeric columns — a continuous measurement (rate, IAT)
            # is naturally near-unique but is a legitimate feature.
            is_numeric_col = pd.api.types.is_numeric_dtype(df[col])
            looks_like_ip = _values_look_like_ip(df[col])
            unique_nonnumeric = looks_unique and not is_numeric_col
            if looks_like_ip or unique_nonnumeric:
                decision = "DROP_identifier"
            elif name_behav:
                # behavioural-named column mislabelled identifier by a weak model
                decision = "OVERRIDE_identifier_to_keep"
            elif name_ident:
                decision = "DROP_identifier"
            else:
                # no corroboration either way: keep, but surface it
                decision = "OVERRIDE_identifier_to_keep"

        elif cat == "timestamp":
            # TTL and duration are not timestamps despite 'time' substrings
            if name_behav and not _re.search(r"(stime|ltime|timestamp|^date|_date)", col, _re.IGNORECASE):
                decision = "OVERRIDE_timestamp_to_keep"
            else:
                decision = "DROP_timestamp"

        elif cat == "legitimate" and name_label and not name_behav:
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
            decision = "KEEP"

        results.append({
            **flag,
            "probe": probe,
            "name_label_signal": name_label,
            "name_identifier_signal": name_ident,
            "name_behavioural_signal": name_behav,
            "unique_ratio": round(uniq_ratio, 6),
            "decision": decision,
        })
    return results


if __name__ == "__main__":
    # ---- self-test: NSL-KDD-style cases the old logic got wrong ---------
    rng = np.random.default_rng(0)
    n = 20_000
    attack = rng.integers(0, 2, n)
    # 'level' = metadata leakage: correlated (~0.75) but not determining
    level = np.clip((attack * rng.integers(10, 22, n)
                     + (1 - attack) * rng.integers(0, 12, n)), 0, 21)
    df = pd.DataFrame({
        "type": np.where(attack == 1, rng.choice(["ddos", "scan"], n), "normal"),
        "level": level,
        "src_bytes": rng.poisson(500, n) + attack * rng.poisson(2000, n),
        "duration": rng.exponential(2.0, n),
        "src_ip": [f"192.168.1.{i % 255}" for i in range(n)],
        "num_failed_logins": rng.integers(0, 3, n),   # behavioural, small model may mis-flag
        "protocol_type": rng.choice(["tcp", "udp"], n),
        "wrong_fragment": rng.integers(0, 2, n),
    })
    flags = [
        {"name": "type", "llm_category": "label_derived"},          # → DROP_confirmed_leakage
        {"name": "level", "llm_category": "label_derived"},         # → DROP_label_metadata (name-corroborated)
        {"name": "src_bytes", "llm_category": "legitimate"},        # → WARN or KEEP
        {"name": "src_ip", "llm_category": "identifier"},           # → DROP_identifier
        {"name": "num_failed_logins", "llm_category": "identifier"},# → OVERRIDE_identifier_to_keep
        {"name": "protocol_type", "llm_category": "legitimate"},    # → KEEP (goes to CAT_COLS upstream)
        {"name": "wrong_fragment", "llm_category": "identifier"},   # → OVERRIDE_identifier_to_keep
    ]
    for r in verify_flags(df, attack, flags):
        p = r["probe"]
        print(f"{r['name']:<18} llm={r['llm_category']:<14} "
              f"mcc={p['mcc'] if p else None:<9} f1={p['f1'] if p else None:<9} "
              f"→ {r['decision']}")

    # ---- the three fixed cases ----------------------------------------
    print("\n--- FIX 2: name evidence proposes even when the LLM says legitimate ---")
    for r in verify_flags(df, attack, [{"name": "level", "llm_category": "legitimate"}]):
        print(f"  level (llm=legitimate) → {r['decision']}   "
              f"(expect DROP_label_metadata)")

    print("\n--- FIX 3: Time_To_Live is not a timestamp ---")
    df2 = df.copy()
    df2["Time_To_Live"] = rng.integers(32, 255, n)
    for r in verify_flags(df2, attack, [{"name": "Time_To_Live",
                                         "llm_category": "timestamp"}]):
        print(f"  Time_To_Live (llm=timestamp) → {r['decision']}   "
              f"(expect OVERRIDE_timestamp_to_keep)")

    print("\n--- FIX 1: a constant predictor at 97% prevalence ---")
    nn = 20_000
    y97 = np.ones(nn, dtype=int)
    y97[: int(nn * 0.0301)] = 0
    const = pd.Series(np.ones(nn))          # one value: predicts the majority
    pr = probe_column(const, y97, seed=0)
    print(f"  constant column, prevalence {y97.mean():.4f}")
    print(f"    MCC {pr['mcc']}  F1 {pr['f1']}  verdict {pr['verdict']}")
    print(f"    (old logic: F1 {pr['f1']} >= {STRONG_T_F1_LEGACY} would have said "
          f"label_determining)")
