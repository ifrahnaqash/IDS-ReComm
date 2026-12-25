# Release notes

Nothing is outstanding. Every file named in the manuscript's Data Availability
statement is in this tree and verified against its source by md5. This file
records what was fixed between the first upload and the submitted state, because
some of it bears on how the released artefacts should be read.

## Inputs

**`knowledge_base/dataset_properties.csv` carries the rates the analysis used.**
An earlier copy held the Table 4 grid rates for NSL-KDD, UNSW-NB15 and Bot-IoT
and the pre-dtype-unification figure for CICIoT2023. All eight duplicate rates
now match Table 1 of the manuscript, and the `cleanliness` column reproduces
`analysis/stage_a_dataset_suitability.csv` exactly.

**Pinned environment.** `requirements-lock.txt` (the HPC experiment environment)
and `requirements-lock-audit.txt` (the Ollama machine) sit alongside the floors
in `requirements.txt`.

**Provenance.** `audit_agent/audit_runs/provenance.json` covers all eight
datasets: `model qwen2.5:14b`, `model_digest 7cdf5a0187d5`, `ollama_version
0.40.13`, and a `system_prompt_sha256` per run.

## Code

**Case-insensitive glob.** `profiler_core.py` and `confirm_duplicates.py` each
concatenated `*.csv` and `*.CSV` globs. On Windows both patterns match the same
files, so every file was listed twice: row counts doubled and unique-value
ratios halved. Both now wrap the pair in `set()`, which collapses the duplicates
on a case-insensitive filesystem and keeps genuinely distinct names on a
case-sensitive one. Linux results, including every figure in the manuscript,
were never affected.

**Import paths.** `lodo.py`, `lodo_robustness.py` and `oracle_donor.py` added
only their own directory to `sys.path` while importing `recommend` from
`../recommendation_engine`, so none of the three ran from the repository as laid
out. All three now add both directories.

**Run count.** `lodo.py` printed a hardcoded "960 runs" against an earlier grid.
It is now derived from the knowledge base and reports 1,368.

**Ground-truth key.** `evaluate_agent_v2.py` accepts both `per_dataset` and
`datasets` as the ground truth's dataset map, so the released file runs as
shipped.

**Redundancy count.** `provenance/update_gt_cicids.py` listed seven
`CONFIRMED_REDUNDANCY` entries against the six in `ground_truth_configs.json`.
The extra entry, ` Subflow Fwd Bytes`, is rejected on full data: one row differs
by a genuine ~30000 value rather than by float precision. ` ECE Flag Count` is
rejected the same way, on three rows differing 1 against 0. The list is
corrected to six, so running the script reproduces the committed JSON instead of
overwriting it.

## Artefacts

**Notebooks.** Cell ids generated from markdown headings contained `#` and `.`,
which nbformat 4.5 forbids, so seven of the eight failed schema validation and
GitHub refused to render them. The ids are sanitised and all eight validate.
Outputs are stripped from all eight; the committed results are the CSVs under
`analysis/` and `knowledge_base/`.

**Sample audit outputs.** `sample_audit_outputs/` holds verified configurations
for all eight datasets, regenerated from the corrected verifier, so Table 7 can
be checked row by row without running Ollama. CICIoT2023 returns no leakage
column, matching the table.

**Results tables.** `analysis/` holds `lodo_robustness.csv`,
`mc2_discriminative_capacity.csv`, `mc4_weight_sensitivity.csv` and
`stage_a_dataset_suitability.csv`, each backing a table in the paper.
`analysis/README.md` maps the scenario names and states where the per-run and
configuration-mean measurements differ.

**ACE citation.** `CITATION.cff` and the README carry the published citation:
*A Comprehensive Evaluation of IDS Datasets and Models with a Derived Framework
for Informed Dataset Selection: IDS-ReComm*, Advances in Computing and
Engineering 6(2):288-307, 2026, doi 10.21622/ACE.2026.06.2.2333.

## Never upload

`data_paths.json` from either machine. It holds local dataset paths and is of no
use to a reader. A blanked template belongs here instead.
