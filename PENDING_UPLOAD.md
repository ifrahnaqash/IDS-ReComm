# Pending

Every file named in the manuscript's Data Availability statement is now in this
tree and verified against its source by md5. What remains is not file copying.

## 1. Pinned environment

Section 3.3 promises exact versions. `requirements.txt` carries floors
(`pandas>=2.0`), which pin nothing.

```bash
pip freeze > requirements-lock.txt          # HPC, the experiment environment
pip freeze > requirements-lock-audit.txt    # the Ollama machine
```

Commit both and label which is which.

## 2. Regenerate the provenance file

`audit_agent/audit_runs/provenance.json` covers **one** dataset: a Bot-IoT
de-primed run from 2026-11-18. Section 5.3 says every row of Table 7 comes from
a run recorded in the released provenance file, so it needs all eight, or the
sentence needs softening. Its content is otherwise correct: `model
qwen2.5:14b`, `model_digest 7cdf5a0187d5`, `ollama_version 0.40.13`, plus a
`system_prompt_sha256` per run.

## 3. Resolve the redundancy count: 7 against 6

`audit_agent/evaluation/provenance/update_gt_cicids.py` lists **7** confirmed
CIC-IDS2017 redundancy columns. `ground_truth_configs.json` has **6**, and the
manuscript reports 6 confirmed of 8 proposed at precision 0.750. The extra entry
is ` Subflow Fwd Bytes`. Running that script would overwrite the JSON and break
agreement with the reported precision.

## 4. Two notebooks have no stored outputs

`03_CIC_IDS2017_experiments.ipynb` and `05_CSE_CIC_IDS2018_experiments.ipynb`
have 21 cells and no outputs; the other six carry 12 apiece. Re-run and commit
with outputs, or strip outputs from all eight and say so in the README.

## 5. Optional: the remaining results tables

Each backs a table in the paper and costs nothing to add, from `experiments/`
on the HPC: `lodo_robustness.csv` (Table S3), `mc2_discriminative_capacity.csv`
(Table 4), `mc4_weight_sensitivity.csv` (Section 5.2 weight sensitivity),
`stage_a_dataset_suitability.csv` (Table 5).

## 6. Optional: the other six sample audit outputs

`sample_audit_outputs/` carries verified configs for Bot-IoT and CICIoT2023
only. The other six, from the de-primed arm, would let a reader check Table 7
row by row without running Ollama.

## 7. Check the ACE entry in the manuscript's refs.bib

`CITATION.cff` and the README now carry the full citation, taken from the
`ids-recomm-evaluation` repository: *A Comprehensive Evaluation of IDS Datasets
and Models with a Derived Framework for Informed Dataset Selection: IDS-ReComm*,
Advances in Computing and Engineering 6(2):288-307, 2026,
doi 10.21622/ACE.2026.06.2.2333.

Check that the `sanober2026conceptual` entry in the manuscript's `refs.bib`
carries the same title, volume, issue and pages, and that it has the DOI.

## 8. The two Zenodo DOIs in ids-recomm-evaluation disagree

That repository's README cites the predictions archive twice with different
record IDs: the badge says `10.5281/zenodo.2248540` and the Data archive section
says `10.5281/zenodo.22485401`. One digit apart; they cannot both resolve. Fix it
there, since the ACE paper points readers at it.

## Never upload

`data_paths.json` from either machine. It holds local dataset paths and is not
useful to a reader. A blanked template belongs here instead.
