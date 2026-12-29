# IDS-ReComm

A knowledge-driven recommendation engine for intrusion-detection
dataset–model–feature selection, and an LLM-augmented dataset audit agent that
extends its knowledge base.

This repository holds the **integrity study**: a knowledge base of 1,368 runs
across eight benchmarks, the audit agent that located the findings, and the
recommendation engine measured against it.

Two related papers by the same authors have their own repositories.

| Paper | Repository |
|---|---|
| Sanober & Mir, *A Comprehensive Evaluation of IDS Datasets and Models with a Derived Framework for Informed Dataset Selection: IDS-ReComm*, Advances in Computing and Engineering 6(2):288–307, 2026. [doi:10.21622/ACE.2026.06.2.2333](https://doi.org/10.21622/ACE.2026.06.2.2333) | [ids-recomm-evaluation](https://github.com/ifrahnaqash/ids-recomm-evaluation) |
| The integrity study described below | this repository |
| Sanober & Mir, *What actually inflates intrusion-detection benchmark scores: shipped columns and published partitions, not duplicate records* (under submission) | separate repository — see that paper |

The third paper characterises HIKARI-2021's index-column leakage causally and
measures the CSE-CIC-IDS2018 capture-schedule leak. This repository records
both as observations only; the mechanisms are established there.

The two studies use different grids and are not comparable run for run. The
earlier one covers four datasets, ten models, six configurations and five seeds,
1,500 runs in total, and reports PR-AUC among its metrics. This one covers eight
datasets, ten models, six configurations and three seeds, 1,368 runs, and adopts
MCC as its primary metric for the reason set out in the paper.

---

## What the paper reports

A knowledge base of **1,368 runs over 456 configurations** (450 rankable after
a validity gate), spanning **eight benchmarks**, **ten model families**, three
feature regimes, two balancing strategies and three seeds per configuration.

Five findings come out of it:

1. **A benchmark's attainable ceiling is computable from label contradictions
   alone**, before any model is fitted. HIKARI-2021 is bounded at 0.9382
   accuracy and 0.6981 MCC because 34,246 of its 484,674 distinct feature
   vectors carry more than one label; the best of 180 configurations reaches
   76.0% of that maximum. Two benchmarks have no contradictory rows and are
   unbounded.
2. **One duplicate pair reported in the literature does not reproduce, and the
   reason is an off-by-one.** On CIC-IDS2017, `Average Packet Size` and
   `Packet Length Mean` differ on 2,473,618 rows (87.4%), and on every one of
   them the ratio is (n+1)/n for the flow's packet count. `Packet Length Mean`
   divides by one packet too many: a 33% error at two packets.
3. **A duplicate rate needs four specifications to be reproducible** — column
   set, partition, counting convention, dtype unification. Hashing UNSW-NB15's
   released 45 columns gives 0.0000; hashing its 42 modelled columns gives
   0.3976.
4. **Two integrity findings for which no prior report was found.** 610 rows of
   NSL-KDD's official test file appear verbatim in its training file, and
   CICIoT2023 is 23.78% duplicated within shards but 51.04% across the full
   release — a gap no per-shard sampling scheme can see.
5. **The instrument is measured, not assumed.** The audit agent recovers all 23
   leakage columns in a frozen pre-agent manual audit plus one the audit
   missed, and an LLM-off arm reproduces its output byte-identically on all
   eight benchmarks, so the deterministic layer accounts for its performance in
   full.

Two further results are reported as properties of the apparatus: apparent
PR-AUC saturation is a prevalence artefact (Bot-IoT's 162 runs span 0.0001
under PR-AUC and 0.4590 under MCC), and the recommender does not beat a fixed
rule (0.0197 against 0.0089 mean leave-one-dataset-out regret, oracle donor
0.0038).

---

## Layout

```
IDS-ReComm/
├── audit_agent/              Four-stage dataset audit agent
│   ├── profiler_core.py        Stage 1  deterministic schema profiler
│   ├── llm_auditor_core.py     Stage 2  LLM semantic auditor (Ollama)
│   ├── verifier_core.py        Stage 3  empirical verifier  [MCC probe]
│   ├── run_audit_batch.py      batch driver: --llm-off, --holdout
│   ├── prompt_variants.py      primed / de-primed prompts for the control
│   ├── dataset_audit_agent.ipynb
│   ├── patches/                the applied patches, kept as provenance
│   └── evaluation/
│       ├── ground_truth_configs.json   frozen pre-agent manual audit
│       ├── evaluate_agent_v2.py        scoring against that ground truth
│       ├── diff_audit_configs.py       compares two audit runs
│       ├── confirm_duplicates.py       Stage 4 full-data confirmation
│       └── provenance/                 record of one ground-truth edit
├── knowledge_base/           Building the 1,368-run knowledge base
│   ├── runner.py, build_kb.py, config.py
│   ├── exclusion_ledger.csv    the 24 excluded configurations and why
│   ├── dataset_properties.csv  the measured properties Stage A scores
│   └── pipeline_keep.json
├── recommendation_engine/    Two-stage recommender
│   ├── recommend.py            Stage A suitability, Stage B ranking
│   ├── goal_profiles.json      G1–G6, G2c, G3c, G4c
│   ├── sensitivity.py          Dirichlet weight perturbation
│   └── IDS-ReComm.ipynb
├── analysis/                 Every measurement reported in the paper
│   ├── hikari_label_ceiling.py            Section 5.1
│   ├── ciciot2023_full_duplicate_rate.py  Section 5.2
│   ├── measure_duplicate_rates_final.py   Section 5.2
│   ├── mc2_saturation.py                  Section 5.5
│   ├── lodo.py, lodo_robustness.py        Section 5.6
│   ├── dup_convention_check.py            counting conventions
│   ├── dtype_consistency_check.py         dtype unification
│   └── cic2017_*.py                       CICFlowMeter checks
├── experiments/              Per-dataset experiment notebooks (8)
├── figures/                  The three manuscript figures, numbered as they render
└── sample_audit_outputs/     Real agent outputs referenced in the paper
```

---

## Reproducing the results

### Audit agent

```bash
pip install -r requirements.txt
ollama pull qwen2.5:14b          # https://ollama.com
python audit_agent/run_audit_batch.py --dataset NSL-KDD
```

`--llm-off` removes the language-model stage and runs the deterministic path
alone; `--holdout` re-profiles on a stratified 80% partition. Score a run
against the frozen manual audit with:

```bash
python audit_agent/evaluation/evaluate_agent_v2.py \
    --ground_truth audit_agent/evaluation/ground_truth_configs.json \
    --verified_dir <your_verified_configs>
```

### The probe metric

Stage 3 scores its single-column probe with **MCC**, treating a column as
label-determining above 0.95 and suspicious above 0.70. It does not use $F_1$.
On a majority-attack benchmark a constant predictor attains
$F_1 = 2\pi/(\pi+1)$, which is 0.9847 at CICIoT2023's prevalence and 0.9999 at
Bot-IoT's, so an $F_1$ threshold near unity certifies every column. MCC is zero
for a constant predictor at every prevalence. The superseded $F_1$ thresholds
are retained in the source as `STRONG_T_F1_LEGACY` / `WEAK_T_F1_LEGACY` for
reference only.

`verifier_core.py` has a self-test that exercises this and the other two
corrections:

```bash
python audit_agent/verifier_core.py
```

### Recommendation engine

```bash
python recommendation_engine/recommend.py --goal G5 --top 5
python analysis/lodo.py --goal G5
```

Both read `knowledge_base/kb_configs.csv`. See **RELEASE_NOTES.md** for known
issues and for data files not yet in this repository.

### Attainable ceilings

`analysis/hikari_label_ceiling.py` computes the bound of Section 5.1 for
HIKARI-2021. The same procedure applies to any benchmark: group rows by the
modelled feature vector with the label excluded, sum the group size minus the
largest per-label count over contradicted groups, and divide by the row count.
Bot-IoT and ToN-IoT have no contradicted groups and are unbounded.

---

## Design principle: the model proposes, the verifier disposes

No configuration change is accepted on the language model's classification
alone. Every leakage claim is corroborated either empirically, by a
single-column predictive-power probe, or structurally, by a deterministic
profiler signal such as a column's values matching an IPv4 pattern. The
verifier can override the model's stated category when the evidence disagrees.

Measured consequence: with the language-model stage removed entirely, the
pipeline produces byte-identical configurations on all eight benchmarks. The
verification layer accounts for the agent's measured performance in full.

---

## Citation

Cite the published conceptual paper:

```bibtex
@article{sanober2026idsrecomm,
  author  = {Sanober, Ifrah and Mir, Roohie Naaz},
  title   = {A Comprehensive Evaluation of {IDS} Datasets and Models with a
             Derived Framework for Informed Dataset Selection: {IDS-ReComm}},
  journal = {Advances in Computing and Engineering},
  volume  = {6},
  number  = {2},
  pages   = {288--307},
  year    = {2026},
  doi     = {10.21622/ACE.2026.06.2.2333}
}
```

See [`CITATION.cff`](CITATION.cff).

## Licence

MIT — see [`LICENSE`](LICENSE).

## Contact

Ifrah Sanober, Department of Computer Science and Engineering,
National Institute of Technology Srinagar — ifrah_2022phacse007@nitsri.ac.in
