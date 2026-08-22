# IDS-ReComm

**Repository:** https://github.com/ifrahnaqash/IDS-ReComm

**A self-extending, LLM-augmented knowledge-driven recommendation framework for Intrusion Detection System dataset–model–feature configuration.**

This repository accompanies the paper *"IDS-ReComm: A Self-Extending, LLM-Augmented Knowledge-Driven Recommendation Framework for Intrusion Detection System Dataset–Model–Feature Configuration"* (Sanober & Mir, under review). It contains:

1. **A recommendation engine** that selects dataset–model–feature configurations from an empirical knowledge base of 480 evaluated configurations spanning eight benchmark IDS datasets and ten machine-learning/deep-learning models, scored against six deployment-oriented goal profiles.
2. **A four-stage, LLM-augmented dataset audit agent** that makes the knowledge base self-extending: it audits a new, previously unseen dataset for label leakage, identifier columns, and feature redundancy with no manual analysis, using a locally-hosted LLM (Qwen2.5-14B via [Ollama](https://ollama.com)) under a "propose-then-verify" design in which no LLM classification affects the final configuration without independent empirical or structural corroboration.

---

## Repository structure

```
IDS-ReComm/
├── audit_agent/                 # The self-extending dataset audit agent
│   ├── profiler_core.py         # Stage 1: deterministic schema profiler
│   ├── llm_auditor_core.py      # Stage 2: LLM semantic auditor (Ollama)
│   ├── verifier_core.py         # Stage 3: empirical verifier
│   ├── dataset_audit_agent.ipynb  # End-to-end orchestration notebook
│   ├── evaluation/
│   │   ├── ground_truth_configs.json  # Frozen manual leakage audit (7 datasets)
│   │   ├── confirm_duplicates.py      # Stage 4: full-data duplicate confirmation
│   │   └── evaluate_agent.py          # Scores agent output against ground truth
│   └── README.md                # Version history (v4–v12) and design notes
├── recommendation_engine/
│   └── IDS-ReComm.ipynb         # Knowledge base builder + recommendation engine
├── experiments/                 # per-dataset experiment notebook
│   └── 01_NSL_KDD_experiments.ipynb   
│   ├── 02_UNSW_NB15_experiments.ipynb
│   ├── 03_CIC_IDS2017_experiments.ipynb
│   ├── 04_HIKARI_2021_experiments.ipynb
│   ├── 05_CSE_CIC_IDS2018_experiments.ipynb
│   ├── 06_TON_IOT_experiments.ipynb
│   ├── 07_BOT_IOT_experiments.ipynb
│   ├── 08_CICIoT2023_experiments.ipynb   
├── sample_audit_outputs/        # Real audit-agent outputs referenced in the paper
├── figures/                     # Vector figures (PDF) used in the manuscript
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Quickstart

### Recommendation engine
Open `recommendation_engine/IDS-ReComm.ipynb`. It expects a knowledge-base CSV (`ids_recomm_kb.csv`) built by running the per-dataset experiment notebooks in `experiments/` (one shown here as an example; the full set covers all eight datasets described in the paper). Configure a goal profile (G1–G6), optional deployment-context filter, and run the notebook to get Top-N recommendations.

### Audit agent
```bash
pip install -r requirements.txt
# Install Ollama (https://ollama.com) and pull the model:
ollama pull qwen2.5:14b
```
Open `audit_agent/dataset_audit_agent.ipynb`, set `DATA_PATH` to your dataset (a single CSV, a directory of CSVs, or a glob pattern), and run all cells. Set `MOCK_LLM = True` to test the deterministic stages without Ollama. Outputs land in `audit_outputs/`: a schema profile, a verified configuration (`DROP_COLS`/`CAT_COLS`), and a markdown audit report with per-column rationale.

To evaluate the agent against the frozen manual ground truth:
```bash
python audit_agent/evaluation/confirm_duplicates.py --config_dir <your_verified_configs> --data_map data_paths.json
python audit_agent/evaluation/evaluate_agent.py --ground_truth audit_agent/evaluation/ground_truth_configs.json --verified_dir <your_verified_configs>
```

---

## Design principle: "the LLM proposes, the empirical verifier disposes"

No configuration change is accepted on the LLM's classification alone. Every leakage claim is confirmed either empirically (a single-column predictive-power probe) or structurally (a deterministic signal the schema profiler has already computed, e.g. a column's values matching an IPv4 pattern), and the verifier can override the LLM's stated category when the evidence disagrees. See `audit_agent/README.md` for the full version history and the specific failure modes (and their fixes) that motivated this design.

---

## Citation

If you use this code or the accompanying knowledge base, please cite:

```bibtex
@article{sanober2026idsrecomm,
  author  = {Sanober, Ifrah and Mir, Roohie Naaz},
  title   = {IDS-ReComm: A Self-Extending, LLM-Augmented Knowledge-Driven
             Recommendation Framework for Intrusion Detection System
             Dataset--Model--Feature Configuration},
  year    = {2026},
  note    = {Manuscript under review}
}
```

See also [`CITATION.cff`](CITATION.cff).

---

## License

MIT License — see [`LICENSE`](LICENSE).

## Contact

Ifrah Sanober — ifrah_2022phacse007@nitsri.ac.in
Department of Computer Science and Engineering, National Institute of Technology Srinagar
