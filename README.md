<div align="center">

<img src="docs/assets/banner.svg" alt="XAI-IDS-SIEM — Explainable Intrusion Detection for SIEM" width="100%">

[![CI](https://github.com/Kyjoki/xai-siem-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyjoki/xai-siem-detector/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-planning-lightgrey)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP-8A2BE2)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

**Deep Learning in Cybersecurity · Astana IT University · 2026–2027**

[Overview](#-overview) · [Research question](#-research-question) · [Data](#-data) · [Method](#-method) · [Roadmap](#-roadmap) · [Deliverables](#-deliverables) · [Stack](#-tech-stack) · [Team](#-team)

</div>

---

## 🎯 Overview

**Problem.** A SIEM raises thousands of alerts a day, and the machine-learning models behind
them behave like a black box. A SOC analyst cannot see *why* an event was flagged as an attack,
stops trusting the system and loses time on false positives.

**Solution.** A detection module that not only finds attacks in network traffic with deep
learning but also **explains every decision**, and is tested for how far those explanations
can be trusted when the input is noisy or adversarial.

| | Pillar | What we do |
|:-:|---|---|
| 🔍 | **Detection** | Train and compare MLP, LSTM, Transformer and an autoencoder against classical baselines |
| 🧠 | **Explainability** | SHAP attributions show which traffic features drove each alert |
| 🛡️ | **Robustness** | Measure how detection *and* explanations change under random noise and FGSM / PGD attacks |
| 📊 | **Prototype** | Streamlit dashboard: live event stream, alerts and the explanation behind each one |

## ❓ Research question

> **Which deep-learning model detects network intrusions best, and how stable are its SHAP
> explanations under noisy and adversarial inputs?**

Working hypotheses (to be approved by the instructor in week 2):

- **H1.** Neural models match or beat tree-based baselines on PR-AUC at a fixed alert budget (FPR ≤ 1 %).
- **H2.** Bounded adversarial perturbations change the top-k explaining features far more than random noise of the same magnitude, even when the predicted label does not change.
- **H3.** Adversarial training improves robustness of both predictions and explanations, at a measurable cost on clean data.

## 🗂️ Data

The final choice is agreed with the instructor; the plan below keeps the course dataset as the main one.

| Dataset | Role | Source |
|---|---|---|
| **CIC-IDS2017** | Main intrusion-detection dataset (course track) | [UNB CIC](https://www.unb.ca/cic/datasets/ids-2017.html) |
| **UNSW-NB15** | Second network → cross-dataset / distribution-shift test | [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| NetFlow v2 versions (NF-\*) | Optional: shared feature set for train-on-one, test-on-other | [UQ NIDS datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) |

Course assignments also use [PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
(phishing URLs), [Loghub HDFS_v1](https://github.com/logpai/loghub) (system logs) and
[EMBER](https://github.com/elastic/ember) (malware features).

Raw data is **never committed**: it lives in `data/raw/` (see [data/README.md](data/README.md)).
Only open, anonymised data is used, in line with the course privacy statement.

## 🏗️ Method

```mermaid
flowchart LR
    A[(Flow data<br/>CIC-IDS2017 ·<br/>UNSW-NB15)] --> B[Leakage-free<br/>train / val / test]
    B --> C[Baselines<br/>LogReg · RF · GBM]
    B --> D{Neural models<br/>MLP · LSTM ·<br/>Transformer · AE}
    C --> E[Metrics on test<br/>threshold fixed on val]
    D --> E
    D --> F[SHAP<br/>explanations]
    G[Noise · FGSM · PGD] -.attack.-> D
    G -.stability.-> F
    H[Adversarial<br/>training] -.mitigation.-> D
    E --> I[📊 SOC dashboard<br/>alerts + explanations]
    F --> I
```

### Pipeline step by step

| # | Step | Details |
|:-:|---|---|
| 1 | **Data preparation** | Clean `inf`/NaN, drop identifiers (IPs, ports, timestamps) that let a model memorise the capture, report class imbalance and duplicates |
| 2 | **Splitting** | Train / validation / test fixed *before* any fitting; scalers and vocabularies fit on train only; duplicate rows across splits checked; time- or host-based split where possible |
| 3 | **Baselines** | Logistic regression, random forest, gradient boosting on the same splits |
| 4 | **Neural models** | MLP, LSTM over flow windows, compact Transformer, autoencoder trained on benign traffic only |
| 5 | **Evaluation** | PR-AUC, F1, precision, recall, FPR, training time and inference latency; every result over **≥ 3 seeds** (mean ± std) |
| 6 | **Thresholds & calibration** | Operating threshold picked on validation (max-F1 and FPR ≤ 1 % alert budget); temperature scaling and ECE |
| 7 | **Explainability** | SHAP per alert with a fixed benign background; global feature importance per model |
| 8 | **Robustness** | Threat model: evasion attacker shifting attacker-controllable features within an L∞ budget ε; Gaussian noise vs FGSM / PGD at equal ε |
| 9 | **Explanation stability** | Top-k Jaccard and Spearman rank correlation between clean and perturbed SHAP vectors |
| 10 | **Mitigation** | Adversarial training; report gain in robustness *and* cost on clean data |
| 11 | **Ablation & shift** | Ablate one design choice; train on CIC-IDS2017, test on UNSW-NB15 |
| 12 | **Prototype** | Inference + drift monitoring (PSI / KS) behind a Streamlit dashboard; model card |

### Models

| Model | Input | Why it is here |
|---|---|---|
| Logistic regression / RF / GBM | flow features | Classical baselines required by the course |
| **MLP** | flow features | Strong, simple neural baseline (week 2) |
| **LSTM** | windows of consecutive flows | Captures temporal patterns of an attack (week 4) |
| **Transformer** | windows of consecutive flows | Attention-based comparison point (week 6) |
| **Autoencoder** | flow features, benign only | Unsupervised anomaly detection; finds unseen attacks (week 5) |

## 🗺️ Roadmap

| Week | Course milestone | Project work | Status |
|:-:|---|---|:-:|
| 1 | Course start, track selection | Repository, CI, dataset choice | ✅ / ⏳ |
| 2 | **Assignment 1** — MLP for intrusion detection | Topic and hypotheses approved | ⏳ |
| 3 | — | Dataset card, related-work matrix (6–10 papers) | ⬜ |
| 4 | **Assignment 2** — CNN & LSTM/GRU | Baseline notebook, fixed evaluation protocol | ⬜ |
| 5 | **Midterm** — project milestone 1 | Research question, related work, data, baselines | ⬜ |
| 6 | — | LSTM and Transformer on flows | ⬜ |
| 7 | **Assignment 3** — AE, Transformer, explainability | SHAP, calibration, thresholds | ⬜ |
| 8 | — | Threat model, FGSM / PGD, explanation stability | ⬜ |
| 9 | **Assignment 4** — robustness & deployment | Adversarial training, dashboard, model card | ⬜ |
| 10 | **Endterm** — project milestone 2 | 3-seed results, ablation, shift test, draft paper | ⬜ |
| — | **Final defence** | Paper, model card, slides, live demo | ⬜ |

✅ done · ⏳ in progress · ⬜ planned

## 📦 Deliverables

- [ ] Reproducible repository: one command per experiment, fixed seeds, pinned dependencies
- [ ] Comparative analysis of neural models vs classical baselines
- [ ] Robustness and explanation-stability study with one mitigation
- [ ] Streamlit prototype for SOC analysts
- [ ] Model card and dataset card
- [ ] Paper-style report (6–10 pages) and 6–8 slides
- [ ] Individual contribution statements

## 🧰 Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch |
| Classical ML & metrics | scikit-learn, NumPy, pandas, SciPy |
| Explainability | SHAP |
| Visualisation | matplotlib, Plotly |
| Experiments | Jupyter notebooks + reusable package in `src/` |
| Prototype | Streamlit |
| Quality | pytest, Ruff, pre-commit, GitHub Actions |

## 📁 Repository structure

```
src/xai_ids/      reusable package: data, models, training, metrics, XAI, robustness
assignments/      course assignments A1–A4 (planned)
project/          research project experiments (planned)
app/              Streamlit dashboard (planned)
notebooks/        exploratory notebooks
data/             datasets — not in git, see data/README.md
reports/          results, figures, model card, paper, slides
docs/             templates and assets
tests/            unit tests
```

## 🚀 Getting started

```bash
git clone https://github.com/Kyjoki/xai-siem-detector.git
cd xai-siem-detector
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ml,app]"
pytest
```

Workflow: push a branch → CI runs lint and tests → a green branch is merged into `main`
automatically. Details in [CONTRIBUTING.md](CONTRIBUTING.md).

## 👥 Team

Group **CS-2409**

| | Member |
|:-:|---|
| 👤 | Kaiyrzhan Rauan |
| 👤 | Tsoy Maksim |

## 📚 Key references

- I. Goodfellow, Y. Bengio, A. Courville — *Deep Learning*, 2016
- S. Raschka, Y. Liu, V. Mirjalili — *Machine Learning with PyTorch and Scikit-Learn*, 2022
- NIST AI 100-2 E2025 — *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations*, 2025
- S. Lundberg, S.-I. Lee — *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS 2017
- I. Goodfellow, J. Shlens, C. Szegedy — *Explaining and Harnessing Adversarial Examples* (FGSM), ICLR 2015
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani — *Toward Generating a New Intrusion Detection Dataset* (CIC-IDS2017), ICISSP 2018
- N. Moustafa, J. Slay — *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS 2015
