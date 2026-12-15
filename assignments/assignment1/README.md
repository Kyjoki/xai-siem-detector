# Assignment 1: Intrusion Detection on CIC-IDS2017

Binary detection of attacks in network flows (BENIGN vs ATTACK) on CIC-IDS2017. We compare a
PyTorch MLP with Logistic Regression and gradient boosting on the same leakage-free splits.

| Part | Content | Status |
|---|---|---|
| A | Data audit, leakage audit, chronological 70/15/15 split, train-only preprocessing | done |
| B | Classical baselines: Logistic Regression and gradient boosting, tuned on validation | done |
| C | PyTorch residual MLP, imbalance loss, tuning, threshold, ablation | done |
| D | Three seeds, test split, unseen DDoS shift test, error analysis | done |

## Part A in numbers

| | |
|---|---|
| Flows after removing 288,602 empty rows | 2,830,743 (15 classes, 80.3% BENIGN) |
| NaN / +Inf values | 1,358 / 4,376 |
| Duplicates removed (identifiers ignored) | 785,426 |
| Features kept | 62 of 85 columns |
| Train / validation / test | 70.4% / 14.9% / 14.7%, cut by whole minutes in time order |
| Held-out shift slice | the whole Friday afternoon DDoS capture |
| Shared minutes or model inputs between any two splits | 0 |

Details, equations and screenshots: [report/DLC_Assignment1_Report_CS-2409_Tsoy_Kaiyrzhan.docx](report/DLC_Assignment1_Report_CS-2409_Tsoy_Kaiyrzhan.docx).

## Layout

```
src/data.py            loading, timestamps, leak-free split, train-only preprocessing
src/features.py        plain-language meaning of every CICFlowMeter column
src/metrics.py         PR-AUC, precision, recall, F1, FPR and the validation threshold rule
src/mlp.py             residual MLP, weighted BCE and focal loss, training with early stopping
scripts/part_a.py      prints each Part A step in the terminal (used for the screenshots)
scripts/part_b.py     tunes and compares the two baselines, one step at a time
scripts/part_c.py      trains and tunes the MLP, threshold and ablation, one step at a time
scripts/part_d.py      test, shift and error analysis, one step at a time
scripts/check_data.py  checks that the dataset files are the expected ones
tests/                 unit tests for the split, preprocessing and feature descriptions
results/part_a/        class distribution, feature decisions, split closeness, screenshots
results/part_b/        tuning tables of both baselines and screenshots
results/part_c/        MLP tuning, training history, operating points, ablation and figures
results/part_d/        test and shift tables, confusion matrices, per-class recall
report/                the final report (Word)
data/                  where the dataset goes (not in git, see data/README.md)
```

## Run

From this folder (`assignments/assignment1`), with Python 3.12:

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_data.py       # after downloading the data, see data/README.md
pytest
python scripts/part_a.py 1         # then 2, 3, 4, 6 (step 4 before 5 and 6)
python scripts/part_b.py 1         # then 2, 3, 4 (needs data/processed from the notebook)
python scripts/part_c.py 1         # then 2, 3, 4, 5, 6 (step 3 before 4, 4 before 5; needs a GPU or patience)
python scripts/part_d.py 1         # then 2 to 7 (step 1 shows the saved seeds, --retrain trains again)
```

## Authors

Tsoy Maksim and Kaiyrzhan Rauan, CS-2409. Instructor: Beibarys Tulenov.

Dataset: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion
Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
Generative AI (Claude, Anthropic) was used while writing the code and the report; see the report.
