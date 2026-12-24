# Assignment 2: Operation Night Shift

Two detectors for a SOC: a character-level CNN that flags phishing URLs (PhiUSIIL) and a GRU that
flags anomalous HDFS log sequences (Loghub). In all code **1 = phishing / anomaly**.

## Results on the test split

| Detector | PR-AUC | F1 | Recall | FPR |
|---|---:|---:|---:|---:|
| URLs: TF-IDF + logistic regression | 0.9995 | 0.998 | 0.996 | 0.04% |
| URLs: CNN (23,073 parameters) | 0.9994 | 0.998 | 0.997 | 0.06% |
| Logs: event counts + logistic regression | 0.951 | 0.979 | 0.997 | 0.12% |
| Logs: GRU (16,305 parameters) | 0.998 | 0.986 | 0.979 | 0.02% |

**The URL scores are not what they seem.** Every legitimate URL in PhiUSIIL is
`https://www.<domain>` without a path, and the CNN learned that format. On validation, phishing URLs
rewritten in this format are caught in 30% of cases instead of 99.6%, and every legitimate URL is
flagged as soon as it gets a trailing slash. Do not use the CNN to block mail.

**The GRU does not notice unknown events.** A made-up event ID inserted into normal validation blocks
raised an alert in only 5.5% of cases, so new event types need a separate check.

## Layout

```
src/data.py       loading, split by domain / block, vocabulary, padding
src/metrics.py    threshold from validation (maximum F1), metrics, alerts per 10,000
src/models.py     CharCNN, LogGRU and the training loop with early stopping
predict.py        scores a CSV with a column `url` or `events`
notebooks/        01 to 05, executed, one per task
redteam/          redteam_urls.csv and its scored output
results/          tables, figures and screenshots of the notebook cells
models/           checkpoints, baselines, thresholds (in the hand-in zip, not in git)
tests/            unit tests, no dataset needed
report/           report (Word and PDF) and slides
```

## Run

From this folder, Python 3.13 (the version we used). Put the datasets in place first, see [data/README.md](data/README.md).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p models
python -m pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/01_urls_baseline.ipynb
```

Run the other notebooks the same way, in this order: `02_char_cnn`, `03_redteam`, `04_hdfs_rnn`,
`05_handover`. Each takes one to two minutes on a laptop CPU (Apple M3 Pro). 02 needs the baseline
saved by 01, 03 needs the CNN from 02, 05 needs both models.

Score new data:

```bash
python predict.py redteam/redteam_urls.csv scored.csv
```

`url` takes full URLs with the scheme; `events` takes event IDs such as `E5 E22 E5 E11 E9`.

## Authors

Tsoy Maksim and Kaiyrzhan Rauan, CS-2409. Instructor: Beibarys Tulenov.

Datasets: A. Prasad, S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL
detection framework", Computers & Security, 2024. J. Zhu et al., "Loghub: A Large Collection of
System Log Datasets for AI-driven Log Analytics", ISSRE 2023.
