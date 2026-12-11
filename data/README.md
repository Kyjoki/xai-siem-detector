# Data

The dataset is **not stored in git**. Download it from the official source and place the
files in `data/raw/unsw-nb15/`.

| Dataset | Source |
|---|---|
| UNSW-NB15 | [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |

Two forms of the data are published:

- the prepared training and testing sets, enough for per-flow models;
- the full CSV files with timestamps, needed to build windows of consecutive flows.

## Layout

- `data/raw/` — original files, never modified
- `data/processed/` — output of preprocessing scripts

Only open, anonymised data is used. Do not add confidential or operational data.
