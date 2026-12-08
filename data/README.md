# Data

Datasets are **not stored in git**. Download them from the official sources and place the
files in `data/raw/`. Use the versions provided by the instructor when they are available,
so splits match what is expected at assessment.

| Dataset | Used for | Source | Put files in |
|---|---|---|---|
| CIC-IDS2017 | Intrusion detection (main project dataset, A1) | [UNB CIC](https://www.unb.ca/cic/datasets/ids-2017.html) | `data/raw/cicids2017/` |
| UNSW-NB15 | Cross-dataset / distribution-shift test | [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | `data/raw/unsw-nb15/` |
| PhiUSIIL | Phishing URL classification (A2, A3) | [UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) | `data/raw/phiusiil/` |
| Loghub HDFS_v1 | Log anomaly detection (A2) | [Loghub](https://github.com/logpai/loghub) | `data/raw/hdfs_v1/` |
| EMBER | Static malware features (optional) | [EMBER](https://github.com/elastic/ember) | `data/raw/ember/` |

## Layout

- `data/raw/` — original files, never modified
- `data/processed/` — output of preprocessing scripts

Only open, anonymised data is used. Do not add confidential or operational data.
