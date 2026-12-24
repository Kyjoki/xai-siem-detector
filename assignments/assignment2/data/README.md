# Data

The datasets are **not stored in git** and not part of the hand-in. Download both and place them here:

```
data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
data/raw/HDFS_v1/preprocessed/Event_traces.csv
data/raw/HDFS_v1/preprocessed/anomaly_label.csv
data/raw/HDFS_v1/preprocessed/HDFS.log_templates.csv
```

| Dataset | Source | Note |
|---|---|---|
| PhiUSIIL Phishing URL | https://archive.ics.uci.edu/dataset/967 | the file uses 1 = legitimate; `load_urls()` inverts it |
| Loghub HDFS_v1 | https://zenodo.org/records/8196385, `HDFS_v1.zip` (187 MB) | only the `preprocessed` folder is needed, not the 1.6 GB `HDFS.log` |

The URLs are data: never open, visit or resolve them.
