"""Loading, leakage-free splits and integer encoding for both cases."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
URL_FILE = ROOT / "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"
HDFS_DIR = ROOT / "data/raw/HDFS_v1/preprocessed"
SEED = 42
PAD, UNKNOWN = 0, 1  # reserved indices, real characters and events start at 2


# ---------- Case 1: URLs ----------


def load_urls(path: Path = URL_FILE) -> pd.DataFrame:
    """URL, Domain and y. The file uses 1 = legitimate, so we invert it: y = 1 is phishing."""
    table = pd.read_csv(path, usecols=["URL", "Domain", "label"])
    table["y"] = 1 - table["label"]
    return table[["URL", "Domain", "y"]]


def split_urls(table: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """70/15/15 split in which every domain belongs to exactly one part."""
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train, rest = next(first.split(table, groups=table["Domain"]))
    rest = table.iloc[rest]
    # Cut the remaining 30% into two equal halves, again by domain.
    second = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed)
    val, test = next(second.split(rest, groups=rest["Domain"]))
    return {"train": table.iloc[train], "val": rest.iloc[val], "test": rest.iloc[test]}


def normalise_url(url: str) -> str:
    """Format check: lower-case, no scheme, no leading www. and no trailing slash."""
    url = re.sub(r"^https?://", "", url.lower())
    return url.removeprefix("www.").removesuffix("/")


# ---------- Case 2: HDFS logs ----------


def parse_events(text: str) -> list[str]:
    """'[E5,E22,E5]' or 'E5 E22 E5' -> ['E5', 'E22', 'E5']."""
    return re.findall(r"E\d+", str(text))


def load_hdfs(folder: Path = HDFS_DIR, n_blocks: int = 150_000, seed: int = SEED) -> pd.DataFrame:
    """Stratified sample of blocks with their event list; y = 1 is an anomaly."""
    traces = pd.read_csv(folder / "Event_traces.csv", usecols=["BlockId", "Features"])
    labels = pd.read_csv(folder / "anomaly_label.csv")
    table = traces.merge(labels, on="BlockId", validate="one_to_one")
    table["y"] = (table["Label"] == "Anomaly").astype(int)
    sample, _ = train_test_split(table, train_size=n_blocks, stratify=table["y"], random_state=seed)
    sample = sample.reset_index(drop=True)
    sample["events"] = sample["Features"].map(parse_events)
    return sample[["BlockId", "events", "y"]]


def split_blocks(table: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """70/15/15 split by block, with the same share of anomalies in every part."""
    train, rest = train_test_split(table, train_size=0.70, stratify=table["y"], random_state=seed)
    val, test = train_test_split(rest, train_size=0.50, stratify=rest["y"], random_state=seed)
    return {"train": train, "val": val, "test": test}


# ---------- Encoding, shared by both models ----------


def build_vocab(sequences) -> dict[str, int]:
    """Index of every token (character or event ID) that occurs in the training sequences."""
    tokens = sorted({token for sequence in sequences for token in sequence})
    return {token: index for index, token in enumerate(tokens, start=2)}


def encode(sequences, vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Cut to max_len, map tokens to indices and fill the right side with zeros (padding)."""
    encoded = np.full((len(sequences), max_len), PAD, dtype=np.int64)
    for row, sequence in enumerate(sequences):
        ids = [vocab.get(token, UNKNOWN) for token in sequence[:max_len]]
        encoded[row, : len(ids)] = ids
    return encoded
