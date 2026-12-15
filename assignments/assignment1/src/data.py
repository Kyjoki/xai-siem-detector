"""Loading, cleaning and leak-free splitting of CIC-IDS2017 (TrafficLabelling CSVs)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Names of the three main splits and the cumulative cut points of the 70/15/15 split.
SPLITS = ("train", "val", "test")
TRAIN_END = 0.70
VAL_END = 0.85
# Label of normal traffic; every other label is an attack.
BENIGN = "BENIGN"
# Bound for standardised values; rare columns otherwise reach several hundred.
CLIP = 10.0

# Capture held out from train/val/test and used only for the shift stress test.
SHIFT_CAPTURE = "Friday-WorkingHours-Afternoon-DDos"

# Columns that identify hosts, sessions or time rather than flow behaviour: dropped as leakage.
IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
]
# TCP initial window sizes are set by the OS and tool of the sending host, so they
# identify the lab machines used for the attacks more than the attack behaviour.
HOST_FINGERPRINT_COLUMNS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]
REPEATED_HEADER_COLUMN = "Fwd Header Length.1"


def load_raw(directory: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read every CSV. Returns the labelled rows and the blank-row count per file."""
    # One DataFrame per capture file, plus the number of fully empty rows found in it.
    frames, blank_rows = [], {}
    for path in sorted(Path(directory).glob("*.csv")):
        # latin-1 reads the broken dash in the Web Attack labels without an error.
        frame = pd.read_csv(path, encoding="latin-1", low_memory=False)
        # Column names in the CSVs start with spaces.
        frame.columns = frame.columns.str.strip()
        capture = path.name.replace(".pcap_ISCX.csv", "")
        # Rows without a label are completely empty (288,602 in the Thursday Web Attacks file).
        blank_rows[capture] = int(frame["Label"].isna().sum())
        frames.append(frame.dropna(subset=["Label"]).assign(capture=capture))
    if not frames:
        raise FileNotFoundError(f"No CSV files in {directory}")
    flows = pd.concat(frames, ignore_index=True)
    # The Web Attack labels contain a broken dash character.
    flows["Label"] = flows["Label"].str.replace(r"\s*[^\x00-\x7f]+\s*", " - ", regex=True)
    return flows, pd.Series(blank_rows, name="blank_rows")


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """Parse day-first timestamps written on a 12-hour clock without AM/PM.

    Captures ran during working hours (08:00-18:00), so hours below 8 are afternoon.
    """
    # Monday uses dd/mm/yyyy hh:mm:ss, the other days d/m/yyyy h:mm; "mixed" handles both.
    parsed = pd.to_datetime(raw, format="mixed", dayfirst=True)
    # Add 12 hours to afternoon times (1:00 to 7:59 means 13:00 to 19:59).
    return parsed + pd.to_timedelta(np.where(parsed.dt.hour < 8, 12, 0), unit="h")


def assign_splits(minute: pd.Series, label: pd.Series) -> pd.Series:
    """Assign whole one-minute blocks to train/val/test, chronologically per campaign.

    A campaign is (day, rarest attack label present in the minute), or (day, BENIGN).
    All rows of one minute always get the same split.
    """
    # Rank labels by rarity: a minute that contains a rare attack joins that attack's campaign.
    rows = pd.DataFrame({"minute": minute, "label": label})
    frequency = rows["label"].value_counts()
    rows["rank"] = rows["label"].map(frequency).where(rows["label"] != BENIGN, np.inf)
    # One block per minute: its campaign label (rarest label in it) and its number of rows.
    blocks = (
        rows.sort_values(["minute", "rank"])
        .groupby("minute")
        .agg(stratum=("label", "first"), rows=("label", "size"))
    )
    blocks["day"] = blocks.index.date

    split_of_minute = {}
    # Cut every campaign (day + attack type) in time order by the cumulative share of its rows.
    for _, campaign in blocks.groupby(["day", "stratum"]):
        sizes = campaign["rows"].to_numpy()
        # Position of each minute inside the campaign, from 0 (first) to 1 (last).
        midpoint = (np.cumsum(sizes) - sizes / 2) / sizes.sum()
        names = np.select([midpoint < TRAIN_END, midpoint < VAL_END], ["train", "val"], "test")
        # Very short campaigns still need at least one block in val and in test.
        if len(names) >= 3:
            if "test" not in names:
                names[-1] = "test"
            if "val" not in names:
                names[-2] = "val"
        split_of_minute.update(zip(campaign.index, names, strict=True))
    return minute.map(split_of_minute).rename("split")


def signed_log1p(values: np.ndarray) -> np.ndarray:
    """Turn infinities into missing values and compress heavy tails. Learns nothing."""
    # +Inf/-Inf become NaN so that the imputer fills them like missing values.
    finite = np.where(np.isfinite(values), values, np.nan)
    # Signed log keeps the sign and compresses values that span many orders of magnitude.
    return np.sign(finite) * np.log1p(np.abs(finite))


def preprocess_fit(train: np.ndarray) -> Pipeline:
    """Median imputer and standard scaler fitted on the training rows only."""
    # log -> imputation -> standardisation -> clipping; statistics come from `train` only.
    pipeline = make_pipeline(
        FunctionTransformer(signed_log1p),
        SimpleImputer(strategy="median"),
        StandardScaler(),
        FunctionTransformer(np.clip, kw_args={"a_min": -CLIP, "a_max": CLIP}),
    )
    return pipeline.fit(train)


def unseen_in_earlier_splits(X: np.ndarray, split: np.ndarray, order: list[str]) -> np.ndarray:
    """Mask of rows whose float32 model input does not occur in an earlier split of `order`.

    Repeats inside one split are kept. The first split is never reduced.
    """
    # Hash each row of model input so identical rows can be compared quickly across splits.
    frame = pd.DataFrame(X.astype(np.float32))
    vectors = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    keep, seen = np.ones(len(X), dtype=bool), np.array([], dtype=vectors.dtype)
    for name in order:
        rows = split == name
        # Drop rows of this split that already appeared, identically, in an earlier split.
        keep[rows] = ~np.isin(vectors[rows], seen)
        seen = np.concatenate([seen, vectors[rows & keep]])
    return keep
