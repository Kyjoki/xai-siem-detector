"""Part A in the terminal, one step at a time (for the report screenshots).

Usage, from the project root:
    python scripts/part_a.py 1     # load the CSV files: shape and class counts
    python scripts/part_a.py 2     # data quality: NaN, Inf, constant columns, duplicates
    python scripts/part_a.py 3     # leakage audit: dropped and retained columns
    python scripts/part_a.py 4     # chronological split and proof that the splits do not overlap
    python scripts/part_a.py 5     # class distribution per split
    python scripts/part_a.py 6     # preprocessing fitted on train only
    python scripts/part_a.py 7     # save the preprocessed splits used by Parts B-D

Step 1 reads the raw CSVs (about a minute) and caches them; later steps reuse the cache.
"""

import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import (  # noqa: E402
    BENIGN,
    HOST_FINGERPRINT_COLUMNS,
    IDENTIFIER_COLUMNS,
    REPEATED_HEADER_COLUMN,
    SHIFT_CAPTURE,
    assign_splits,
    load_raw,
    parse_timestamps,
    preprocess_fit,
    unseen_in_earlier_splits,
)

RAW = Path("data/raw/TrafficLabelling")
CACHE = Path("data/processed/part_a_cache.pkl")
SPLIT_NAMES = ["train", "val", "test", "shift"]
pd.set_option("display.width", 110, "display.max_rows", 80, "display.max_columns", 10)


def title(text):
    """Print a header so each step is easy to find in the terminal."""
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def load():
    """Raw flows, from the cache if step 1 has already run."""
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    flows, blank_rows = load_raw(RAW)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps((flows, blank_rows)))
    return flows, blank_rows


def raw_features(flows):
    # Every column except identifiers, the label and our capture-file tag.
    return [c for c in flows.columns if c not in IDENTIFIER_COLUMNS + ["Label", "capture"]]


def step1():
    """Load the eight capture files and show the size and the class counts."""
    flows, blank_rows = load()
    title("STEP 1. Load CIC-IDS2017 (8 capture files)")
    print(f"Rows in the files     : {len(flows) + blank_rows.sum():,}")
    print(f"Empty rows removed    : {blank_rows.sum():,} (all in {blank_rows.idxmax()})")
    print(f"Dataset shape         : {flows.shape[0]:,} rows x {flows.shape[1] - 1} columns")
    print("\nFlows per class:")
    counts = flows["Label"].value_counts()
    table = pd.DataFrame(
        {"flows": counts.map("{:,}".format), "share %": (100 * counts / counts.sum()).round(3)}
    )
    print(table.to_string())


def step2():
    """Data quality: missing and infinite values, constant columns, duplicates."""
    flows, _ = load()
    title("STEP 2. Data quality")
    numeric = flows.select_dtypes("number")
    quality = pd.DataFrame(
        {
            "NaN": numeric.isna().sum(),
            "+Inf": (numeric == np.inf).sum(),
            "-Inf": (numeric == -np.inf).sum(),
        }
    )
    print("Columns with missing or infinite values:")
    print(quality[(quality > 0).any(axis=1)].to_string())
    print(
        f"Totals: NaN = {quality['NaN'].sum():,}, +Inf = {quality['+Inf'].sum():,}, "
        f"-Inf = {quality['-Inf'].sum():,}"
    )
    features = raw_features(flows)
    # Share of the most frequent value: 1.0 = constant, >= 0.999 = near-constant.
    top = pd.Series(
        {c: flows[c].value_counts(normalize=True, dropna=False).iloc[0] for c in features}
    )
    print(f"\nConstant columns ({(top == 1).sum()}): {', '.join(top[top == 1].index)}")
    near = top[(top >= 0.999) & (top < 1)]
    print(f"Near-constant columns ({len(near)}): {', '.join(near.index)}")
    # Count exact copies, then copies that differ only in identifiers.
    exact = flows.drop(columns="capture").duplicated().sum()
    behaviour = flows[features + ["Label"]].duplicated().sum()
    print(f"\nDuplicate rows, all columns           : {exact:,}")
    print(f"Duplicate rows, without identifiers   : {behaviour:,}")


def prepared():
    """Flows after leakage drops, deduplication and the split."""
    flows, _ = load()
    flows = flows.copy()
    dropped = IDENTIFIER_COLUMNS + HOST_FINGERPRINT_COLUMNS + [REPEATED_HEADER_COLUMN]
    # Candidate features are fixed before the helper columns "time" and "minute" are added.
    candidates = [c for c in raw_features(flows) if c not in dropped]
    flows["time"] = parse_timestamps(flows["Timestamp"])
    flows["minute"] = flows["time"].dt.floor("min")
    flows = flows.sort_values("time", kind="stable").drop(columns=dropped)
    before = len(flows)
    flows = flows[~flows[candidates + ["Label"]].duplicated()].reset_index(drop=True)
    removed = before - len(flows)
    flows["split"] = "shift"
    main = flows["capture"] != SHIFT_CAPTURE
    flows.loc[main, "split"] = assign_splits(flows.loc[main, "minute"], flows.loc[main, "Label"])
    # Feature audit on train only: drop constant and identical columns.
    train = flows[flows["split"] == "train"]
    # A column with a single value on train carries no information.
    constant = [c for c in candidates if train[c].nunique(dropna=False) <= 1]
    rest = [c for c in candidates if c not in constant]
    # Keep only the first of two columns that hold the same values.
    identical = {}
    for i, first in enumerate(rest):
        for second in rest[i + 1 :]:
            if second not in identical and train[first].equals(train[second]):
                identical[second] = first
    features = [c for c in rest if c not in identical]
    return flows, features, dropped, constant, identical, removed


def step3():
    """Leakage audit: list every dropped column with the reason."""
    flows, features, dropped, constant, identical, removed = prepared()
    title("STEP 3. Leakage audit: what we drop and why")
    reasons = {c: "identifier / time (names hosts and sessions)" for c in IDENTIFIER_COLUMNS}
    reasons |= {c: "host fingerprint (TCP window set by the OS)" for c in HOST_FINGERPRINT_COLUMNS}
    reasons[REPEATED_HEADER_COLUMN] = "repeats 'Fwd Header Length'"
    reasons |= {c: "constant on train" for c in constant}
    reasons |= {c: f"identical to '{kept}' on train" for c, kept in identical.items()}
    print(pd.Series(reasons, name="reason").rename_axis("dropped column").to_frame().to_string())
    print(f"\nDuplicates removed after dropping identifiers: {removed:,}")
    print(f"Retained behaviour features: {len(features)}")


def step4():
    """Split by time, remove repeats across splits and prove there is no overlap."""
    flows, features, *_ = prepared()
    title("STEP 4. Chronological split by 1-minute groups + overlap check")
    preprocessor = preprocess_fit(
        flows.loc[flows["split"] == "train", features].to_numpy(np.float64)
    )
    inputs = preprocessor.transform(flows[features].to_numpy(np.float64)).astype(np.float32)
    # Remove rows whose model input already occurs in an earlier split.
    keep = unseen_in_earlier_splits(inputs, flows["split"].to_numpy(), SPLIT_NAMES)
    for name in SPLIT_NAMES[1:]:
        part = (flows["split"] == name).to_numpy()
        print(f"{name:5}: removed {(part & ~keep).sum():,} rows already seen in an earlier split")
    vector = pd.util.hash_pandas_object(pd.DataFrame(inputs[keep]), index=False).to_numpy()
    flows = flows[keep]
    print()
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1 :]:
            minutes = np.intersect1d(
                flows.loc[flows["split"] == a, "minute"], flows.loc[flows["split"] == b, "minute"]
            )
            vectors = np.intersect1d(vector[flows["split"] == a], vector[flows["split"] == b])
            shared = f"shared minutes = {len(minutes)}, shared model inputs = {len(vectors)}"
            print(f"{a:5} vs {b:5}: {shared}")
    sizes = flows["split"].value_counts()[["train", "val", "test"]]
    print(
        "\nShare of train / val / test:", " / ".join(f"{100 * s / sizes.sum():.1f}%" for s in sizes)
    )
    CACHE.with_name("part_a_split.pkl").write_bytes(pickle.dumps((flows, features)))


def split_flows():
    """Read the split made by step 4, so steps 5-7 do not repeat it."""
    path = CACHE.with_name("part_a_split.pkl")
    if not path.exists():
        raise SystemExit("Run step 4 first.")
    return pickle.loads(path.read_bytes())


def step5():
    """Count the flows of every class in each split."""
    flows, _ = split_flows()
    title("STEP 5. Class distribution per split")
    counts = pd.crosstab(flows["Label"], flows["split"])[SPLIT_NAMES]
    counts.loc["Total"] = counts.sum()
    print(counts.to_string())
    attack = 100 * (1 - counts.loc[BENIGN] / counts.loc["Total"])
    print("\nAttack share %:", ", ".join(f"{name} {attack[name]:.1f}" for name in SPLIT_NAMES))


def step6():
    """Fit the preprocessing on train and show that test statistics were never used."""
    flows, features = split_flows()
    title("STEP 6. Preprocessing fitted on train only")
    train = flows.loc[flows["split"] == "train", features].to_numpy(np.float64)
    test = flows.loc[flows["split"] == "test", features].to_numpy(np.float64)
    preprocessor = preprocess_fit(train)
    print("Pipeline: signed log -> median imputer -> StandardScaler -> clip to [-10, 10]")
    print(f"Imputer medians learned from {len(train):,} train rows only")
    scaled_train, scaled_test = preprocessor.transform(train), preprocessor.transform(test)
    print(f"\n{'':6}{'mean':>10}{'std':>10}   (averaged over the {len(features)} features)")
    print(f"{'train':6}{scaled_train.mean(0).mean():10.3f}{scaled_train.std(0).mean():10.3f}")
    print(f"{'test':6}{scaled_test.mean(0).mean():10.3f}{scaled_test.std(0).mean():10.3f}")
    print(
        "\nTrain is centred by construction; test is not, because its statistics were never used."
    )


def step7():
    """Save the scaled splits and the fitted preprocessor for Parts B, C and D."""
    flows, features = split_flows()
    title("STEP 7. Save the preprocessed splits for Parts B-D")
    # The preprocessor is fitted on train only, exactly as in step 6.
    train = flows.loc[flows["split"] == "train", features].to_numpy(np.float64)
    preprocessor = preprocess_fit(train)
    for name in SPLIT_NAMES:
        part = flows[flows["split"] == name]
        # X = scaled features, y = 1 for attack, plus attack name and minute for error analysis.
        np.savez_compressed(
            CACHE.with_name(f"{name}.npz"),
            X=preprocessor.transform(part[features].to_numpy(np.float64)).astype(np.float32),
            y=(part["Label"] != BENIGN).to_numpy(np.int8),
            label=part["Label"].to_numpy(str),
            minute=part["minute"].to_numpy(),
        )
        print(f"{name:5} {len(part):>10,} rows saved")
    # Part D needs the fitted pipeline to show raw feature values of single flows.
    record = {"preprocessor": preprocessor, "features": features}
    joblib.dump(record, CACHE.with_name("preprocessor.joblib"))


STEPS = {"1": step1, "2": step2, "3": step3, "4": step4, "5": step5, "6": step6, "7": step7}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]]()
