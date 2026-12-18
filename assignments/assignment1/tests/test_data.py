import numpy as np
import pandas as pd
from src.data import (
    CLIP,
    SPLITS,
    assign_splits,
    parse_timestamps,
    preprocess_fit,
    unseen_in_earlier_splits,
)


def test_parses_both_formats_and_restores_afternoon_hours():
    """Both date formats parse; 3:30 means 15:30."""
    raw = pd.Series(["03/07/2017 08:55:58", "7/7/2017 3:30", "6/7/2017 12:59"])

    parsed = parse_timestamps(raw)

    assert list(parsed) == [
        pd.Timestamp("2017-07-03 08:55:58"),
        pd.Timestamp("2017-07-07 15:30"),
        pd.Timestamp("2017-07-06 12:59"),
    ]


def make_flows():
    """Toy traffic: 40 benign minutes and a rare attack lasting 3 minutes."""
    minutes = pd.date_range("2017-07-04 09:00", periods=40, freq="min")
    benign = pd.DataFrame({"minute": minutes.repeat(10), "label": "BENIGN"})
    attack = pd.DataFrame({"minute": minutes[5:8], "label": "SQLi"})
    return pd.concat([benign, attack], ignore_index=True)


def test_no_minute_is_shared_between_splits():
    """All flows of one minute stay in one split."""
    flows = make_flows()

    split = assign_splits(flows["minute"], flows["label"])

    assert flows.assign(split=split).groupby("minute")["split"].nunique().max() == 1


def test_rare_attack_with_three_minutes_reaches_every_split():
    """A short attack still reaches val and test."""
    flows = make_flows()

    split = assign_splits(flows["minute"], flows["label"])

    assert set(split[flows["label"] == "SQLi"]) == set(SPLITS)


def test_benign_split_is_chronological_and_close_to_70_15_15():
    """Train is earlier than val and about 70%."""
    flows = make_flows()
    flows = flows[flows["label"] == "BENIGN"].reset_index(drop=True)

    split = assign_splits(flows["minute"], flows["label"])

    share = split.value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.03
    assert flows.loc[split == "train", "minute"].max() < flows.loc[split == "val", "minute"].min()


def test_preprocessing_statistics_come_from_train_only():
    """Transforming other data changes no statistic."""
    train = np.array([[1.0, np.inf], [3.0, 2.0], [np.nan, 4.0]])
    other = np.array([[1000.0, np.nan]])

    prep = preprocess_fit(train)
    prep.transform(other)

    assert np.allclose(
        prep.named_steps["simpleimputer"].statistics_,
        [np.log1p([1, 3]).mean(), np.log1p([2, 4]).mean()],
    )


def test_preprocessing_clips_extreme_values():
    """Outliers are limited to the clipping range."""
    train = np.array([[0.0], [0.0], [0.0], [0.001]])

    out = preprocess_fit(train).transform(np.array([[1e9], [-1e9]]))

    assert out.max() == CLIP and out.min() == -CLIP


def test_keeps_only_rows_whose_model_input_is_new_to_the_split_order():
    # Rows 1 and 2 differ in float64 but are the same float32 model input.
    """Repeats from earlier splits are removed."""
    X = np.array([[1.0], [1.0 + 1e-12], [1.0], [2.0], [2.0], [3.0]])
    split = np.array(["train", "val", "train", "val", "test", "test"])

    keep = unseen_in_earlier_splits(X, split, ["train", "val", "test"])

    assert list(keep) == [True, False, True, True, False, True]
