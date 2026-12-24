"""Score new URLs or log sequences with the trained detectors.

Usage:
    python predict.py input.csv output.csv

The input needs a column `url` (scored by the CNN) or `events`, for example
"E5 E22 E5 E11 E9" (scored by the GRU). The output has the same rows plus `score`
(0 to 1) and `alert` (1 when the score reaches the threshold chosen on validation).
URLs are treated as text only: nothing is opened or resolved.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from src.data import encode, parse_events
from src.models import CharCNN, LogGRU, predict_scores

MODELS = Path(__file__).resolve().parent / "models"


def load_detector(path, model_class):
    """Rebuild the network and return it with its vocabulary, length and threshold."""
    saved = torch.load(path, weights_only=True)
    model = model_class(len(saved["vocab"]) + 2)  # + padding and unknown
    model.load_state_dict(saved["state"])
    return model.eval(), saved


def score_table(table: pd.DataFrame, models: Path = MODELS) -> pd.DataFrame:
    """Add score and alert to a table with a `url` or an `events` column."""
    if ("url" in table) == ("events" in table):
        raise SystemExit("The input CSV needs exactly one of the columns: url, events")
    if table.empty:
        raise SystemExit("The input CSV has no rows")
    if "url" in table:
        model, saved = load_detector(models / "char_cnn.pt", CharCNN)
        sequences = table["url"].fillna("").astype(str).str.strip().tolist()
        bare = sum(not url.lower().startswith(("http://", "https://")) for url in sequences)
        if bare:  # every training URL has a scheme, so scores without one are unreliable
            print(f"Warning: {bare} URL(s) without http:// or https://, do not trust their score")
    else:
        model, saved = load_detector(models / "log_gru.pt", LogGRU)
        sequences = table["events"].fillna("").map(parse_events).tolist()
    empty = sum(len(sequence) == 0 for sequence in sequences)
    if empty:
        print(f"Warning: {empty} empty row(s), their score means nothing")
    score = predict_scores(model, encode(sequences, saved["vocab"], saved["max_len"]))
    return table.assign(score=score, alert=(score >= saved["threshold"]).astype(int))


def main():
    parser = argparse.ArgumentParser(description="Score a CSV of URLs or log event sequences.")
    parser.add_argument("input", help="CSV with a column `url` or `events`")
    parser.add_argument("output", help="where to write the scored CSV")
    args = parser.parse_args()

    result = score_table(pd.read_csv(args.input))
    result.to_csv(args.output, index=False)
    print(f"{len(result)} rows scored, {result['alert'].sum()} alerts -> {args.output}")


if __name__ == "__main__":
    main()
