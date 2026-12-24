"""Checks of the rules that keep the evaluation honest. No dataset is needed."""

import numpy as np
import pandas as pd
import pytest
import torch
from predict import score_table
from src.data import build_vocab, encode, normalise_url, parse_events, split_blocks, split_urls
from src.metrics import alerts_per_10k, best_f1_threshold, evaluate
from src.models import CharCNN, LogGRU, count_parameters, predict_scores, train_model


def test_url_split_shares_no_domain():
    domains = [f"site{i % 200}.com" for i in range(1000)]
    table = pd.DataFrame({"URL": domains, "Domain": domains, "y": 0})
    parts = split_urls(table)
    sets = [set(part["Domain"]) for part in parts.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(part) for part in parts.values()) == 1000


def test_block_split_is_stratified_and_complete():
    table = pd.DataFrame({"BlockId": range(2000), "y": [1] * 100 + [0] * 1900})
    parts = split_blocks(table)
    assert [len(part) for part in parts.values()] == [1400, 300, 300]
    assert all(part["y"].mean() == pytest.approx(0.05) for part in parts.values())
    assert len(set().union(*(part["BlockId"] for part in parts.values()))) == 2000


def test_normalise_url():
    assert normalise_url("HTTPS://www.Example.com/") == "example.com"
    assert normalise_url("http://a.www.com/x") == "a.www.com/x"


def test_parse_events_accepts_both_formats():
    assert parse_events("[E5,E22,E5]") == parse_events("E5 E22 E5") == ["E5", "E22", "E5"]


def test_encode_pads_cuts_and_marks_unknown():
    vocab = build_vocab(["ab"])
    assert vocab == {"a": 2, "b": 3}
    assert encode(["bz", "aaaa"], vocab, 3).tolist() == [[3, 1, 0], [2, 2, 2]]


def test_threshold_and_metrics():
    y, score = np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.7, 0.9])
    threshold = best_f1_threshold(y, score)
    assert threshold == 0.7
    assert evaluate(y, score, threshold)["F1"] == 1.0
    assert evaluate(y, score, 0.5)["FPR"] == 0.5
    assert alerts_per_10k(0.1, 0.9, 0.01) == pytest.approx(990)


def test_gru_ignores_padding():
    torch.manual_seed(0)
    model = LogGRU(10)
    short, padded = np.array([[2, 3, 4]]), np.array([[2, 3, 4, 0, 0, 0]])
    assert predict_scores(model, short) == pytest.approx(predict_scores(model, padded))


def test_parameter_counts():
    # embedding + convolution (weights and biases) + output layer
    assert count_parameters(CharCNN(100)) == 100 * 32 + (32 * 5 + 1) * 128 + 129
    # embedding + three GRU gates + output layer
    assert count_parameters(LogGRU(30)) == 30 * 16 + 3 * (16 * 64 + 64 * 64 + 2 * 64) + 65


def test_training_learns_event_order():
    """Same events, different order: only a model that reads the order can separate them."""
    torch.manual_seed(0)
    X = np.array([[2, 3], [3, 2]] * 300)
    y = np.array([0, 1] * 300)
    model, _ = train_model(LogGRU(4), X, y, X, y, lr=1e-2, batch_size=32, patience=10)
    scores = predict_scores(model, X)
    assert scores[y == 1].min() > scores[y == 0].max()


def test_score_table_keeps_rows_and_adds_columns(tmp_path, capsys):
    vocab = build_vocab(["abc"])
    saved = {"state": CharCNN(5).state_dict(), "vocab": vocab, "max_len": 8, "threshold": 0.0}
    torch.save(saved, tmp_path / "char_cnn.pt")
    table = pd.DataFrame({"url": ["abc", None], "note": ["x", "y"]})
    result = score_table(table, tmp_path)
    assert "2 URL(s) without http" in capsys.readouterr().out
    assert list(result.columns) == ["url", "note", "score", "alert"]
    assert result["alert"].tolist() == [1, 1] and result["score"].between(0, 1).all()
    with pytest.raises(SystemExit):
        score_table(pd.DataFrame({"text": ["abc"]}), tmp_path)
