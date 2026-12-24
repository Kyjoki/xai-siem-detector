"""Character-level CNN for URLs, GRU for log events, and the training loop they share."""

import copy
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    """Embedding -> Conv1d -> ReLU -> global max pooling -> dropout -> one logit."""

    def __init__(self, vocab_size: int, emb: int = 32, filters: int = 128, kernel: int = 5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(filters, 1)

    def forward(self, x):  # x: (batch, length)
        e = self.embedding(x).transpose(1, 2)  # (batch, 32, length): Conv1d wants channels first
        h = torch.relu(self.conv(e))  # (batch, 128, length - 4)
        h = h.max(dim=2).values  # strongest answer of each filter, wherever it occurred
        return self.out(self.dropout(h)).squeeze(1)  # (batch,) raw logits


class LogGRU(nn.Module):
    """Embedding -> one GRU layer -> last hidden state -> one logit."""

    def __init__(self, vocab_size: int, emb: int = 16, hidden: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (batch, length)
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()  # real events in each row
        # Packing stops the GRU at the last real event, so padding never changes the state.
        packed = pack_padded_sequence(
            self.embedding(x), lengths, batch_first=True, enforce_sorted=False
        )
        _, last = self.gru(packed)  # last: (1, batch, 64)
        return self.out(last[-1]).squeeze(1)  # (batch,) raw logits


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int = 2048) -> torch.Tensor:
    """Raw logits with dropout switched off."""
    model.eval()
    X = torch.from_numpy(X)
    return torch.cat([model(X[i : i + batch_size]) for i in range(0, len(X), batch_size)])


def predict_scores(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Probability of phishing / anomaly, from 0 to 1."""
    # float64 keeps very confident scores apart instead of rounding them all to 1.
    return torch.sigmoid(predict_logits(model, X).double()).numpy()


def train_model(
    model, X_train, y_train, X_val, y_val, *, lr=1e-3, batch_size=256, max_epochs=10, patience=2
):
    """Weighted BCE and Adam; stop early on validation PR-AUC and restore the best epoch."""
    X, y = torch.from_numpy(X_train), torch.tensor(y_train, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.float32)
    # The rare class counts more: weight = negatives / positives on the training split.
    pos_weight = (y == 0).sum() / (y == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history, best_score, best_state, stale = [], -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        start, total = time.perf_counter(), 0.0
        model.train()
        order = torch.randperm(len(X))  # new order of the training rows in every epoch
        for i in range(0, len(X), batch_size):
            batch = order[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        logits = predict_logits(model, X_val)
        score = average_precision_score(y_val, logits.numpy())
        row = {
            "epoch": epoch,
            "train_loss": total / len(X),
            "val_loss": loss_fn(logits, y_v).item(),
            "val_pr_auc": score,
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        print("  ".join(f"{k} {v:.5f}" if k != "epoch" else f"{k} {v}" for k, v in row.items()))
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:  # no better epoch for `patience` epochs in a row
                print(f"early stop after epoch {epoch}")
                break
    model.load_state_dict(best_state)
    return model.eval(), history
