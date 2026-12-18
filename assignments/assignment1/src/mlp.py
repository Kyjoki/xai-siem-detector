"""Residual MLP for flow classification: model, losses, training with early stopping."""

import copy
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F


# One hidden layer: linear map, batch normalisation, GELU activation, dropout against overfitting.
def _layer(n_in: int, n_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.GELU(), nn.Dropout(dropout)
    )


# Two hidden layers whose output is added to their input (skip connection): stable gradients.
class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float, skip: bool = True) -> None:
        super().__init__()
        # skip=False gives the same two layers without the shortcut (used for the ablation).
        self.skip = skip
        self.layers = nn.Sequential(_layer(width, width, dropout), _layer(width, width, dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection: the block learns a correction on top of its input.
        """Forward pass; returns raw logits, the sigmoid is applied later."""
        return x + self.layers(x) if self.skip else self.layers(x)


class MLP(nn.Module):
    """Input layer, residual blocks of two hidden layers each, one output logit."""

    def __init__(
        self,
        n_features: int,
        width: int = 128,
        blocks: int = 2,
        dropout: float = 0.2,
        residual: bool = True,
    ) -> None:
        super().__init__()
        # Input layer to `width` units, followed by `blocks` residual blocks.
        self.body = nn.Sequential(
            _layer(n_features, width, dropout),
            *[ResidualBlock(width, dropout, residual) for _ in range(blocks)],
        )
        # One output logit; sigmoid(logit) is the attack probability.
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass; returns raw logits, the sigmoid is applied later."""
        return self.head(self.body(x)).squeeze(-1)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Cross entropy down-weighted by (1 - p_true) ** gamma, so easy flows count less."""
    cross_entropy = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    # Probability the model gives to the true class of each flow.
    p_true = torch.exp(-cross_entropy)
    return ((1 - p_true) ** gamma * cross_entropy).mean()


@torch.no_grad()
def _logits(model: nn.Module, X: torch.Tensor, batch_size: int = 65536) -> torch.Tensor:
    # Evaluation mode: dropout off, batch normalisation uses its running statistics.
    model.eval()
    device = next(model.parameters()).device
    return torch.cat(
        [model(X[i : i + batch_size].to(device)) for i in range(0, len(X), batch_size)]
    )


def predict_scores(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Attack probability for each row."""
    return torch.sigmoid(_logits(model, torch.from_numpy(X))).cpu().numpy()


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    lr: float,
    weight_decay: float,
    loss: str = "weighted_bce",
    seed: int = 42,
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 4096,
    device: str = "cuda",
    schedule: str = "cosine",
    residual: bool = True,
) -> tuple[MLP, list[dict], float]:
    """AdamW with cosine annealing (or a constant rate), early stopping on validation PR-AUC.

    The weights of the best validation epoch are restored at the end.

    loss is "weighted_bce" (pos_weight = benign / attack count) or "focal".
    """
    start = time.perf_counter()
    # Fixed seed so that each run is reproducible; Part D varies it over 3 seeds.
    torch.manual_seed(seed)
    X, y = torch.from_numpy(X_train).to(device), torch.from_numpy(y_train).float().to(device)
    X_v, y_v = torch.from_numpy(X_val).to(device), torch.from_numpy(y_val).float().to(device)
    model = MLP(X.shape[1], residual=residual).to(device)

    # pos_weight = benign / attack count (about 7.8): attack errors weigh as much as benign ones.
    if loss == "weighted_bce":
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
    elif loss == "focal":
        loss_fn = focal_loss
    else:
        raise ValueError(f"Unknown loss: {loss}")
    # AdamW: Adam with decoupled weight decay (L2-style regularisation).
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    elif schedule == "constant":
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    # Early stopping state: best validation PR-AUC so far, its weights, epochs without improvement.
    history, best_score, best_state, stale = [], -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        # Shuffle the training rows at every epoch.
        order = torch.randperm(len(X), device=device)
        total, seen = 0.0, 0
        epoch_lr = optimizer.param_groups[0]["lr"]
        for i in range(0, len(X), batch_size):
            batch = order[i : i + batch_size]
            if len(batch) < 2:  # batch normalisation needs two rows
                continue
            # Standard step: forward pass, loss, backward pass, weight update.
            optimizer.zero_grad()
            value = loss_fn(model(X[batch]), y[batch])
            value.backward()
            optimizer.step()
            total, seen = total + value.item() * len(batch), seen + len(batch)
        # Lower the learning rate along the cosine curve once per epoch.
        scheduler.step()

        # Validation PR-AUC after each epoch drives early stopping.
        logits = _logits(model, X_v)
        score = average_precision_score(y_val, torch.sigmoid(logits).cpu().numpy())
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / seen,
                "val_loss": loss_fn(logits, y_v).item(),
                "val_pr_auc": score,
                "lr": epoch_lr,
            }
        )
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            # Stop when validation has not improved for `patience` epochs.
            if stale >= patience:
                break
    # Restore the weights of the best validation epoch.
    model.load_state_dict(best_state)
    return model.eval(), history, time.perf_counter() - start
