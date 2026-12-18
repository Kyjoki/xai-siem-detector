import numpy as np
import torch
from sklearn.metrics import average_precision_score
from src.mlp import MLP, focal_loss, predict_scores, train_mlp


def toy(n, seed):
    """Small artificial problem: attack when the first two features are large."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    return X, (X[:, 0] + X[:, 1] > 1).astype(np.int8)


def test_forward_returns_one_logit_per_row():
    """The output has one value per flow."""
    out = MLP(n_features=5, width=16, blocks=2)(torch.zeros(7, 5))

    assert out.shape == (7,)


def test_focal_loss_without_focusing_equals_cross_entropy():
    """With gamma 0 focal loss is plain BCE."""
    logits, target = torch.tensor([-2.0, 0.5, 3.0]), torch.tensor([0.0, 1.0, 1.0])

    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)

    assert torch.isclose(focal_loss(logits, target, gamma=0.0), expected)


def test_focal_loss_shrinks_easy_examples():
    """Focal loss almost ignores confident correct answers."""
    logits, target = torch.tensor([6.0]), torch.tensor([1.0])

    assert focal_loss(logits, target, gamma=2.0) < 0.01 * focal_loss(logits, target, gamma=0.0)


def test_training_learns_and_returns_the_best_checkpoint():
    """Training works and restores the best epoch."""
    X, y = toy(2000, 0)
    X_val, y_val = toy(500, 1)

    model, history, seconds = train_mlp(
        X,
        y,
        X_val,
        y_val,
        lr=1e-2,
        weight_decay=1e-4,
        max_epochs=6,
        patience=2,
        batch_size=128,
        device="cpu",
    )

    best = max(epoch["val_pr_auc"] for epoch in history)
    assert best > 0.95 and seconds > 0
    assert np.isclose(average_precision_score(y_val, predict_scores(model, X_val)), best)


def test_constant_schedule_keeps_the_learning_rate():
    """The two schedules really differ."""
    X, y = toy(600, 0)

    _, history, _ = train_mlp(
        X, y, X, y, lr=1e-3, weight_decay=0.0, max_epochs=3, device="cpu", schedule="constant"
    )
    _, cosine, _ = train_mlp(X, y, X, y, lr=1e-3, weight_decay=0.0, max_epochs=3, device="cpu")

    assert [e["lr"] for e in history] == [1e-3] * 3
    assert cosine[-1]["lr"] < cosine[0]["lr"] == 1e-3


def test_skip_connection_changes_the_output_but_not_the_size():
    """Skip links add no parameters."""
    torch.manual_seed(0)
    with_skip = MLP(n_features=5, width=16, blocks=2, residual=True).eval()
    without_skip = MLP(n_features=5, width=16, blocks=2, residual=False).eval()
    without_skip.load_state_dict(with_skip.state_dict())  # same weights, only the wiring differs
    x = torch.randn(8, 5)

    assert sum(p.numel() for p in with_skip.parameters()) == sum(
        p.numel() for p in without_skip.parameters()
    )
    assert not torch.allclose(with_skip(x), without_skip(x))
