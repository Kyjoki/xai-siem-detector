"""Part C in the terminal, one step at a time (for the report screenshots).

Usage, from the project root (Part A must have saved data/processed/{train,val}.npz):
    python scripts/part_c.py 1     # the network: layers and trainable parameters
    python scripts/part_c.py 2     # the imbalance loss: weighted BCE against focal loss
    python scripts/part_c.py 3     # tune learning rate, weight decay and loss (about 3 min, GPU)
    python scripts/part_c.py 4     # train the chosen setting: learning curves and early stopping
    python scripts/part_c.py 5     # choose the operating threshold on validation
    python scripts/part_c.py 6     # ablation: skip connections and cosine schedule (about 5 min)

Steps 4 and 5 need the setting saved by step 3. The test split is not used in Part C.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import MAX_FPR, evaluate, select_threshold  # noqa: E402
from src.mlp import MLP, focal_loss, predict_scores, train_mlp  # noqa: E402

PROCESSED = Path("data/processed")
MODELS = PROCESSED / "models"
RESULTS = Path("results/part_c")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
ABLATION_SEEDS = [42, 1024, 2026]
LR_GRID = [3e-4, 1e-3, 3e-3]
WEIGHT_DECAY_GRID = [1e-4, 1e-2]
pd.set_option("display.width", 110, "display.max_columns", 12)


def title(text):
    """Print a header so each step is easy to find in the terminal."""
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def load(name):
    """Preprocessed split saved in Part A: X = 62 scaled features, y = 1 for attack."""
    path = PROCESSED / f"{name}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run scripts/part_a.py 4 and 7 first.")
    data = np.load(path)
    return data["X"], data["y"]


def load_config():
    """Read the setting chosen by step 3."""
    path = MODELS / "mlp_config.json"
    if not path.exists():
        raise SystemExit("Run step 3 first: it saves the chosen setting.")
    return json.loads(path.read_text(encoding="utf-8"))


def train(config, seed=SEED, **extra):
    """Train one network with early stopping on validation PR-AUC (src/mlp.py)."""
    X_train, y_train = load("train")
    X_val, y_val = load("val")
    return train_mlp(X_train, y_train, X_val, y_val, seed=seed, device=DEVICE, **config, **extra)


def best_epoch(history):
    """The epoch with the highest validation PR-AUC (its weights were kept)."""
    return max(history, key=lambda epoch: epoch["val_pr_auc"])


def step1():
    """Show the layers of the network and count its trainable parameters."""
    X_train, _ = load("train")
    model = MLP(X_train.shape[1])
    title("STEP 1. The network: residual MLP")
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none (CPU only)"
    print(f"PyTorch {torch.__version__}, device: {DEVICE}, GPU: {gpu}\n")
    parts = [
        ("Input layer: Linear, BatchNorm, GELU, Dropout", model.body[0]),
        ("Residual block 1: two such layers + skip", model.body[1]),
        ("Residual block 2: two such layers + skip", model.body[2]),
        ("Output: Linear to one logit", model.head),
    ]
    print(f"{'Part':<48}{'width':>7}{'parameters':>13}")
    for name, module in parts:
        count = sum(p.numel() for p in module.parameters())
        width = 1 if module is model.head else 128
        print(f"{name:<48}{width:>7}{count:>13,}")
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{'Trainable parameters in total':<48}{'':>7}{total:>13,}")
    # A forward pass of one mini-batch: 4096 flows in, one logit per flow out.
    out = model.eval()(torch.zeros(4096, X_train.shape[1]))
    print(f"\nForward pass: input (4096, {X_train.shape[1]}) -> output {tuple(out.shape)}")
    print("Optimiser: AdamW, batch size 4096, cosine annealing over 30 epochs, dropout 0.2")


def step2():
    """Compare plain BCE, weighted BCE and focal loss on example predictions."""
    _, y_train = load("train")
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    title("STEP 2. Loss for imbalanced classes")
    print(f"benign flows / attack flows in train = {pos_weight:.2f}  -> pos_weight")
    weighted = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
    plain = nn.BCEWithLogitsLoss()
    # The same four predictions for an attack (target 1) and for a benign flow (target 0).
    for label, target, logits in [
        ("ATTACK flow (target 1)", 1.0, [-4.0, -1.0, 0.0, 3.0]),
        ("BENIGN flow (target 0)", 0.0, [4.0, 1.0, 0.0, -3.0]),
    ]:
        print(f"\n{label}: loss for logit =")
        rows = {}
        for logit in logits:
            x, y = torch.tensor([logit]), torch.tensor([target])
            rows[f"{logit:+.0f}"] = {
                "plain BCE": float(plain(x, y)),
                "weighted BCE": float(weighted(x, y)),
                "focal (gamma 2)": float(focal_loss(x, y, gamma=2.0)),
            }
        print(pd.DataFrame(rows).round(4).to_string())
    print("\nNegative logit = the model says benign, positive = the model says attack.")


def step3():
    """Tune learning rate, weight decay and loss by validation PR-AUC."""
    title("STEP 3. Tune learning rate, weight decay and loss on validation")
    rows = []

    def run(lr, weight_decay, loss):
        """Train one setting and record its validation result."""
        config = {"lr": lr, "weight_decay": weight_decay, "loss": loss}
        _, history, seconds = train(config)
        top = best_epoch(history)
        rows.append(
            {
                **config,
                "val PR-AUC": round(top["val_pr_auc"], 6),
                "best epoch": top["epoch"],
                "epochs run": len(history),
                "train s": round(seconds, 1),
            }
        )
        print("  ", rows[-1], flush=True)

    # Grid search with weighted BCE: 3 learning rates x 2 weight decays.
    for lr in LR_GRID:
        for weight_decay in WEIGHT_DECAY_GRID:
            run(lr, weight_decay, "weighted_bce")
    # Then focal loss is tried once at the best point of the grid.
    best = max(rows, key=lambda row: row["val PR-AUC"])
    print("\nFocal loss at the best learning rate and weight decay:")
    run(best["lr"], best["weight_decay"], "focal")
    table = pd.DataFrame(rows).sort_values("val PR-AUC", ascending=False)
    print("\nRanked by validation PR-AUC:")
    print(table.to_string(index=False))
    chosen = table.iloc[0]
    config = {
        "lr": float(chosen["lr"]),
        "weight_decay": float(chosen["weight_decay"]),
        "loss": chosen["loss"],
    }
    print(f"\nSelected: {config}  (val PR-AUC {chosen['val PR-AUC']:.6f})")
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "tuning.csv", index=False)
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "mlp_config.json").write_text(json.dumps(config), encoding="utf-8")


def step4():
    """Train the chosen setting, save the weights and plot the learning curves."""
    config = load_config()
    title("STEP 4. Training the chosen setting (seed 42): early stopping on validation PR-AUC")
    model, history, seconds = train(config)
    top = best_epoch(history)
    table = pd.DataFrame(history)
    table["best"] = np.where(table["epoch"] == top["epoch"], "<- restored", "")
    print(table.round(5).to_string(index=False))
    print(
        f"\nStopped after {len(history)} epochs (patience 5); "
        f"weights of epoch {top['epoch']} restored."
    )
    print(f"Training time: {seconds:.1f} s on {DEVICE}")
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": model.cpu().state_dict(), "config": config, "seed": SEED}, MODELS / "mlp.pt"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "history.csv", index=False)

    # Learning curves: loss on the left, validation PR-AUC on the right.
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(table["epoch"], table["train_loss"], label="train")
    left.plot(table["epoch"], table["val_loss"], label="validation")
    left.set(xlabel="epoch", ylabel="weighted BCE loss", title="Loss")
    left.legend()
    right.plot(table["epoch"], table["val_pr_auc"], color="tab:green", marker="o", ms=3)
    right.axvline(top["epoch"], ls="--", color="grey", label=f"restored: epoch {top['epoch']}")
    right.set(xlabel="epoch", ylabel="PR-AUC", title="Validation PR-AUC")
    right.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curves.png", dpi=150)
    print(f"Figure saved: {RESULTS / 'learning_curves.png'}")


def latency_ms_per_1000(model, X, device, repeats=5):
    """Median time of a full prediction pass, in milliseconds per 1,000 flows."""
    model.to(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_scores(model, X)
        times.append(time.perf_counter() - start)
    return 1000 * np.median(times) / len(X) * 1000


def step5():
    """Choose the threshold on validation, then measure size and latency."""
    path = MODELS / "mlp.pt"
    if not path.exists():
        raise SystemExit("Run step 4 first: it saves the trained network.")
    saved = torch.load(path)
    X_val, y_val = load("val")
    model = MLP(X_val.shape[1])
    model.load_state_dict(saved["state"])
    model.eval()
    score = predict_scores(model, X_val)
    title("STEP 5. Operating threshold, chosen on validation (the test split stays closed)")
    # Compare three false-alarm budgets and the default threshold 0.5.
    benign, attack = int((y_val == 0).sum()), int((y_val == 1).sum())
    rows = []
    for label, threshold in [
        ("FPR <= 0.1%", select_threshold(y_val, score, 0.001)),
        ("FPR <= 0.5%", select_threshold(y_val, score, 0.005)),
        ("FPR <= 1%  (chosen)", select_threshold(y_val, score, MAX_FPR)),
        ("default 0.5", 0.5),
    ]:
        m = evaluate(y_val, score, threshold)
        rows.append(
            {
                "rule": label,
                "threshold": round(threshold, 4),
                "recall": round(m["Recall"], 4),
                "precision": round(m["Precision"], 4),
                "FPR": round(m["FPR"], 4),
                "missed attacks": round((1 - m["Recall"]) * attack),
                "false alarms": round(m["FPR"] * benign),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    chosen = float(select_threshold(y_val, score, MAX_FPR))
    print(f"\nValidation PR-AUC (threshold-free): {evaluate(y_val, score, chosen)['PR-AUC']:.4f}")
    print(f"Threshold locked for the test split: {chosen:.4f}")
    saved["threshold"] = chosen
    torch.save(saved, path)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "operating_points.csv", index=False)

    # Log-spaced thresholds: the useful range of a class-weighted model is close to zero.
    grid = np.unique(np.concatenate([np.geomspace(1e-4, 0.9999, 300), [chosen, 0.5]]))
    sweep = pd.DataFrame([{"threshold": t, **evaluate(y_val, score, t)} for t in grid])
    fig, ax = plt.subplots(figsize=(8, 4))
    for column in ["Recall", "Precision", "FPR"]:
        ax.plot(sweep["threshold"], sweep[column], label=column)
    ax.axvline(chosen, ls="--", color="grey", label=f"chosen {chosen:.3f}")
    ax.axvline(0.5, ls=":", color="black", label="0.5")
    ax.set_xscale("log")
    ax.set(
        xlabel="threshold (log scale)",
        title="Validation: recall, precision and FPR against the threshold",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "threshold_sweep.png", dpi=150)
    print(f"Figure saved: {RESULTS / 'threshold_sweep.png'}")

    # Cost of the model: size and prediction time on CPU and GPU.
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cpu = latency_ms_per_1000(model, X_val, "cpu")
    gpu = latency_ms_per_1000(model, X_val, "cuda") if DEVICE == "cuda" else float("nan")
    print(f"\nTrainable parameters: {n_params:,}")
    print(f"Inference per 1,000 flows: {cpu:.3f} ms on CPU, {gpu:.3f} ms on GPU")


def step6():
    """Ablation over 3 seeds: remove the skip connections or the cosine schedule."""
    config = load_config()
    title("STEP 6. Ablation: what do the skip connections and the cosine schedule give?")
    variants = {
        "residual + cosine (ours)": {},
        "no skip connections": {"residual": False},
        "constant learning rate": {"schedule": "constant"},
    }
    rows = []
    # Each variant changes one thing and is trained with the same seeds.
    for name, extra in variants.items():
        for seed in ABLATION_SEEDS:
            _, history, seconds = train(config, seed=seed, **extra)
            top = best_epoch(history)
            rows.append(
                {
                    "variant": name,
                    "seed": seed,
                    "val PR-AUC": top["val_pr_auc"],
                    "best epoch": top["epoch"],
                    "epochs run": len(history),
                    "train s": seconds,
                }
            )
            print(
                f"  {name:<26} seed {seed:<5} val PR-AUC {top['val_pr_auc']:.5f}  "
                f"best epoch {top['epoch']:>2}  epochs {len(history):>2}  {seconds:5.1f} s",
                flush=True,
            )
    runs = pd.DataFrame(rows)
    summary = runs.groupby("variant", sort=False).agg(
        mean=("val PR-AUC", "mean"),
        std=("val PR-AUC", "std"),
        best_epoch=("best epoch", "mean"),
        epochs=("epochs run", "mean"),
    )
    print("\nMean over 3 seeds:")
    print(summary.round(5).to_string())
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RESULTS / "ablation.csv", index=False)


STEPS = {"1": step1, "2": step2, "3": step3, "4": step4, "5": step5, "6": step6}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]]()
