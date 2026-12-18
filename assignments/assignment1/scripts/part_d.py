"""Part D in the terminal, one step at a time (for the report screenshots).

Usage, from the project root (Parts A, B and C must be finished):
    python scripts/part_d.py 1     # train the MLP with 3 seeds on the CPU (a few minutes)
    python scripts/part_d.py 2     # test split: all models, mean and std over seeds
    python scripts/part_d.py 3     # shift test: the unseen Friday DDoS capture
    python scripts/part_d.py 4     # confusion matrices and recall per attack class
    python scripts/part_d.py 5     # where the MLP errors are and what false alarms have in common
    python scripts/part_d.py 6     # error cases 1 and 2
    python scripts/part_d.py 7     # error cases 3 and 4

The thresholds were fixed on validation before this step; nothing is tuned on test or shift.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # write figures to files, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import evaluate, select_threshold  # noqa: E402
from src.mlp import MLP, predict_scores, train_mlp  # noqa: E402

PROCESSED = Path("data/processed")
MODELS = PROCESSED / "models"
RESULTS = Path("results/part_d")
SEEDS = [42, 1024, 2026]
MAIN_SEED = 42  # the seed shown in confusion matrices and error cases
ORDER = ["Logistic Regression", "HistGradientBoosting", "MLP"]
pd.set_option("display.width", 130, "display.max_columns", 14)


def title(text):
    """Print a header so each step is easy to find in the terminal."""
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def load(name):
    """One preprocessed split from Part A: X, y, label (attack type), minute."""
    path = PROCESSED / f"{name}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run Part A first.")
    return dict(np.load(path))


def load_mlp(seed):
    """Load the saved network of one seed with its threshold and training cost."""
    path = MODELS / f"mlp_seed{seed}.pt"
    if not path.exists():
        raise SystemExit("Run step 1 first: it trains and saves the three networks.")
    saved = torch.load(path)
    model = MLP(62)
    model.load_state_dict(saved["state"])
    return model.cpu().eval(), saved["threshold"], saved["train_s"], saved["epochs"]


def parameter_counts(logreg, trees, mlp):
    """Trainable parameters: weights for the linear model and the MLP, tree nodes for boosting."""
    return {
        "Logistic Regression": logreg["model"].coef_.size + 1,
        "HistGradientBoosting": sum(
            len(p.nodes) for stage in trees["model"]._predictors for p in stage
        ),
        "MLP": sum(p.numel() for p in mlp.parameters() if p.requires_grad),
    }


def all_models():
    """Every model as (name, seed, scoring function, locked threshold, train seconds)."""
    # The baselines and their thresholds were saved by Part B.
    logreg = joblib.load(MODELS / "logistic.joblib")
    trees = joblib.load(MODELS / "histgradientboosting.joblib")
    out = [
        (
            "Logistic Regression",
            0,
            lambda X: logreg["model"].predict_proba(X)[:, 1],
            logreg["threshold"],
            logreg["train_seconds"],
        ),
        (
            "HistGradientBoosting",
            0,
            lambda X: trees["model"].predict_proba(X)[:, 1],
            trees["threshold"],
            trees["train_seconds"],
        ),
    ]
    # One network per seed, each with its own validation threshold.
    for seed in SEEDS:
        model, threshold, seconds, _ = load_mlp(seed)
        out.append(("MLP", seed, lambda X, m=model: predict_scores(m, X), threshold, seconds))
    return out, parameter_counts(logreg, trees, load_mlp(SEEDS[0])[0])


def latency_ms_per_1000(predict, X, repeats=5):
    """Median time of a full prediction pass on the CPU, in milliseconds per 1,000 flows."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(X)
        times.append(time.perf_counter() - start)
    return 1000 * np.median(times) / len(X) * 1000


def evaluate_everything():
    """Score test and shift with every model; one row per model, seed and split."""
    models, n_params = all_models()
    data = {name: load(name) for name in ["test", "shift"]}
    rows, scores = [], {}
    # Every model scores both splits and gets the same metrics.
    for name, seed, predict, threshold, seconds in models:
        for split, part in data.items():
            score = predict(part["X"])
            scores[(name, seed, split)] = score
            row = {
                "model": name,
                "seed": seed,
                "split": split,
                **evaluate(part["y"], score, threshold),
                "ROC-AUC": roc_auc_score(part["y"], score),
                "train s": seconds,
                "parameters": n_params[name],
            }
            # Latency is measured once, on the test split, on the CPU.
            if split == "test":
                row["ms / 1000 flows"] = latency_ms_per_1000(predict, part["X"])
            rows.append(row)
    return pd.DataFrame(rows), scores, models


def summary_table(runs, split):
    """Mean over seeds (and std for the MLP); the baselines are deterministic."""
    part = runs[runs.split == split].drop(columns=["seed", "split"])
    mean = part.groupby("model").mean().loc[ORDER]
    std = part.groupby("model").std().loc[ORDER]
    table = {}
    # Format each cell: counts, seconds, or metrics (MLP with std over seeds).
    for name in ORDER:
        table[name] = {}
        for column in mean.columns:
            if np.isnan(mean.loc[name, column]):
                continue
            if column == "parameters":
                table[name][column] = f"{int(mean.loc[name, column]):,}"
            elif name == "MLP" and column not in ("train s", "ms / 1000 flows"):
                table[name][column] = f"{mean.loc[name, column]:.4f} ± {std.loc[name, column]:.4f}"
            elif column in ("train s", "ms / 1000 flows"):
                table[name][column] = f"{mean.loc[name, column]:.3f}"
            else:
                table[name][column] = f"{mean.loc[name, column]:.4f}"
    return pd.DataFrame(table)


def show_saved_seeds():
    """Print the table of the three saved networks without training them again."""
    val = load("val")
    rows = []
    for seed in SEEDS:
        model, threshold, seconds, epochs = load_mlp(seed)
        score = predict_scores(model, val["X"])
        rows.append(
            {
                "seed": seed,
                "epochs run": epochs,
                "val PR-AUC": round(float(average_precision_score(val["y"], score)), 6),
                "threshold": round(threshold, 4),
                "train s": round(seconds, 1),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nSaved run shown. To train the three networks again (about 25 minutes on the CPU):")
    print("python scripts/part_d.py 1 --retrain")


def step1():
    """Train the network with three seeds, or show the runs already saved."""
    title("STEP 1. Train the selected MLP with three seeds (CPU, like the baselines)")
    saved = all((MODELS / f"mlp_seed{seed}.pt").exists() for seed in SEEDS)
    if saved and "--retrain" not in sys.argv:
        return show_saved_seeds()
    config = json.loads((MODELS / "mlp_config.json").read_text(encoding="utf-8"))
    print("Setting from Part C:", config, "\n")
    train, val = load("train"), load("val")
    rows = []
    # Train on train, stop early on val, choose the threshold on val.
    for seed in SEEDS:
        model, history, seconds = train_mlp(
            train["X"], train["y"], val["X"], val["y"], seed=seed, device="cpu", **config
        )
        score = predict_scores(model, val["X"])
        threshold = select_threshold(val["y"], score)
        top = max(history, key=lambda e: e["val_pr_auc"])
        rows.append(
            {
                "seed": seed,
                "epochs run": len(history),
                "best epoch": top["epoch"],
                "val PR-AUC": round(top["val_pr_auc"], 6),
                "threshold": round(threshold, 4),
                "train s": round(seconds, 1),
            }
        )
        print("  ", rows[-1], flush=True)
        MODELS.mkdir(parents=True, exist_ok=True)
        # Keep weights, threshold and cost so later steps do not retrain.
        torch.save(
            {
                "state": model.cpu().state_dict(),
                "config": config,
                "threshold": threshold,
                "seed": seed,
                "train_s": seconds,
                "epochs": len(history),
            },
            MODELS / f"mlp_seed{seed}.pt",
        )
    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "seeds.csv", index=False)


def step2():
    """Score the test split once, with the thresholds locked on validation."""
    title("STEP 2. Test split (first and only use): thresholds locked on validation")
    runs, _, _ = evaluate_everything()
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RESULTS / "final_runs.csv", index=False)
    table = summary_table(runs, "test")
    table.to_csv(RESULTS / "test_table.csv")
    print(table.to_string())
    print("\nMLP: mean ± std over seeds 42, 1024, 2026. The baselines have one deterministic run.")


def step3():
    """Score the unseen Friday DDoS capture with the same thresholds."""
    title("STEP 3. Shift test: Friday DDoS capture (never seen, thresholds still locked)")
    runs, _, _ = evaluate_everything()
    table = summary_table(runs, "shift").drop(
        index=["train s", "ms / 1000 flows", "parameters"], errors="ignore"
    )
    table.to_csv(RESULTS / "shift_table.csv")
    print(table.to_string())
    shift = load("shift")
    print(
        f"\nShift slice: {len(shift['y']):,} flows, {shift['y'].mean():.1%} attacks "
        f"(PR-AUC of a model with no skill would be {shift['y'].mean():.2f})."
    )


def flagged_by_model(scores, models):
    """Boolean 'raised an alarm' array on test for the three models (MLP: main seed)."""
    thresholds = {(name, seed): threshold for name, seed, _, threshold, _ in models}
    chosen = {"Logistic Regression": 0, "HistGradientBoosting": 0, "MLP": MAIN_SEED}
    return (
        {
            name: scores[(name, seed, "test")] >= thresholds[(name, seed)]
            for name, seed in chosen.items()
        },
        chosen,
        thresholds,
    )


def step4():
    """Draw the confusion matrices and count flagged flows per class."""
    title("STEP 4. Confusion matrices and recall per class (MLP: seed 42)")
    _, scores, models = evaluate_everything()
    flagged, chosen, thresholds = flagged_by_model(scores, models)
    data = {name: load(name) for name in ["test", "shift"]}
    # Top row: test split. Bottom row: shift split. One column per model.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for row, split in enumerate(["test", "shift"]):
        for ax, (name, seed) in zip(axes[row], chosen.items(), strict=True):
            predicted = scores[(name, seed, split)] >= thresholds[(name, seed)]
            matrix = confusion_matrix(data[split]["y"], predicted)
            ConfusionMatrixDisplay(matrix, display_labels=["benign", "attack"]).plot(
                ax=ax, colorbar=False, values_format=",d"
            )
            ax.set_title(f"{name}, {split}")
    fig.tight_layout()
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "confusion_matrices.png", dpi=150)
    print(f"Figure saved: {RESULTS / 'confusion_matrices.png'}\n")
    # Share of flows flagged per class; for BENIGN this is the false-alarm rate.
    labels = data["test"]["label"]
    per_class = pd.DataFrame(
        {name: pd.Series(f).groupby(labels).mean() for name, f in flagged.items()}
    )
    per_class.insert(0, "flows", pd.Series(labels).value_counts())
    per_class.to_csv(RESULTS / "per_class_flagged.csv")
    print("Share of test flows flagged as attack, per class (BENIGN row = false alarm rate):")
    print(per_class.round(3).to_string())


def error_state():
    """Everything the error steps share: data, scores, thresholds, undo-scaling helpers."""
    _, scores, models = evaluate_everything()
    flagged, chosen, thresholds = flagged_by_model(scores, models)
    pre = joblib.load(PROCESSED / "preprocessor.joblib")
    scaler = pre["preprocessor"].named_steps["standardscaler"]
    test, train = load("test"), load("train")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "scores": scores,
        "flagged": flagged,
        "chosen": chosen,
        "thresholds": thresholds,
        "features": pre["features"],
        "scaler": scaler,
        "test": test,
        "train": train,
        "device": device,
        "train_tensor": torch.from_numpy(train["X"]).to(device),
    }


def raw_values(state, values):
    """Undo standardisation and the signed log transform to show real feature values."""
    z = values * state["scaler"].scale_ + state["scaler"].mean_
    return np.sign(z) * np.expm1(np.abs(z))


def error_groups(state):
    """Indices of missed attacks, false alarms and MLP/boosting disagreements."""
    test, flagged = state["test"], state["flagged"]
    attack = test["y"] == 1
    missed = np.flatnonzero(attack & ~flagged["MLP"])
    false_alarms = np.flatnonzero(~attack & flagged["MLP"])
    disagree = flagged["MLP"] != flagged["HistGradientBoosting"]
    return attack, missed, false_alarms, disagree


def step5():
    """Summarise where the MLP errs and what the false alarms have in common."""
    title("STEP 5. Where the MLP makes mistakes on test (seed 42)")
    state = error_state()
    test = state["test"]
    labels, minutes = test["label"], test["minute"]
    # Missed attacks by type, and the minutes with the most false alarms.
    attack, missed, false_alarms, disagree = error_groups(state)
    print(f"Attacks missed by the MLP: {len(missed):,} of {int(attack.sum()):,}")
    print(pd.Series(labels[missed]).value_counts().to_string())
    per_minute = pd.Series(minutes[false_alarms]).value_counts()
    print(
        f"\nFalse alarms: {len(false_alarms):,}; the 5 worst minutes hold "
        f"{per_minute.head(5).sum():,}:"
    )
    print(per_minute.head(5).to_string())
    print(f"\nMLP and boosting disagree on {int(disagree.sum())} test flows:")
    print(
        pd.crosstab(
            labels[disagree],
            np.where(state["flagged"]["MLP"][disagree], "only MLP flags", "only trees flag"),
        ).to_string()
    )
    # What the false alarms have in common (Section 6.6 of the report).
    features = state["features"]

    def column(name):
        """One feature of all test flows, converted back from the scaled value."""
        i = features.index(name)
        return np.expm1(
            np.abs(test["X"][:, i] * state["scaler"].scale_[i] + state["scaler"].mean_[i])
        )

    # A flow is without payload when it carries no bytes in both directions.
    empty = (column("Total Length of Fwd Packets") < 0.5) & (
        column("Total Length of Bwd Packets") < 0.5
    )
    benign = test["y"] == 0
    mlp_score = state["scores"][("MLP", MAIN_SEED, "test")]
    print(
        f"\nFalse alarms without payload: {int(empty[false_alarms].sum()):,} "
        f"of {len(false_alarms):,}; "
        f"share of all benign test flows without payload: {empty[benign].mean():.1%}"
    )
    print(
        f"False alarms with an MLP score below 0.5: {int((mlp_score[false_alarms] < 0.5).sum()):,}"
    )


def describe(state, index, heading):
    """One error case: model scores, nearest training flows, features far from benign."""
    test, train = state["test"], state["train"]
    x = test["X"][index]
    # Euclidean distance to all training flows; keep the 25 nearest.
    distance = torch.cdist(torch.from_numpy(x[None]).to(state["device"]), state["train_tensor"])[0]
    near = torch.topk(distance, 25, largest=False)
    neighbours = pd.Series(train["label"][near.indices.cpu().numpy()]).value_counts().to_dict()
    benign_median = np.median(train["X"][train["y"] == 0], axis=0)
    print(f"\n=== {heading}")
    print("true label:", test["label"][index], "| minute:", test["minute"][index])
    for name, seed in state["chosen"].items():
        score = state["scores"][(name, seed, "test")][index]
        threshold = state["thresholds"][(name, seed)]
        print(
            f"  {name:22} score {score:.5f}  threshold {threshold:.5f}  "
            f"flagged {score >= threshold}"
        )
    print(
        "  25 nearest train flows:",
        neighbours,
        "| nearest distance",
        round(float(near.values[0]), 3),
    )
    # The six features that differ most from a typical benign flow.
    top = np.argsort(-np.abs(x - benign_median))[:6]
    table = pd.DataFrame(
        {
            "flow": raw_values(state, x)[top],
            "benign median": raw_values(state, benign_median)[top],
            "scaled gap": (x - benign_median)[top],
        },
        index=[state["features"][i] for i in top],
    ).round(2)
    print(table.to_string())


def cases(state):
    """The four cases: missed attack, false alarm, model disagreement, rare class."""
    test = state["test"]
    labels, minutes = test["label"], test["minute"]
    mlp = state["scores"][("MLP", MAIN_SEED, "test")]
    trees = state["scores"][("HistGradientBoosting", 0, "test")]
    attack, missed, false_alarms, disagree = error_groups(state)
    # Pick the cases by a fixed rule, not by hand.
    rare = pd.Series(labels[missed]).value_counts().idxmax()
    pool_missed = missed[labels[missed] == rare]
    worst_minute = pd.Series(minutes[false_alarms]).value_counts().index[0]
    worst = false_alarms[minutes[false_alarms] == worst_minute]
    pool = (
        np.flatnonzero(disagree & attack) if (disagree & attack).any() else np.flatnonzero(disagree)
    )
    rare_flows = np.flatnonzero(labels == "Infiltration")
    return [
        (pool_missed[np.argmin(mlp[pool_missed])], f"Case 1: {rare} missed as BENIGN"),
        (worst[np.argmax(mlp[worst])], "Case 2: benign flow in the worst false-alarm minute"),
        (pool[np.argmax(np.abs(mlp - trees)[pool])], "Case 3: MLP and boosting disagree"),
        (
            rare_flows[np.argmin(mlp[rare_flows])],
            "Case 4: rare attack (Infiltration, lowest MLP score)",
        ),
    ]


def step6():
    """Print the missed attack and the false alarm in detail."""
    title("STEP 6. Error cases 1 and 2")
    state = error_state()
    for index, heading in cases(state)[:2]:
        describe(state, index, heading)


def step7():
    """Print the model disagreement and the rare-class miss in detail."""
    title("STEP 7. Error cases 3 and 4")
    state = error_state()
    for index, heading in cases(state)[2:]:
        describe(state, index, heading)


STEPS = {"1": step1, "2": step2, "3": step3, "4": step4, "5": step5, "6": step6, "7": step7}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]]()
