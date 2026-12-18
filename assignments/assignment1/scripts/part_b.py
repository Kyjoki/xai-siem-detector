"""Part B in the terminal, one step at a time (for the report screenshots).

Usage, from the project root (Part A must have saved data/processed/{train,val}.npz):
    python scripts/part_b.py 1     # the data both baselines get, and the class weights
    python scripts/part_b.py 2     # Logistic Regression: tune C on validation (about 4 min)
    python scripts/part_b.py 3     # gradient boosting: tune depth, leaf size, learning rate (5 min)
    python scripts/part_b.py 4     # both tuned models: threshold, metrics, train time, latency

Steps 2 and 3 save the best model; step 4 loads them. The test split is not used in Part B.
"""

import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import MAX_FPR, evaluate, select_threshold  # noqa: E402

# scikit-learn 1.10 announces that C will be replaced by alpha = 1 / C in version 1.14. The results
# are identical, and the report and the assignment use C, so we keep C and mute this one notice.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

PROCESSED = Path("data/processed")
MODELS = PROCESSED / "models"
pd.set_option("display.width", 110, "display.max_columns", 12)

# Search spaces. Every value is scored on validation PR-AUC; the best one is kept.
LOGREG_GRID = {"C": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
BOOSTING_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_depth": [6, None],
    "min_samples_leaf": [50, 500, 2000],
}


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


def tune(make_model, grid):
    """Fit one model per setting on train and score it on validation by PR-AUC."""
    X_train, y_train = load("train")
    X_val, y_val = load("val")
    rows, best = [], None
    # Try every combination; the clock measures only the fitting.
    for params in ParameterGrid(grid):
        model = make_model(**params)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({**params, "val PR-AUC": round(score, 5), "train s": round(seconds, 1)})
        print("  ", rows[-1], flush=True)
        if best is None or score > best[0]:
            best = (score, model, seconds, params)
    table = pd.DataFrame(rows).sort_values("val PR-AUC", ascending=False)
    print("\nRanked by validation PR-AUC:")
    print(table.to_string(index=False))
    print(f"\nSelected: {best[3]}  (val PR-AUC {best[0]:.5f})")
    return best


def save(name, model, seconds, params):
    """Save the model with its locked validation threshold (Part D reads the same files)."""
    X_val, y_val = load("val")
    threshold = select_threshold(y_val, model.predict_proba(X_val)[:, 1], MAX_FPR)
    MODELS.mkdir(parents=True, exist_ok=True)
    record = {"model": model, "threshold": threshold, "train_seconds": seconds, "params": params}
    joblib.dump(record, MODELS / name)


def step1():
    """Show the data both baselines get and the class weights."""
    X_train, y_train = load("train")
    X_val, y_val = load("val")
    title("STEP 1. Data for the baselines (same splits as the MLP)")
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
        print(f"{name:5}: {X.shape[0]:>9,} flows x {X.shape[1]} features, attacks {y.mean():.1%}")
    # class_weight="balanced" gives each class the weight n_samples / (2 * n_class).
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    print(f"\nclass_weight='balanced': benign = {weights[0]:.3f}, attack = {weights[1]:.3f}")
    print(
        f"One attack flow counts as much as {weights[1] / weights[0]:.1f} benign flows in the loss."
    )
    print("The test split is not loaded in Part B.")


def step2():
    """Tune Logistic Regression on validation and save the best model."""
    title("STEP 2. Logistic Regression: tune the regularisation strength C")

    def make(C):
        # lbfgs solver; class_weight balances benign and attack in the loss.
        return LogisticRegression(C=C, class_weight="balanced", max_iter=5000)

    _, model, seconds, params = tune(make, LOGREG_GRID)
    print(f"lbfgs iterations to converge: {int(model.n_iter_[0])}")
    save("logistic.joblib", model, seconds, params)


def step3():
    """Tune gradient boosting on validation and save the best model."""
    title("STEP 3. Histogram gradient boosting: tune depth, leaf size, learning rate")

    def make(**params):
        # early_stopping=False: the built-in version would hold out a random,
        # leaking slice of train. 200 trees, fixed seed for repeatable results.
        return HistGradientBoostingClassifier(
            class_weight="balanced", early_stopping=False, max_iter=200, random_state=42, **params
        )

    _, model, seconds, params = tune(make, BOOSTING_GRID)
    save("histgradientboosting.joblib", model, seconds, params)


def latency_ms_per_1000(model, X, repeats=5):
    """Median time of a full prediction pass, in milliseconds per 1,000 flows."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(X)
        times.append(time.perf_counter() - start)
    return 1000 * np.median(times) / len(X) * 1000


def step4():
    """Compare the two tuned baselines: metrics, threshold, training time, latency."""
    X_val, y_val = load("val")
    title("STEP 4. Tuned baselines on validation (threshold: max recall at FPR <= 1%)")
    # Both models are loaded from disk and judged by the same rule.
    results = {}
    for label, name in [
        ("Logistic Regression", "logistic.joblib"),
        ("Gradient boosting", "histgradientboosting.joblib"),
    ]:
        path = MODELS / name
        if not path.exists():
            raise SystemExit(f"{path} is missing: run step 2 and step 3 first.")
        saved = joblib.load(path)
        score = saved["model"].predict_proba(X_val)[:, 1]
        threshold = select_threshold(y_val, score, MAX_FPR)
        metrics = evaluate(y_val, score, threshold)
        results[label] = {
            "PR-AUC": f"{metrics['PR-AUC']:.4f}",
            "Recall": f"{metrics['Recall']:.2%}",
            "Precision": f"{metrics['Precision']:.2%}",
            "Macro F1": f"{metrics['Macro F1']:.4f}",
            "FPR": f"{metrics['FPR']:.2%}",
            "threshold": f"{threshold:.4f}",
            "train time, s": f"{saved['train_seconds']:.1f}",
            "ms / 1000 flows": f"{latency_ms_per_1000(saved['model'], X_val):.3f}",
        }
    print(pd.DataFrame(results).to_string())
    print("\nAll timings on the same CPU (Intel Core Ultra 7 155H).")


STEPS = {"1": step1, "2": step2, "3": step3, "4": step4}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]]()
