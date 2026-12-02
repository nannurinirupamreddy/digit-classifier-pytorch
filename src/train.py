"""Train and evaluate digit classifiers, then save the best model.

Compares a scikit-learn baseline with two PyTorch models on the same
stratified train / validation / test split, picks each model's best epoch
by validation accuracy (early stopping), and reports test metrics plus a
per-class error analysis.

    python -m src.train
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import MODELS, count_params

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MAX_EPOCHS = 60
PATIENCE = 8  # stop after this many epochs with no validation improvement


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def load_splits():
    """70% train, 15% validation, 15% test, stratified so every digit is balanced."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)  # pixels 0-16 -> 0-1
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=SEED)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def to_images(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(X).reshape(-1, 1, 8, 8)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(to_images(X)).argmax(dim=1).numpy()


def train_model(name: str, train, val) -> tuple[nn.Module, dict]:
    set_seed()
    model = MODELS[name]()
    loader = DataLoader(
        TensorDataset(to_images(train[0]), torch.from_numpy(train[1])),
        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state, best_epoch, stale = -1.0, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            optimizer.step()

        val_acc = accuracy_score(val[1], predict(model, val[0]))
        if val_acc > best_acc:
            best_acc, best_epoch, stale = val_acc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "epochs_run": epoch, "val_accuracy": round(best_acc, 4)}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    # The most common mistakes: (true digit, predicted digit, count), off-diagonal only.
    off = [(int(t), int(p), int(cm[t, p])) for t in range(10) for p in range(10) if t != p and cm[t, p] > 0]
    off.sort(key=lambda e: -e[2])
    per_class = f1_score(y_true, y_pred, average=None, labels=list(range(10)))
    return {
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "errors": int((y_true != y_pred).sum()),
        "worst_class": {"digit": int(per_class.argmin()), "f1": round(float(per_class.min()), 4)},
        "top_confusions": [{"true": t, "predicted": p, "count": c} for t, p, c in off[:3]],
    }


def main() -> dict:
    train, val, test = load_splits()
    results = {"data": {"train": len(train[1]), "val": len(val[1]), "test": len(test[1])}, "models": {}}

    baseline = LogisticRegression(max_iter=2000, random_state=SEED).fit(train[0], train[1])
    results["models"]["logistic_regression"] = {"params": int(baseline.coef_.size + baseline.intercept_.size),
                                                **evaluate(test[1], baseline.predict(test[0]))}

    ARTIFACTS.mkdir(exist_ok=True)
    for name in MODELS:
        model, info = train_model(name, train, val)
        results["models"][name] = {"params": count_params(model), **info, **evaluate(test[1], predict(model, test[0]))}
        torch.save(model.state_dict(), ARTIFACTS / f"{name}.pt")

    # Pick the model to serve by validation accuracy, never by test accuracy.
    best = max(MODELS, key=lambda n: results["models"][n]["val_accuracy"])
    results["served_model"] = best
    (ARTIFACTS / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
