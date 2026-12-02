"""Run after `python -m src.train` (CI does both)."""
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.models import MODELS
from src.serve import app
from src.train import load_splits

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "artifacts" / "results.json").read_text())
client = TestClient(app)


@pytest.mark.parametrize("name", list(MODELS))
def test_models_output_one_score_per_digit(name):
    out = MODELS[name]()(torch.zeros(5, 1, 8, 8))
    assert out.shape == (5, 10)


def test_cnn_beats_the_baseline_on_held_out_data():
    m = RESULTS["models"]
    assert m["cnn"]["test_accuracy"] >= 0.98
    assert m["cnn"]["errors"] < m["logistic_regression"]["errors"]


def test_served_model_was_chosen_by_validation_not_test():
    m = RESULTS["models"]
    best_by_val = max(MODELS, key=lambda n: m[n]["val_accuracy"])
    assert RESULTS["served_model"] == best_by_val


def test_splits_are_stratified_and_cover_every_image():
    (_, ytr), (_, yva), (_, yte) = load_splits()
    assert (len(ytr), len(yva), len(yte)) == (1257, 270, 270)
    for y in (ytr, yva, yte):
        counts = np.bincount(y, minlength=10)
        assert counts.min() > 0
        # Stratified: every digit's share is within 1 point of 10%.
        assert np.all(np.abs(counts / len(y) - 0.10) < 0.01 + 1 / len(y))


def test_api_health_reports_the_served_model():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == RESULTS["served_model"]


def test_api_predictions_match_the_test_set():
    _, _, (X_test, y_test) = load_splits()
    correct = 0
    for x, y in zip(X_test, y_test):
        pixels = [int(round(v * 16)) for v in x]
        body = client.post("/predict", json={"pixels": pixels}).json()
        correct += body["digit"] == int(y)
        assert abs(sum(body["probabilities"]) - 1) < 1e-3
    assert correct / len(y_test) == pytest.approx(RESULTS["models"][RESULTS["served_model"]]["test_accuracy"], abs=1e-4)


@pytest.mark.parametrize("pixels", [[0] * 63, [0] * 65, [0] * 63 + [17], [0] * 63 + [-1]])
def test_api_rejects_bad_images(pixels):
    assert client.post("/predict", json={"pixels": pixels}).status_code == 422


def test_api_answers_fast():
    pixels = [0] * 64
    times = []
    for _ in range(200):
        start = time.perf_counter()
        client.post("/predict", json={"pixels": pixels})
        times.append((time.perf_counter() - start) * 1000)
    assert statistics.median(times) < 50
