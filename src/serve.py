"""FastAPI inference service for the trained digit classifier.

    uvicorn src.serve:app --port 8000

POST /predict  {"pixels": [64 integers, 0-16]}  ->  digit, confidence, probabilities
GET  /health   ->  served model and its test accuracy
"""
import json
import time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models import MODELS

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def load_model():
    results = json.loads((ARTIFACTS / "results.json").read_text())
    name = results["served_model"]
    model = MODELS[name]()
    model.load_state_dict(torch.load(ARTIFACTS / f"{name}.pt", weights_only=True))
    model.eval()
    return name, model, results["models"][name]["test_accuracy"]


MODEL_NAME, MODEL, TEST_ACCURACY = load_model()
app = FastAPI(title="Digit Classifier")


class Image(BaseModel):
    # An 8x8 grayscale digit, row by row, each pixel 0 (blank) to 16 (full ink).
    pixels: list[int] = Field(min_length=64, max_length=64)

    def tensor(self) -> torch.Tensor:
        return (torch.tensor(self.pixels, dtype=torch.float32) / 16.0).reshape(1, 1, 8, 8)


class Prediction(BaseModel):
    digit: int
    confidence: float
    probabilities: list[float]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_NAME, "test_accuracy": TEST_ACCURACY}


@app.post("/predict", response_model=Prediction)
def predict(image: Image) -> Prediction:
    if any(p < 0 or p > 16 for p in image.pixels):
        raise HTTPException(status_code=422, detail="each pixel must be between 0 and 16")
    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(MODEL(image.tensor()), dim=1)[0]
    latency = (time.perf_counter() - start) * 1000
    digit = int(probs.argmax())
    return Prediction(
        digit=digit,
        confidence=round(float(probs[digit]), 4),
        probabilities=[round(float(p), 4) for p in probs],
        latency_ms=round(latency, 3),
    )
