"""Measure inference latency of the served model through the API.

    python -m src.bench
"""
import statistics
import time

from fastapi.testclient import TestClient

from src.serve import app
from src.train import load_splits

N = 1000


def main() -> None:
    client = TestClient(app)
    _, _, (X_test, _) = load_splits()
    images = [[int(round(v * 16)) for v in x] for x in X_test]
    model_ms, total_ms = [], []
    for i in range(N):
        start = time.perf_counter()
        body = client.post("/predict", json={"pixels": images[i % len(images)]}).json()
        total_ms.append((time.perf_counter() - start) * 1000)
        model_ms.append(body["latency_ms"])
    q = lambda xs, p: statistics.quantiles(xs, n=100)[p - 1]
    print(f"{N} requests on CPU")
    print(f"model forward pass: median {statistics.median(model_ms):.3f} ms, p95 {q(model_ms, 95):.3f} ms")
    print(f"full API request:   median {statistics.median(total_ms):.2f} ms, p95 {q(total_ms, 95):.2f} ms")


if __name__ == "__main__":
    main()
