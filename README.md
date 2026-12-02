# Digit Classifier (PyTorch)

Trains a small convolutional neural network in PyTorch to recognize handwritten digits, compares it with a classical baseline and an MLP on the same held-out data, and serves the best model behind a FastAPI inference API.

## Results

Data: scikit-learn's handwritten digits dataset (1,797 8x8 grayscale images, digits 0–9). It ships with scikit-learn, so nothing needs to be downloaded. The split is stratified 70 / 15 / 15: 1,257 train, 270 validation, 270 test.

| Model | Parameters | Test accuracy | Test macro F1 | Test errors (of 270) |
|---|---|---|---|---|
| Logistic regression (baseline) | 650 | 97.41% | 0.9737 | 7 |
| MLP (PyTorch) | 9,610 | 97.41% | 0.9742 | 7 |
| **Small CNN (PyTorch)** | **38,282** | **98.52%** | **0.9847** | **4** |

The CNN makes **43% fewer errors** than the baseline (4 vs. 7). It's chosen for serving by **validation** accuracy (98.15%), never by test accuracy, so the test score stays an honest estimate.

**Error analysis.** The hardest digit for every model is **8**. The CNN's worst per-class F1 is 0.92, on 8, and the MLP's top confusion is 8 misread as 1 (3 times). The full confusions for each model are in `artifacts/results.json`.

**Inference latency** (`python -m src.bench`, 1,000 requests on a 2-core CPU):

| | Median | p95 |
|---|---|---|
| Model forward pass | 0.51 ms | 0.70 ms |
| Full API request | 2.88 ms | 4.05 ms |

Every run is deterministic: seeds are fixed and `torch.use_deterministic_algorithms(True)` is on, so retraining reproduces the same numbers.

## How it works

- **`src/models.py`**: an MLP (64 → 128 → 10, with dropout) and a small CNN (two 3×3 conv layers with 16 and 32 channels, max-pooling, then a 64-unit classifier).
- **`src/train.py`**: trains each PyTorch model with Adam and cross-entropy for up to 60 epochs, with **early stopping** after 8 epochs without validation improvement, and keeps the best epoch's weights. It reports test accuracy, macro F1, the worst digit and the top confusions, then saves weights and `results.json`.
- **`src/serve.py`**: a FastAPI app. `POST /predict` takes 64 pixel values (0–16) and returns the digit, its confidence, all 10 probabilities and the model's latency. Bad input (wrong length, or pixels outside 0–16) gets a `422`. `GET /health` reports the served model.
- **`src/bench.py`**: measures latency through the API.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m src.train                  # about 15 seconds on a laptop CPU
python -m pytest -q                  # 12 tests
python -m src.bench                  # latency
uvicorn src.serve:app --port 8000    # then open http://localhost:8000/docs
```

Example request:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"pixels": [0,0,5,13,9,1,0,0,0,0,13,15,10,15,5,0,0,3,15,2,0,11,8,0,0,4,12,0,0,8,8,0,0,5,8,0,0,9,8,0,0,4,11,0,1,12,7,0,0,2,14,5,10,12,0,0,0,0,6,13,10,0,0,0]}'
```

## Tests

12 tests (`tests/test_classifier.py`):

- **Models:** both output 10 scores per image.
- **Accuracy:** the CNN reaches at least 98% on held-out data and beats the baseline.
- **Model selection:** the served model was chosen by validation accuracy, not test accuracy.
- **Data splits:** sizes are correct, and every digit is represented proportionally in train, validation and test.
- **API:** `/health` works; predictions over the whole test set match the offline accuracy exactly; 4 kinds of bad input are rejected; median latency stays under 50 ms.

CI retrains the models and runs every test on each push.
