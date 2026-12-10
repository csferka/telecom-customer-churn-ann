# Telecom Customer Churn Prediction with an ANN

Predict whether a telecom customer will leave ("churn") with a fully connected neural network
(TensorFlow/Keras), compared against a logistic-regression baseline, with a Streamlit UI that
uses the real trained model.

## Folder structure

```
telecom-customer-churn-ann/
├── app.py                         Streamlit UI (loads saved artifacts, never trains)
├── requirements.txt
├── pytest.ini
├── .streamlit/config.toml         light theme shared by the three course apps
├── notebooks/
│   ├── 01_customer_churn_ann.ipynb   teaching notebook (14 chapters, executed with outputs)
│   └── ANSWERS.md                    answers to every chapter's questions/exercises
├── src/
│   ├── config.py          paths, dataset URL + SHA-256, hyper-parameters, decision thresholds
│   ├── data.py            download (HTTPS + checksum), load, deterministic cleaning
│   ├── preprocessing.py   stratified 70/15/15 split, ColumnTransformer (impute, scale, one-hot)
│   ├── model.py           logistic-regression baseline, Keras ANN, early stopping
│   ├── evaluate.py        metrics, learning curves, confusion matrix, ROC, permutation importance
│   ├── artifacts.py       save/load model + preprocessor + metadata
│   ├── predict.py         input validation, ChurnPredictor, risk categories
│   ├── train.py           end-to-end training script
│   └── ui_style.py        minimal UI components
├── tests/                 preprocessing, real-model inference, headless UI tests
├── data/raw/              Telco-Customer-Churn.csv (downloaded; git-ignored)
├── models/                churn_ann.keras, preprocessor.joblib, baseline_logreg.joblib, metadata.json
└── outputs/               learning_curves.png, confusion_matrix_test.png, roc_curve_test.png, metrics.json, ...
```

## Setup

Python 3.11 is recommended (TensorFlow 2.16.2 supports 3.9–3.12).

**Option A — existing conda environment on this Mac (already prepared):**
```bash
conda activate ml-tf
cd telecom-customer-churn-ann
```
All packages from `requirements.txt` were installed into `ml-tf`, and the environment
was registered as the Jupyter kernel **"Python 3.11 (ml-tf)"**.

**Option B — fresh virtual environment (macOS / Linux):**
```bash
  cd telecom-customer-churn-ann
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ml-tf --display-name "Python 3.11 (ml-tf)"
```
**Windows (PowerShell):**
```powershell
cd telecom-customer-churn-ann
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name ml-tf --display-name "Python 3.11 (ml-tf)"
```

## Run the notebook

```bash
cd telecom-customer-churn-ann
python -m notebook notebooks/01_customer_churn_ann.ipynb    # uses the Jupyter of the active environment
```
Select the kernel **Python 3.11 (ml-tf)** and run all cells (≈3–5 min on a laptop CPU).
The notebook downloads the data, explains every step, trains the model and **saves the artifacts
the app uses** (Chapter 13).

## Train from the command line (alternative to the notebook)

```bash
cd telecom-customer-churn-ann
python -m src.train --download-only   # only fetch the CSV (≈1 MB)
python -m src.train                   # full training (≈20 s training, ≈1 min total)
python -m src.train --smoke           # 2-epoch smoke test into outputs/smoke/ (does not touch models/)
```

## Start the UI

```bash
cd telecom-customer-churn-ann
python -m streamlit run app.py
```
Open the URL Streamlit prints (usually http://localhost:8501). If no trained model exists, the app
shows the exact command to train one instead of predicting.

### Testing the UI with sample input
| Field | High-risk example | Low-risk example |
|---|---|---|
| Tenure | 2 | 70 |
| Monthly charges | 99 | 60 |
| Contract | Month-to-month | Two year |
| Internet service | Fiber optic | DSL |
| Payment method | Electronic check | Bank transfer (automatic) |
| Online security / Tech support | off | on |

Click **Predict Churn**. You get the predicted class, the churn probability, a probability bar, the
risk category and a plain-language explanation. The numbers come from the saved network — the
automated test `tests/test_app.py` checks that the percentage shown equals the model's output.

## Decision rules (documented, configurable in `src/config.py`)
* **Predicted class:** "Likely to churn" when P(churn) ≥ **0.50**.
* **Risk category:** Low < 0.30 ≤ Medium < 0.60 ≤ High.
* The "which inputs matter" panel shows **permutation importance** computed on the test set — a global
  property of the model, not an explanation of an individual prediction.

## Results (real run, seed 42, held-out test set of 1 057 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.808 | 0.658 | 0.571 | 0.612 | 0.850 |
| ANN 46-32-16-1 (dropout, L2, early stopping) | 0.794 | 0.635 | 0.521 | 0.573 | 0.845 |

Validation ROC-AUC: baseline 0.830, ANN 0.828. **The ANN does not beat the baseline on this small,
mostly linear tabular dataset** — an honest and common result, discussed in notebook Chapter 12.
The notebook also shows a deliberately oversized unregularised network overfitting
(validation loss rising from 0.445 to 2.06). Numbers may differ slightly on other machines.

## Tests

```bash
cd telecom-customer-churn-ann
python -m pytest -q
```
* `tests/test_preprocessing.py` — cleaning, stratified disjoint splits, scaler fitted on train only,
  unknown categories, risk thresholds, input validation (no model needed).
* `tests/test_inference.py` — real saved model: input size, valid probabilities, single vs batch
  consistency, sensible ranking of a risky vs loyal profile (skipped if not trained).
* `tests/test_app.py` — Streamlit `AppTest`: app starts, the button produces the real model's
  probability, and a missing model shows the training hint.

## Concepts to master before presenting
Numerical vs categorical features · missing values · train/validation/test & data leakage ·
one-hot encoding & standardisation · tensor shapes `(batch, 46)` · neuron = weights·inputs + bias ·
ReLU vs sigmoid · forward propagation · binary cross-entropy · backpropagation (chain rule, `p − y`) ·
gradient descent, Adam & learning rate · epochs, batches (155 steps/epoch) · over-/underfitting,
dropout, L2, early stopping · accuracy vs precision/recall/F1/ROC-AUC on imbalanced data ·
threshold trade-off · permutation importance · why the preprocessor must be saved with the model.

## Dataset and licence
IBM *Telco Customer Churn* sample dataset (7 043 fictional customers), from
<https://github.com/IBM/telco-customer-churn-on-icp4d> (file pinned by SHA-256 in `src/config.py`).
The repository is licensed under the **Apache License 2.0**; IBM provides the data as sample data for demos and education. Limitations: a single fictional provider;
predictions reflect statistical associations, not causes; fairness across groups (gender, senior
citizens) has not been assessed.
