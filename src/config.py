"""Central configuration for the Customer Churn ANN project.

Every path is built from this file's location, so the code works no matter
which directory you launch Python, Jupyter, pytest or Streamlit from.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RAW_CSV_PATH = RAW_DATA_DIR / "Telco-Customer-Churn.csv"

MODEL_FILENAME = "churn_ann.keras"
PREPROCESSOR_FILENAME = "preprocessor.joblib"
BASELINE_FILENAME = "baseline_logreg.joblib"
METADATA_FILENAME = "metadata.json"

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
# Official IBM sample-data repository (HTTPS). The file is ~950 KB.
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
EXPECTED_ROWS = 7043
# SHA-256 of the file as downloaded on 2026-11-04. If IBM ever changes the
# file, the download will stop with a clear message instead of silently
# training on different data.
EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Services that only exist when the customer has internet service.
INTERNET_DEPENDENT = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# ----------------------------------------------------------------------------
# Experiment settings
# ----------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.15          # 15 % of all rows
VALIDATION_SIZE = 0.15    # 15 % of all rows (taken from the remaining 85 %)

HIDDEN_UNITS = (32, 16)
DROPOUT_RATE = 0.3
L2_STRENGTH = 1e-4
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10

# ----------------------------------------------------------------------------
# Decision rules (documented in README and shown in the UI)
# ----------------------------------------------------------------------------
# Predicted class: "Churn" when P(churn) >= CLASSIFICATION_THRESHOLD.
CLASSIFICATION_THRESHOLD = 0.50
# Risk bands on the churn probability p:
#   Low     : p <  0.30
#   Medium  : 0.30 <= p < 0.60
#   High    : p >= 0.60
RISK_THRESHOLDS = {"low_upper": 0.30, "medium_upper": 0.60}
