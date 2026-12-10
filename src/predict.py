"""Inference for a single customer (or a batch) using the saved artifacts.

The exact same objects produced during training are used here:
    raw input dict -> clean() -> fitted ColumnTransformer -> saved ANN -> P(churn)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .artifacts import load_artifacts
from .data import clean
from .preprocessing import transform


def risk_category(probability: float, thresholds: dict = config.RISK_THRESHOLDS) -> str:
    if probability < thresholds["low_upper"]:
        return "Low"
    if probability < thresholds["medium_upper"]:
        return "Medium"
    return "High"


def validate_customer(customer: dict, category_options: dict[str, list[str]]) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    errors: list[str] = []
    for col in config.FEATURE_COLUMNS:
        if col not in customer or customer[col] is None or (isinstance(customer[col], str) and not customer[col].strip()):
            errors.append(f"'{col}' is required.")
    if errors:
        return errors
    for col in config.NUMERIC_FEATURES:
        try:
            value = float(customer[col])
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a number.")
            continue
        if not np.isfinite(value) or value < 0:
            errors.append(f"'{col}' must be a non-negative number.")
    for col, allowed in category_options.items():
        if str(customer[col]) not in allowed:
            errors.append(f"'{col}' must be one of {allowed}, got '{customer[col]}'.")
    if errors:
        return errors
    # Business-logic consistency (these combinations never occur in the data).
    if customer["PhoneService"] == "No" and customer["MultipleLines"] != "No phone service":
        errors.append("MultipleLines must be 'No phone service' when PhoneService is 'No'.")
    if customer["PhoneService"] == "Yes" and customer["MultipleLines"] == "No phone service":
        errors.append("MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'.")
    for col in config.INTERNET_DEPENDENT:
        no_internet = customer["InternetService"] == "No"
        if no_internet != (customer[col] == "No internet service"):
            errors.append(f"'{col}' must be 'No internet service' exactly when InternetService is 'No'.")
    if float(customer["TotalCharges"]) + 1e-9 < 0:
        errors.append("TotalCharges cannot be negative.")
    return errors


@dataclass
class ChurnPrediction:
    probability: float
    label: str
    will_churn: bool
    risk: str
    threshold: float


class ChurnPredictor:
    def __init__(self, models_dir: Path = config.MODELS_DIR):
        loaded = load_artifacts(models_dir)
        self.model = loaded["model"]
        self.preprocessor = loaded["preprocessor"]
        self.metadata = loaded["metadata"]
        self.threshold = float(self.metadata.get("classification_threshold", config.CLASSIFICATION_THRESHOLD))
        self.risk_thresholds = self.metadata.get("risk_thresholds", config.RISK_THRESHOLDS)
        self.category_options = self.metadata["category_options"]

    def to_frame(self, customers: list[dict] | pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(customers) if not isinstance(customers, pd.DataFrame) else customers.copy()
        for col in config.NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        if "SeniorCitizen" in df and df["SeniorCitizen"].dtype != object:
            df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
        return clean(df)[config.FEATURE_COLUMNS]

    def predict_proba(self, customers: list[dict] | pd.DataFrame) -> np.ndarray:
        X = transform(self.preprocessor, self.to_frame(customers))
        return self.model.predict(X, verbose=0).ravel()

    def predict_one(self, customer: dict) -> ChurnPrediction:
        errors = validate_customer(customer, self.category_options)
        if errors:
            raise ValueError("Invalid customer input:\n- " + "\n- ".join(errors))
        p = float(self.predict_proba([customer])[0])
        will_churn = p >= self.threshold
        return ChurnPrediction(
            probability=p,
            label="Likely to churn" if will_churn else "Likely to stay",
            will_churn=will_churn,
            risk=risk_category(p, self.risk_thresholds),
            threshold=self.threshold,
        )
