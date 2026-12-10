"""Train/validation/test splitting and the feature preprocessing pipeline.

The golden rule: every statistic used to transform the data (means, standard
deviations, the list of categories) is learned from the TRAINING split only.
Validation and test rows are transformed with those frozen statistics, exactly
as a brand-new customer will be transformed inside the Streamlit app.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.X_train), "validation": len(self.X_val), "test": len(self.X_test)}


def split_data(df: pd.DataFrame, seed: int = config.SEED) -> Splits:
    """Stratified 70 / 15 / 15 split.

    ``stratify`` keeps the churn rate (~26.5 %) the same in all three parts,
    so no split is accidentally easier or harder than the others.
    """
    X = df[config.FEATURE_COLUMNS]
    y = df[config.TARGET_COLUMN].to_numpy().astype("float32")
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed
    )
    # VALIDATION_SIZE is a fraction of the *full* dataset, so rescale it.
    val_fraction_of_temp = config.VALIDATION_SIZE / (1.0 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction_of_temp, stratify=y_temp, random_state=seed
    )
    return Splits(X_train, X_val, X_test, y_train, y_val, y_test)


def build_preprocessor() -> ColumnTransformer:
    """Numeric columns -> impute median -> standardise (mean 0, std 1).
    Categorical columns -> impute most frequent -> one-hot encode.

    ``handle_unknown="ignore"`` means an unseen category at prediction time
    becomes an all-zero one-hot block instead of crashing the app.
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def transform(preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    """Apply a *fitted* preprocessor and return a float32 matrix for Keras."""
    return preprocessor.transform(X[config.FEATURE_COLUMNS]).astype("float32")


def category_options(preprocessor: ColumnTransformer) -> dict[str, list[str]]:
    """Categories learned by the fitted one-hot encoder (used to build the UI)."""
    encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    return {
        col: [str(v) for v in cats]
        for col, cats in zip(config.CATEGORICAL_FEATURES, encoder.categories_)
    }
