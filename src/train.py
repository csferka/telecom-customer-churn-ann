"""End-to-end training script.

Run from inside the ANN folder:
    python -m src.train               # full training (~1 minute on a laptop CPU)
    python -m src.train --download-only
    python -m src.train --smoke       # 2 epochs, writes to outputs/smoke/ (does not touch models/)
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the script only saves figures to disk; no window needed
import matplotlib.pyplot as plt
import keras
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf

from . import config
from .artifacts import save_artifacts
from .data import download_dataset, load_clean
from .evaluate import (
    classification_metrics,
    metrics_table,
    permutation_importance,
    plot_confusion,
    plot_history,
    plot_roc,
)
from .model import build_ann, build_baseline, early_stopping
from .preprocessing import build_preprocessor, category_options, split_data, transform


def numeric_ranges(X: pd.DataFrame) -> dict:
    return {
        col: {"min": float(X[col].min()), "max": float(X[col].max()), "median": float(X[col].median())}
        for col in config.NUMERIC_FEATURES
    }


def build_metadata(df, splits, preprocessor, n_inputs, results, hist, importance, train_seconds) -> dict:
    """Everything the app needs to know about the trained model (saved as JSON)."""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"url": config.DATASET_URL, "sha256": config.EXPECTED_SHA256, "rows": int(len(df))},
        "split_sizes": splits.sizes(),
        "feature_columns": config.FEATURE_COLUMNS,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "category_options": category_options(preprocessor),
        "numeric_ranges": numeric_ranges(splits.X_train),
        "n_model_inputs": int(n_inputs),
        "classification_threshold": config.CLASSIFICATION_THRESHOLD,
        "risk_thresholds": config.RISK_THRESHOLDS,
        "epochs_trained": len(hist["loss"]),
        "train_seconds": round(train_seconds, 1),
        "metrics": results,
        "permutation_importance": importance.to_dict(orient="records"),
        "versions": {
            "python": platform.python_version(), "tensorflow": tf.__version__,
            "keras": keras.__version__, "scikit_learn": sklearn.__version__, "numpy": np.__version__,
        },
    }


def run(epochs: int = config.MAX_EPOCHS, models_dir: Path = config.MODELS_DIR,
        outputs_dir: Path = config.OUTPUTS_DIR, importance_repeats: int = 5) -> dict:
    keras.utils.set_random_seed(config.SEED)  # seeds Python, NumPy and TensorFlow
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    download_dataset()
    df = load_clean()
    splits = split_data(df)
    print("Split sizes:", splits.sizes())

    preprocessor = build_preprocessor().fit(splits.X_train)      # fit on TRAIN only
    X_train = transform(preprocessor, splits.X_train)
    X_val = transform(preprocessor, splits.X_val)
    X_test = transform(preprocessor, splits.X_test)
    print("Feature matrix shape:", X_train.shape)

    baseline = build_baseline().fit(X_train, splits.y_train)

    model = build_ann(n_features=X_train.shape[1])
    start = time.time()
    history = model.fit(
        X_train, splits.y_train,
        validation_data=(X_val, splits.y_val),
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stopping()],
        verbose=2,
    )
    train_seconds = time.time() - start
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    def ann_proba(X):
        return model.predict(X, verbose=0).ravel()

    results = {
        "validation": {
            "logistic_regression": classification_metrics(splits.y_val, baseline.predict_proba(X_val)[:, 1]),
            "ann": classification_metrics(splits.y_val, ann_proba(X_val)),
        },
        "test": {
            "logistic_regression": classification_metrics(splits.y_test, baseline.predict_proba(X_test)[:, 1]),
            "ann": classification_metrics(splits.y_test, ann_proba(X_test)),
        },
    }
    print("\nTest metrics:\n", metrics_table(results["test"]))

    importance = permutation_importance(
        lambda X_raw: ann_proba(transform(preprocessor, X_raw)), splits.X_test, splits.y_test,
        n_repeats=importance_repeats,
    )
    importance.to_csv(outputs_dir / "permutation_importance.csv", index=False)

    plot_history(hist, outputs_dir / "learning_curves.png")
    plot_confusion(results["test"]["ann"]["confusion_matrix"], "ANN - test set", outputs_dir / "confusion_matrix_test.png")
    plot_roc(
        {"ANN": (splits.y_test, ann_proba(X_test)),
         "Logistic regression": (splits.y_test, baseline.predict_proba(X_test)[:, 1])},
        outputs_dir / "roc_curve_test.png",
    )

    plt.close("all")
    metadata = build_metadata(df, splits, preprocessor, X_train.shape[1], results, hist, importance, train_seconds)
    paths = save_artifacts(model, preprocessor, baseline, metadata, models_dir)
    (outputs_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (outputs_dir / "history.json").write_text(json.dumps(hist))
    print("\nSaved:", *[str(p) for p in paths.values()], sep="\n  ")
    return {"metadata": metadata, "history": hist, "paths": paths}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the customer churn ANN.")
    parser.add_argument("--download-only", action="store_true", help="Only download the dataset.")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-epoch run into outputs/smoke/.")
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    args = parser.parse_args()

    if args.download_only:
        print("Dataset at:", download_dataset())
        return
    if args.smoke:
        smoke_dir = config.OUTPUTS_DIR / "smoke"
        run(epochs=2, models_dir=smoke_dir / "models", outputs_dir=smoke_dir, importance_repeats=1)
        return
    run(epochs=args.epochs)


if __name__ == "__main__":
    main()
