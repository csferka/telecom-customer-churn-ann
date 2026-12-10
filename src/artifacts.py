"""Saving and loading everything the app needs at prediction time."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import keras

from . import config


class ArtifactsMissingError(FileNotFoundError):
    """Raised when the trained model or preprocessing files are not found."""


TRAIN_HINT = (
    "Train the model first, from inside the ANN folder:\n"
    "    python -m src.train\n"
    "or run every cell of notebooks/01_customer_churn_ann.ipynb."
)


def artifact_paths(models_dir: Path = config.MODELS_DIR) -> dict[str, Path]:
    models_dir = Path(models_dir)
    return {
        "model": models_dir / config.MODEL_FILENAME,
        "preprocessor": models_dir / config.PREPROCESSOR_FILENAME,
        "baseline": models_dir / config.BASELINE_FILENAME,
        "metadata": models_dir / config.METADATA_FILENAME,
    }


def save_artifacts(model, preprocessor, baseline, metadata: dict, models_dir: Path = config.MODELS_DIR) -> dict[str, Path]:
    paths = artifact_paths(models_dir)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    model.save(paths["model"])                       # architecture + weights + optimizer state
    joblib.dump(preprocessor, paths["preprocessor"])  # the FITTED ColumnTransformer
    joblib.dump(baseline, paths["baseline"])
    paths["metadata"].write_text(json.dumps(metadata, indent=2))
    return paths


def load_artifacts(models_dir: Path = config.MODELS_DIR, with_baseline: bool = False) -> dict:
    """Load the saved model + preprocessor + metadata.

    Security note: joblib/pickle files can execute code when loaded. Only load
    files that you created yourself with this project's training code.
    """
    paths = artifact_paths(models_dir)
    required = ["model", "preprocessor", "metadata"] + (["baseline"] if with_baseline else [])
    missing = [str(paths[k]) for k in required if not paths[k].exists()]
    if missing:
        raise ArtifactsMissingError("Missing trained artifacts:\n  " + "\n  ".join(missing) + "\n\n" + TRAIN_HINT)
    loaded = {
        "model": keras.models.load_model(paths["model"]),
        "preprocessor": joblib.load(paths["preprocessor"]),
        "metadata": json.loads(paths["metadata"].read_text()),
    }
    if with_baseline:
        loaded["baseline"] = joblib.load(paths["baseline"])
    return loaded
