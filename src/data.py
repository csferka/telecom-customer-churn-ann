"""Download, load and clean the IBM Telco Customer Churn dataset."""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from . import config

REQUIRED_COLUMNS = [config.ID_COLUMN, *config.FEATURE_COLUMNS, config.TARGET_COLUMN]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(dest: Path = config.RAW_CSV_PATH, force: bool = False) -> Path:
    """Download the CSV over HTTPS into ``data/raw``.

    The file is written to a temporary location first and only moved into
    place after it has been validated, so a broken download never leaves a
    half-written CSV behind.
    """
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", dir=dest.parent) as tmp:
        tmp_path = Path(tmp.name)
    try:
        request = urllib.request.Request(config.DATASET_URL, headers={"User-Agent": "churn-ann-course-project"})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp_path, "wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256_of(tmp_path)
        if actual != config.EXPECTED_SHA256:
            raise ValueError(
                "Downloaded file checksum does not match the expected value.\n"
                f"  expected {config.EXPECTED_SHA256}\n  actual   {actual}\n"
                "The upstream file may have changed. Inspect it before training."
            )
        df = pd.read_csv(tmp_path)
        validate_raw(df)
        shutil.move(str(tmp_path), dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest


def validate_raw(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    if len(df) != config.EXPECTED_ROWS:
        raise ValueError(f"Expected {config.EXPECTED_ROWS} rows, found {len(df)}.")


def load_raw(path: Path = config.RAW_CSV_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download it with:  python -m src.train --download-only"
        )
    df = pd.read_csv(path)
    validate_raw(df)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic cleaning rules (they learn nothing from the data, so they
    can safely be applied before the train/test split).

    1. ``TotalCharges`` is stored as text and contains 11 blank strings. All of
       them belong to customers with ``tenure == 0`` (they have not been billed
       yet), so the blank is converted to NaN and then to 0.0.
    2. ``SeniorCitizen`` is stored as 0/1 while every other yes/no column uses
       "Yes"/"No". We convert it so all binary flags are treated the same way.
    3. The target ``Churn`` ("Yes"/"No") becomes 1/0.
    4. ``customerID`` is an identifier, not a behaviour, so it is dropped.
    """
    df = df.copy()
    # errors="coerce" turns the blank strings " " into NaN instead of crashing.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    new_customers = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_customers, "TotalCharges"] = 0.0
    if df["SeniorCitizen"].dtype != object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    if config.TARGET_COLUMN in df.columns and df[config.TARGET_COLUMN].dtype == object:
        df[config.TARGET_COLUMN] = (df[config.TARGET_COLUMN].str.strip() == "Yes").astype(int)
    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])
    return df


def load_clean(path: Path = config.RAW_CSV_PATH) -> pd.DataFrame:
    return clean(load_raw(path))
