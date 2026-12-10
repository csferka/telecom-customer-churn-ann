"""Inference tests against the REAL saved artifacts in models/.

They are skipped (with a clear reason) when the model has not been trained yet.
"""
import numpy as np
import pytest

from src import config
from src.artifacts import artifact_paths
from src.data import load_clean
from src.predict import ChurnPredictor

pytestmark = pytest.mark.skipif(
    not artifact_paths()["model"].exists(), reason="No trained model in models/ - run `python -m src.train` first."
)


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


@pytest.fixture(scope="module")
def real_rows():
    return load_clean().sample(50, random_state=0)


def test_model_input_size_matches_preprocessor(predictor, real_rows):
    X = predictor.preprocessor.transform(real_rows[config.FEATURE_COLUMNS])
    assert X.shape[1] == predictor.model.input_shape[-1] == predictor.metadata["n_model_inputs"]


def test_probabilities_are_valid(predictor, real_rows):
    p = predictor.predict_proba(real_rows[config.FEATURE_COLUMNS])
    assert p.shape == (50,)
    assert np.all((p >= 0) & (p <= 1)) and np.all(np.isfinite(p))
    assert p.std() > 0.01  # a real model gives different outputs for different customers


def test_predict_one_matches_batch_path(predictor, real_rows):
    row = real_rows[config.FEATURE_COLUMNS].iloc[0].to_dict()
    single = predictor.predict_one(row)
    batch = predictor.predict_proba([row])[0]
    assert single.probability == pytest.approx(float(batch), abs=1e-6)
    assert single.risk in {"Low", "Medium", "High"}
    assert single.will_churn == (single.probability >= single.threshold)


def test_known_risk_profiles_are_ordered(predictor):
    """Sanity check with two textbook profiles. The model must rank the new,
    month-to-month, electronic-check fibre customer above the loyal two-year customer."""
    base = {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "PaperlessBilling": "Yes",
    }
    risky = dict(base, tenure=1, MonthlyCharges=95.0, TotalCharges=95.0, InternetService="Fiber optic",
                 **{c: "No" for c in config.INTERNET_DEPENDENT}, Contract="Month-to-month",
                 PaymentMethod="Electronic check")
    loyal = dict(base, tenure=70, MonthlyCharges=60.0, TotalCharges=4200.0, InternetService="DSL",
                 **{c: "Yes" for c in config.INTERNET_DEPENDENT}, Contract="Two year",
                 PaymentMethod="Bank transfer (automatic)")
    assert predictor.predict_one(risky).probability > predictor.predict_one(loyal).probability


def test_invalid_input_raises(predictor, real_rows):
    row = real_rows[config.FEATURE_COLUMNS].iloc[0].to_dict()
    row["Contract"] = "Lifetime"
    with pytest.raises(ValueError):
        predictor.predict_one(row)
