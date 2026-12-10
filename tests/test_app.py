"""Headless UI tests using Streamlit's official AppTest runner.

AppTest executes app.py exactly like a browser session would, so this checks
that the app starts without import errors and that clicking the button runs
real inference with the saved model.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.artifacts import artifact_paths
from src.predict import ChurnPredictor

APP = str(Path(__file__).resolve().parents[1] / "app.py")
needs_model = pytest.mark.skipif(not artifact_paths()["model"].exists(), reason="Train the model first.")


@needs_model
def test_app_starts_and_predicts_real_value():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    assert at.title is not None
    # Set a high-risk profile and click the button.
    at.number_input(key="tenure").set_value(2)
    at.number_input(key="monthly").set_value(99.0)
    at.selectbox(key="contract").set_value("Month-to-month")
    at.selectbox(key="internet").set_value("Fiber optic")
    at.selectbox(key="payment").set_value("Electronic check")
    at.button(key="predict").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    page = " ".join(m.value for m in at.markdown)
    assert "Churn probability" in page and "Risk category" in page

    # The number shown must equal what the real model returns for the same input.
    customer = {
        "tenure": 2.0, "MonthlyCharges": 99.0, "TotalCharges": 198.0, "gender": "Female",
        "SeniorCitizen": "No", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }
    expected = ChurnPredictor().predict_one(customer).probability
    assert f"{expected:.1%}" in page


def test_app_shows_training_hint_when_model_missing(tmp_path, monkeypatch):
    import src.config as cfg
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("No trained model" in w.value for w in at.warning)
