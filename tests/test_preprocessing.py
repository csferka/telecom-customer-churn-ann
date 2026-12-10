"""Preprocessing tests. These do not need a trained model."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import clean
from src.predict import risk_category, validate_customer
from src.preprocessing import build_preprocessor, category_options, split_data, transform


def make_raw(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """A tiny synthetic frame with the same schema as the raw CSV."""
    rng = np.random.default_rng(seed)
    yn = lambda: rng.choice(["Yes", "No"], n)  # noqa: E731
    internet = rng.choice(["DSL", "Fiber optic", "No"], n)
    phone = yn()
    df = pd.DataFrame({
        "customerID": [f"id{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": yn(), "Dependents": yn(),
        "tenure": rng.integers(0, 73, n),
        "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", yn()),
        "InternetService": internet,
        **{c: np.where(internet == "No", "No internet service", yn()) for c in config.INTERNET_DEPENDENT},
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": yn(),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], n),
        "MonthlyCharges": rng.uniform(18, 119, n).round(2),
        "Churn": np.array(["Yes", "No"] * (n // 2)),
    })
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "   # same quirk as the real CSV
    return df


def test_clean_handles_blank_total_charges_and_types():
    raw = make_raw()
    raw.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
    out = clean(raw)
    assert out["TotalCharges"].dtype.kind == "f"
    assert out.loc[0, "TotalCharges"] == 0.0
    assert set(out["SeniorCitizen"].unique()) <= {"Yes", "No"}
    assert set(out["Churn"].unique()) <= {0, 1}
    assert "customerID" not in out.columns
    assert out[config.FEATURE_COLUMNS].isna().sum().sum() == 0


def test_split_is_stratified_and_disjoint():
    df = clean(make_raw(200))
    s = split_data(df)
    assert sum(s.sizes().values()) == len(df)
    idx = [set(s.X_train.index), set(s.X_val.index), set(s.X_test.index)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    for y in (s.y_train, s.y_val, s.y_test):
        assert abs(y.mean() - 0.5) < 0.1


def test_preprocessor_fits_on_train_only_and_shapes_match():
    df = clean(make_raw(200))
    s = split_data(df)
    pre = build_preprocessor().fit(s.X_train)
    X_train, X_test = transform(pre, s.X_train), transform(pre, s.X_test)
    assert X_train.dtype == np.float32
    assert X_train.shape[1] == X_test.shape[1]
    # Standardised numeric columns have mean ~0 / std ~1 on TRAIN data only.
    assert np.allclose(X_train[:, :3].mean(axis=0), 0, atol=1e-5)
    assert np.allclose(X_train[:, :3].std(axis=0), 1, atol=1e-2)
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    assert np.allclose(scaler.mean_, s.X_train[config.NUMERIC_FEATURES].mean().to_numpy())


def test_unknown_category_does_not_crash():
    df = clean(make_raw(100))
    pre = build_preprocessor().fit(df[config.FEATURE_COLUMNS])
    row = df[config.FEATURE_COLUMNS].iloc[[0]].copy()
    row["PaymentMethod"] = "Cryptocurrency"
    assert transform(pre, row).shape == (1, transform(pre, df[config.FEATURE_COLUMNS]).shape[1])


@pytest.mark.parametrize("p,expected", [(0.0, "Low"), (0.29, "Low"), (0.30, "Medium"), (0.59, "Medium"), (0.60, "High"), (1.0, "High")])
def test_risk_category_thresholds(p, expected):
    assert risk_category(p) == expected


def test_validate_customer_catches_inconsistent_services():
    df = clean(make_raw(100))
    pre = build_preprocessor().fit(df[config.FEATURE_COLUMNS])
    opts = category_options(pre)
    good = df[config.FEATURE_COLUMNS].iloc[0].to_dict()
    assert validate_customer(good, opts) == []
    bad = dict(good, InternetService="No", OnlineSecurity="Yes")
    assert validate_customer(bad, opts)
    missing = dict(good)
    missing.pop("tenure")
    assert any("tenure" in e for e in validate_customer(missing, opts))
    negative = dict(good, MonthlyCharges=-5)
    assert any("MonthlyCharges" in e for e in validate_customer(negative, opts))
