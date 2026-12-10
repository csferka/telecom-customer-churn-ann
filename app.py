"""Customer Churn Prediction - Streamlit UI.

Run from inside the ANN folder:
    python -m streamlit run app.py

The app never trains anything. It loads the artifacts written by
`python -m src.train` (or the notebook) and runs real inference with them.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.artifacts import ArtifactsMissingError  # noqa: E402
from src.predict import ChurnPredictor, validate_customer  # noqa: E402
from src.ui_style import (  # noqa: E402
    badge, inject_css, note, page_header, prob_bars, result_card, section_label,
)

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")
inject_css()
page_header("Customer Churn Prediction", "Predict whether a customer may leave the service.")


@st.cache_resource(show_spinner="Loading trained model…")
def load_predictor(models_dir: str) -> ChurnPredictor:
    # Cached: the model is loaded once per server process, not on every click.
    return ChurnPredictor(Path(models_dir))


try:
    predictor = load_predictor(str(config.MODELS_DIR))
except ArtifactsMissingError as exc:
    st.warning("No trained model found, so predictions are unavailable.")
    st.code(str(exc), language="text")
    st.stop()
except Exception as exc:  # corrupted file, version mismatch, ...
    st.error(f"The trained model could not be loaded: {exc}")
    st.info("Re-train it from the ANN folder with:  python -m src.train")
    st.stop()

meta = predictor.metadata
opts = predictor.category_options
ranges = meta["numeric_ranges"]


def yes_no(flag: bool) -> str:
    return "Yes" if flag else "No"


# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
col_account, col_services, col_profile = st.columns(3, gap="large")

with col_account:
    section_label("Account")
    tenure = st.number_input("Customer tenure (months)", min_value=0, max_value=120, value=12, step=1, key="tenure",
                             help=f"Training data range: {ranges['tenure']['min']:.0f}–{ranges['tenure']['max']:.0f} months.")
    monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=0.5, key="monthly",
                              help=f"Training data range: ${ranges['MonthlyCharges']['min']:.2f}–${ranges['MonthlyCharges']['max']:.2f}.")
    auto_total = st.toggle("Estimate total charges as tenure × monthly", value=True, key="auto_total")
    if auto_total:
        total = round(float(tenure) * float(monthly), 2)
        st.number_input("Total charges ($)", value=total, disabled=True)
    else:
        total = st.number_input("Total charges ($)", min_value=0.0, max_value=50000.0, value=840.0, step=10.0, key="total")
    contract = st.selectbox("Contract type", opts["Contract"], key="contract")
    payment = st.selectbox("Payment method", opts["PaymentMethod"], key="payment")
    paperless = st.toggle("Paperless billing", value=True, key="paperless")

with col_services:
    section_label("Services")
    phone = st.toggle("Phone service", value=True, key="phone")
    multiple_lines = st.toggle("Multiple lines", value=False, key="multiple_lines", disabled=not phone)
    internet = st.selectbox("Internet service", opts["InternetService"], key="internet")
    has_internet = internet != "No"
    service_labels = {
        "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection", "TechSupport": "Tech support",
        "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    }
    services = {}
    for col, label in service_labels.items():
        flag = st.toggle(label, value=False, key=col, disabled=not has_internet)
        services[col] = yes_no(flag) if has_internet else "No internet service"
    if not has_internet:
        note("Internet add-ons are unavailable without internet service.")

with col_profile:
    section_label("Customer profile")
    gender = st.selectbox("Gender", opts["gender"], key="gender")
    senior = st.toggle("Senior citizen (65+)", value=False, key="senior")
    partner = st.toggle("Has a partner", value=False, key="partner")
    dependents = st.toggle("Has dependents", value=False, key="dependents")

customer = {
    "tenure": float(tenure),
    "MonthlyCharges": float(monthly),
    "TotalCharges": float(total),
    "gender": gender,
    "SeniorCitizen": yes_no(senior),
    "Partner": yes_no(partner),
    "Dependents": yes_no(dependents),
    "PhoneService": yes_no(phone),
    "MultipleLines": (yes_no(multiple_lines) if phone else "No phone service"),
    "InternetService": internet,
    **services,
    "Contract": contract,
    "PaperlessBilling": yes_no(paperless),
    "PaymentMethod": payment,
}

st.write("")
predict_clicked = st.button("Predict Churn", type="primary", key="predict")

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
if predict_clicked:
    errors = validate_customer(customer, opts)
    if errors:
        st.error("Please fix the following before predicting:\n\n- " + "\n- ".join(errors))
        st.stop()

    warnings = []
    for col, value in (("tenure", tenure), ("MonthlyCharges", monthly)):
        lo, hi = ranges[col]["min"], ranges[col]["max"]
        if not lo <= value <= hi:
            warnings.append(f"{col} = {value} is outside the training range ({lo:g}–{hi:g}); the model is extrapolating.")
    if not auto_total and tenure > 0 and total < monthly:
        warnings.append("Total charges are lower than one month of charges — please double-check the values.")
    for w in warnings:
        st.warning(w)

    with st.spinner("Running the neural network…"):
        result = predictor.predict_one(customer)

    p = result.probability
    tone = {"Low": "success", "Medium": "warning", "High": "danger"}[result.risk]
    bar_color = {"Low": "#16a34a", "Medium": "#d97706", "High": "#dc2626"}[result.risk]

    st.write("")
    section_label("Result")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        result_card("Predicted class", result.label,
                    f"Churn if probability ≥ {result.threshold:.0%}", tone="danger" if result.will_churn else "success")
    with c2:
        result_card("Churn probability", f"{p:.1%}", "Model output (sigmoid)", tone="accent")
    with c3:
        result_card("Risk category", result.risk, "", tone=tone,
                    extra_html=f'<div style="margin-top:.4rem">{badge(result.risk + " risk", tone)}</div>')

    prob_bars([("Probability of churn", p, bar_color), ("Probability of staying", 1 - p, "#9ca3af")])

    rt = predictor.risk_thresholds
    meaning = {
        "Low": "Customers with a profile like this one rarely left in the historical data. No special action is suggested.",
        "Medium": "This profile sits in a grey zone. It may be worth checking in with the customer or reviewing their plan.",
        "High": "Customers with a profile like this one frequently left in the historical data. A retention offer may be worthwhile.",
    }[result.risk]
    st.markdown(
        f"**What this means:** the trained network estimates a **{p:.0%}** chance that this customer will "
        f"cancel the service. {meaning}"
    )
    note(f"Risk bands: Low < {rt['low_upper']:.0%} ≤ Medium < {rt['medium_upper']:.0%} ≤ High. "
         "A probability is an estimate learned from past customers, not a certainty.")

    with st.expander("Which inputs matter most overall? (permutation importance)"):
        st.caption(
            "Measured on the held-out test set by shuffling one input at a time and recording how much the "
            "model's ROC-AUC drops. This describes the model in general — it does NOT explain this one prediction."
        )
        imp = meta.get("permutation_importance", [])[:8]
        if imp:
            top = max(r["auc_drop_mean"] for r in imp) or 1.0
            prob_bars([(r["feature"], max(r["auc_drop_mean"], 0) / top, "#2563eb") for r in imp])
            note("Bars are scaled relative to the most important feature.")

st.divider()
test_m = meta["metrics"]["test"]["ann"]
note(
    f"Model: fully connected ANN ({meta['n_model_inputs']} inputs after encoding) · trained "
    f"{meta['created_utc'][:10]} · test set ({test_m['n']} customers): accuracy {test_m['accuracy']:.1%}, "
    f"ROC-AUC {test_m['roc_auc']:.3f}, recall {test_m['recall']:.1%}. Dataset: IBM Telco Customer Churn (sample data)."
)
