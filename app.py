from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_model.joblib"

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

if not MODEL_PATH.exists():
    st.error("Model artifact not found. Run `python train_model.py` before starting the app.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.title("Customer Churn Prediction")
st.write(
    "Enter a customer's profile to estimate the probability that they will leave "
    "the service."
)

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has a partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        phone_service = st.selectbox("Phone service", ["No", "Yes"])

    with col2:
        multiple_lines = st.selectbox(
            "Multiple lines",
            ["No", "Yes", "No phone service"],
        )
        internet_service = st.selectbox(
            "Internet service",
            ["DSL", "Fiber optic", "No"],
        )
        online_security = st.selectbox(
            "Online security",
            ["No", "Yes", "No internet service"],
        )
        online_backup = st.selectbox(
            "Online backup",
            ["No", "Yes", "No internet service"],
        )
        device_protection = st.selectbox(
            "Device protection",
            ["No", "Yes", "No internet service"],
        )
        tech_support = st.selectbox(
            "Tech support",
            ["No", "Yes", "No internet service"],
        )

    with col3:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"],
        )
        streaming_movies = st.selectbox(
            "Streaming movies",
            ["No", "Yes", "No internet service"],
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
        )
        paperless_billing = st.selectbox("Paperless billing", ["No", "Yes"])
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly charges",
            min_value=0.0,
            max_value=500.0,
            value=70.0,
            step=1.0,
        )
        total_charges = st.number_input(
            "Total charges",
            min_value=0.0,
            max_value=20_000.0,
            value=monthly_charges * tenure,
            step=10.0,
        )

    submitted = st.form_submit_button("Predict churn", use_container_width=True)

if submitted:
    customer = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )

    probability = float(model.predict_proba(customer)[0][1])
    will_churn = probability >= 0.5

    left, right = st.columns(2)
    with left:
        st.metric(
            "Churn probability",
            f"{probability:.1%}",
        )
    with right:
        if will_churn:
            st.error("Predicted result: Customer is likely to churn")
        else:
            st.success("Predicted result: Customer is likely to stay")

    st.caption(
        "This prediction is a decision-support estimate and should be combined "
        "with customer context and a retention strategy."
    )
