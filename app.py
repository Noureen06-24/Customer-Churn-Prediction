import os
import joblib
import pandas as pd
import streamlit as st

MODEL_FILE = "churn_model.pkl"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    return joblib.load(MODEL_FILE)

model = load_model()

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave a subscription-based service.")

if model is None:
    st.error("Model not found. First run: python generate_dataset.py, then python train_model.py")
    st.stop()

st.subheader("Enter customer details")
c1, c2, c3 = st.columns(3)

with c1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    partner = st.selectbox("Has partner?", ["Yes", "No"])
    dependents = st.selectbox("Has dependents?", ["Yes", "No"])

with c2:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", ["Yes", "No"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

with c3:
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer", "Credit card"
    ])
    monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    total = st.number_input("Total charges", min_value=0.0, max_value=20000.0,
                            value=float(monthly * tenure), step=10.0)

if st.button("Predict customer churn", type="primary"):
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "InternetService": internet,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    probability = float(model.predict_proba(customer)[0][1])
    prediction = int(probability >= 0.5)

    left, right = st.columns(2)
    with left:
        if prediction:
            st.error("⚠️ Prediction: Customer is likely to CHURN")
        else:
            st.success("✅ Prediction: Customer is likely to STAY")
    with right:
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.progress(probability)

    if probability >= 0.5:
        st.info("Suggested action: contact the customer, understand concerns, and consider suitable retention offers.")
    else:
        st.info("Suggested action: maintain service quality and continue regular customer engagement.")
