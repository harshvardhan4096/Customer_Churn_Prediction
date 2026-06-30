import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ============================================
# Load Saved Files
# ============================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(
    os.path.join(BASE_DIR, "model", "churn_model.pkl")
)

scaler = joblib.load(
    os.path.join(BASE_DIR, "model", "scaler.pkl")
)

model_columns = joblib.load(
    os.path.join(BASE_DIR, "model", "model_columns.pkl")
)

# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# Custom CSS
# ============================================

st.markdown("""
<style>

.main{
    padding-top:1rem;
}

div.stButton > button{
    width:100%;
    height:3em;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
}

h1,h2,h3{
    color:#1f77b4;
}

</style>
""", unsafe_allow_html=True)

# ============================================
# Sidebar
# ============================================

st.sidebar.title("📊 Customer Churn Prediction")

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 Model Information")

st.sidebar.success("🏆 Best Model: Logistic Regression")

st.sidebar.info("📈 Accuracy: 80.38%")

st.sidebar.markdown("---")

st.sidebar.subheader("📝 About")

st.sidebar.write("""
This application predicts whether a telecom customer is likely to **Churn** using Machine Learning.

**Dataset:** IBM Telco Customer Churn Dataset
""")

st.sidebar.markdown("---")

st.sidebar.subheader("👨‍💻 Developer")

st.sidebar.write("**Harsh Vardhan Chaudhary**")

# ============================================
# Main Page
# ============================================

st.title("📊 Customer Churn Prediction using Machine Learning")

st.markdown("""
Predict whether a telecom customer is likely to **Churn** based on customer information.

The application uses a trained **Logistic Regression** model selected after comparing multiple Machine Learning algorithms.
""")

# ============================================
# Model Comparison Table
# ============================================

comparison_df = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Gradient Boosting",
        "Random Forest",
        "Support Vector Machine",
        "Extra Trees",
        "XGBoost",
        "K-Nearest Neighbors",
        "Decision Tree"
    ],
    "Accuracy (%)": [
        80.38,
        79.53,
        78.82,
        78.68,
        77.40,
        77.11,
        75.34,
        71.64
    ]
})

with st.expander("📈 View Model Comparison"):

    st.write(
        "The following machine learning algorithms were trained and evaluated on the IBM Telco Customer Churn dataset."
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.success("🏆 Logistic Regression achieved the best performance and was selected for deployment.")

st.markdown("---")

st.header("📝 Customer Information")

# ============================================
# Create Two Columns
# ============================================

col1, col2 = st.columns(2)
# ============================================
# Customer Inputs
# ============================================

with col1:

    st.subheader("👤 Personal Details")

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    SeniorCitizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    Partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    Dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

    st.markdown("---")

    st.subheader("📞 Phone Services")

    PhoneService = st.selectbox(
        "Phone Service",
        ["No", "Yes"]
    )

    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    st.markdown("---")

    st.subheader("🌐 Internet Services")

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )

    OnlineBackup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )

    DeviceProtection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

with col2:

    st.subheader("🎬 Additional Services")

    TechSupport = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )

    st.markdown("---")

    st.subheader("💳 Subscription Details")

    Contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    PaperlessBilling = st.selectbox(
        "Paperless Billing",
        ["No", "Yes"]
    )

    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ]
    )

    st.markdown("---")

    st.subheader("💰 Billing Information")

    tenure = st.slider(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    MonthlyCharges = st.slider(
        "Monthly Charges ($)",
        min_value=18.0,
        max_value=120.0,
        value=70.0,
        step=0.5
    )

    TotalCharges = round(
        tenure * MonthlyCharges,
        2
    )

    st.success(
        f"💰 Estimated Total Charges : ${TotalCharges}"
    )

# ============================================
# Create DataFrame
# ============================================

input_df = pd.DataFrame(
    np.zeros((1, len(model_columns))),
    columns=model_columns
)

# ============================================
# Numerical Features
# ============================================

input_df["SeniorCitizen"] = SeniorCitizen
input_df["tenure"] = tenure
input_df["MonthlyCharges"] = MonthlyCharges
input_df["TotalCharges"] = TotalCharges

# ============================================
# Encode Categorical Features
# ============================================

if gender == "Male":
    input_df["gender_Male"] = 1

if Partner == "Yes":
    input_df["Partner_Yes"] = 1

if Dependents == "Yes":
    input_df["Dependents_Yes"] = 1

if PhoneService == "Yes":
    input_df["PhoneService_Yes"] = 1

if MultipleLines == "Yes":
    input_df["MultipleLines_Yes"] = 1
elif MultipleLines == "No phone service":
    input_df["MultipleLines_No phone service"] = 1

if InternetService == "Fiber optic":
    input_df["InternetService_Fiber optic"] = 1
elif InternetService == "No":
    input_df["InternetService_No"] = 1

if OnlineSecurity == "Yes":
    input_df["OnlineSecurity_Yes"] = 1
elif OnlineSecurity == "No internet service":
    input_df["OnlineSecurity_No internet service"] = 1

if OnlineBackup == "Yes":
    input_df["OnlineBackup_Yes"] = 1
elif OnlineBackup == "No internet service":
    input_df["OnlineBackup_No internet service"] = 1

if DeviceProtection == "Yes":
    input_df["DeviceProtection_Yes"] = 1
elif DeviceProtection == "No internet service":
    input_df["DeviceProtection_No internet service"] = 1

if TechSupport == "Yes":
    input_df["TechSupport_Yes"] = 1
elif TechSupport == "No internet service":
    input_df["TechSupport_No internet service"] = 1

if StreamingTV == "Yes":
    input_df["StreamingTV_Yes"] = 1
elif StreamingTV == "No internet service":
    input_df["StreamingTV_No internet service"] = 1

if StreamingMovies == "Yes":
    input_df["StreamingMovies_Yes"] = 1
elif StreamingMovies == "No internet service":
    input_df["StreamingMovies_No internet service"] = 1

if Contract == "One year":
    input_df["Contract_One year"] = 1
elif Contract == "Two year":
    input_df["Contract_Two year"] = 1

if PaperlessBilling == "Yes":
    input_df["PaperlessBilling_Yes"] = 1

if PaymentMethod == "Credit card (automatic)":
    input_df["PaymentMethod_Credit card (automatic)"] = 1
elif PaymentMethod == "Electronic check":
    input_df["PaymentMethod_Electronic check"] = 1
elif PaymentMethod == "Mailed check":
    input_df["PaymentMethod_Mailed check"] = 1

# ============================================
# Scale Features
# ============================================

scaled_input = scaler.transform(input_df)
# ============================================
# Prediction Section
# ============================================

st.markdown("---")
st.subheader("🔍 Prediction")

if st.button("🚀 Predict Customer Churn"):

    # Prediction
    prediction = model.predict(scaled_input)[0]

    # Prediction Probability
    probability = model.predict_proba(scaled_input)[0]

    stay_probability = probability[0] * 100
    churn_probability = probability[1] * 100

    st.markdown("---")
    st.subheader("📊 Prediction Result")

    # -------------------------
    # Prediction Text
    # -------------------------

    if prediction == 1:
        prediction_text = "Customer Will Churn"
        prediction_icon = "⚠️"
    else:
        prediction_text = "Customer Will Stay"
        prediction_icon = "✅"

    # -------------------------
    # Risk Level
    # -------------------------

    if churn_probability >= 70:
        risk = "HIGH"
    elif churn_probability >= 40:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    st.success(f"# {prediction_icon} {prediction_text}")

    # -------------------------
    # KPI Cards
    # -------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Prediction", prediction_text)

    with col2:
        if prediction == 1:
            st.metric("Churn Probability", f"{churn_probability:.2f}%")
        else:
            st.metric("Stay Probability", f"{stay_probability:.2f}%")

    with col3:
        st.metric("Risk Level", risk)

    st.markdown("---")

    # -------------------------
    # Confidence Scores
    # -------------------------

    st.subheader("📈 Confidence Score")

    st.write("Stay Probability")
    st.progress(min(int(stay_probability), 100))
    st.write(f"**{stay_probability:.2f}%**")

    st.write("")

    st.write("Churn Probability")
    st.progress(min(int(churn_probability), 100))
    st.write(f"**{churn_probability:.2f}%**")

    st.markdown("---")

    # -------------------------
    # Risk Level
    # -------------------------

    st.subheader("🚦 Risk Level")

    if risk == "LOW":
        st.success("🟢 LOW RISK")
    elif risk == "MEDIUM":
        st.warning("🟡 MEDIUM RISK")
    else:
        st.error("🔴 HIGH RISK")

    st.markdown("---")

    # -------------------------
    # Prediction Summary
    # -------------------------

    st.subheader("📋 Prediction Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Gender",
            "Senior Citizen",
            "Partner",
            "Dependents",
            "Internet Service",
            "Contract",
            "Tenure",
            "Monthly Charges",
            "Estimated Total Charges"
        ],
        "Value": [
            gender,
            SeniorCitizen,
            Partner,
            Dependents,
            InternetService,
            Contract,
            tenure,
            f"${MonthlyCharges:.2f}",
            f"${TotalCharges:.2f}"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # -------------------------
    # Model Information
    # -------------------------

    st.info("""
### 🤖 Model Information

**Selected Model:** Logistic Regression

**Accuracy:** 80.38%

The model was selected after comparing:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Support Vector Machine
- Gradient Boosting
- Extra Trees
- XGBoost
""")