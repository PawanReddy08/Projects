from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------

@st.cache_resource
def load_model():
    BASE_DIR = Path(__file__).resolve().parent

    model_path = BASE_DIR / "models" / "fraud_model.pkl"
    threshold_path = BASE_DIR / "models" / "threshold.pkl"

    model = joblib.load(model_path)
    threshold = joblib.load(threshold_path)

    return model, threshold
model,threshold=load_model()

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #2563eb;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 16px;
    }

    .result-card {
        padding: 20px;
        border-radius: 12px;
        background-color: #1e293b;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="main-title">💳 Credit Card Fraud Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Powered Transaction Risk Analysis</div>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("About the Project")

st.sidebar.write("""
This application uses an XGBoost classifier
to identify potentially fraudulent transactions.
""")

st.sidebar.metric("Model", "XGBoost")
st.sidebar.metric("Decision Threshold", f"{threshold:.4f}")

# -------------------------------
# INPUT SECTION
# -------------------------------

st.subheader("Transaction Details")

st.info(
    "Enter the transaction features below. "
    "V1–V28 are PCA-transformed features from the original dataset."
)

with st.form("transaction_form"):

    col1, col2 = st.columns(2)

    input_data = {}

    with col1:
        input_data["Time"] = st.number_input(
            "Transaction Time",
            min_value=0.0,
            value=0.0
        )

        input_data["Amount"] = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=100.0
        )

    with col2:
        st.write("Transaction feature inputs")

        for feature in [f"V{i}" for i in range(1, 15)]:
            input_data[feature] = st.number_input(
                feature,
                value=0.0,
                key=feature
            )

    st.write("Additional PCA features")

    cols = st.columns(3)

    for i, feature in enumerate(
        [f"V{i}" for i in range(15, 29)]
    ):
        with cols[i % 3]:
            input_data[feature] = st.number_input(
                feature,
                value=0.0,
                key=feature
            )

    submitted = st.form_submit_button(
        "Analyze Transaction",
        use_container_width=True
    )

# -------------------------------
# PREDICTION
# -------------------------------



if submitted:

    input_df = pd.DataFrame([input_data])

    # Validate inputs
    if input_df.isnull().any().any():
        st.error("Missing values are not allowed.")

    elif not np.isfinite(input_df.to_numpy()).all():
        st.error("Invalid numerical values detected.")

    elif input_df["Time"].iloc[0] < 0:
        st.error("Transaction time cannot be negative.")

    elif input_df["Amount"].iloc[0] < 0:
        st.error("Transaction amount cannot be negative.")

    else:
        # Feature engineering
        input_df["Hour"] = (
            input_df["Time"] // 3600
        ) % 24

        input_df["Log_Amount"] = np.log1p(
            input_df["Amount"]
        )

        # Match training feature order
        input_df = input_df[model.feature_names_in_]

        # Prediction
        probability = model.predict_proba(input_df)[0][1]

        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%"
            )

        st.progress(float(probability))

        if prediction == 1:
            st.error("⚠️ Potential Fraud Detected!")
        else:
            st.success("✅ Transaction Classified as Legitimate")

        st.caption(
            "This is a machine learning prediction, "
            "not a confirmed fraud determination."
        )
