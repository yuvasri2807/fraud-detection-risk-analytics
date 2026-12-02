
import sys
from pathlib import Path

import streamlit as st


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_transaction


# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide"
)


# Custom styling
st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #2563EB;
}
.subtitle {
    color: gray;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


# Dashboard heading
st.markdown(
    '<p class="main-title">💳 Fraud Detection & Financial Risk Analytics</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Based Credit Card Fraud Detection</p>',
    unsafe_allow_html=True
)

st.divider()


# Project information
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Machine Learning Model", "Random Forest")

with col2:
    st.metric("Optimized Threshold", "0.40")

with col3:
    st.metric("Detection Type", "Binary Classification")


st.divider()


# Transaction input form
st.subheader("🔍 Transaction Details")

st.write(
    "Enter the transaction details below to check whether "
    "the transaction is genuine or fraudulent."
)


with st.form("transaction_form"):

    st.subheader("Basic Transaction Information")

    col1, col2 = st.columns(2)

    with col1:
        time_value = st.number_input(
            "Transaction Time",
            min_value=0.0,
            value=0.0
        )

    with col2:
        amount_value = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=100.0
        )

    transaction_data = {
        "Time": time_value,
        "Amount": amount_value
    }

    st.subheader("Anonymized Transaction Features")

    st.caption(
        "Enter V1 to V28 values. These are anonymized "
        "features from the original credit card dataset."
    )

    with st.expander("Enter V1 to V14", expanded=True):

        columns = st.columns(2)

        for i in range(1, 15):

            with columns[(i - 1) % 2]:

                transaction_data[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    key=f"v{i}"
                )

    with st.expander("Enter V15 to V28"):

        columns = st.columns(2)

        for i in range(15, 29):

            with columns[(i - 15) % 2]:

                transaction_data[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    key=f"v{i}"
                )

    submitted = st.form_submit_button(
        "Predict Transaction",
        use_container_width=True
    )


# Prediction result
if submitted:

    try:

        result = predict_transaction(transaction_data)

        st.divider()

        st.subheader("📊 Prediction Result")

        probability = result["fraud_probability"]

        col1, col2 = st.columns(2)

        with col1:

            if result["prediction"] == 1:

                st.error("🚨 Fraudulent Transaction")

            else:

                st.success("✅ Genuine Transaction")

        with col2:

            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

        st.write("Fraud Probability")

        st.progress(probability)

        st.caption(
            f"Classification threshold: {result['threshold']:.2f}"
        )

        if result["prediction"] == 1:

            st.warning(
                "This transaction has been flagged for potential fraud. "
                "Further verification is recommended."
            )

        else:

            st.info(
                "This transaction was classified as genuine by the model."
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# Footer
st.divider()

st.caption(
    "Fraud Detection & Financial Risk Analytics | "
    "Built using Python, Scikit-learn, SHAP and Streamlit"
)
