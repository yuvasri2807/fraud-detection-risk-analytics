
import sys
import joblib
from pathlib import Path

import streamlit as st


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
MODEL_PATH = PROJECT_ROOT / "model" / "fraud_model.pkl"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_transaction

saved_data = joblib.load(MODEL_PATH)

MODEL_NAME = saved_data["model_name"]
THRESHOLD = saved_data["threshold"]


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FraudGuard | Risk Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROFESSIONAL DASHBOARD CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F7F8FC;
    color: #20243A;
    font-family: 'Inter', sans-serif;
}

/* FIX TOP SPACING */

[data-testid="stHeader"] {
    background: transparent;
    height: 0rem;
}

[data-testid="stAppViewBlockContainer"] {
    padding-top: 0rem !important;
}

.block-container {
    max-width: 1250px !important;
    padding: 0.5rem 2rem 2rem 2rem !important;
    margin-top: 0rem !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #211638;
    width: 235px !important;
    min-width: 235px !important;
}

[data-testid="stSidebar"] > div:first-child {
    background: #211638;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 1rem 1rem !important;
}

[data-testid="stSidebar"] * {
    color: #F5F1FA;
    font-size: 12px;
}

[data-testid="stSidebar"] h1 {
    font-size: 21px !important;
    font-weight: 800;
}

[data-testid="stSidebar"] h3 {
    font-size: 13px !important;
    color: #C7B7DF;
}

.sidebar-caption {
    color: #B9A8D0;
    font-size: 9px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.sidebar-info {
    color: #D5CBE3;
    font-size: 11px;
    line-height: 1.8;
}

/* MAIN HEADING */

.main-heading {
    color: #211638;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -0.7px;
    line-height: 1.5;
    margin: 0;
    padding: 5px 0;
}

.main-subheading {
    color: #77768A;
    font-size: 12px;
    margin-bottom: 18px;
}

/* METRIC CARDS */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E8E8F0;
    border-radius: 12px;
    padding: 16px;
    min-height: 90px;
    box-shadow: 0 3px 12px rgba(35, 25, 65, 0.035);
}

.metric-label {
    color: #858397;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
}

.metric-value {
    color: #28203F;
    font-size: 18px;
    font-weight: 750;
    margin-top: 9px;
}

/* SECTION HEADINGS */

.section-heading {
    color: #29213F;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 4px;
}

.section-description {
    color: #858397;
    font-size: 11px;
    margin-bottom: 15px;
}

/* FORM */

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E8E8F0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stForm"] h3 {
    font-size: 14px;
    color: #29213F;
}

[data-testid="stWidgetLabel"] p {
    color: #48465B;
    font-size: 11px;
    font-weight: 600;
}

[data-testid="stNumberInput"] input {
    font-size: 12px;
}

[data-testid="stExpander"] {
    background: #FAFAFD;
    border: 1px solid #ECEAF2;
    border-radius: 8px;
}

/* BUTTONS */

.stFormSubmitButton button {
    background: #593A83;
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 700;
    padding: 10px;
}

.stFormSubmitButton button:hover {
    background: #42275F;
    color: white;
    border: none;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #9693A5;
    font-size: 10px;
    padding-top: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 💳 FraudGuard")

    st.markdown(
        '<div class="sidebar-caption">'
        'FINANCIAL RISK ANALYTICS'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### PROJECT OVERVIEW")

    st.markdown(
        """
        <div class="sidebar-info">
        Machine learning based credit card
        fraud detection and transaction
        risk monitoring.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### MODEL DETAILS")

    st.markdown(
        f"""
        <div class="sidebar-info">
        <b>Algorithm</b><br>{MODEL_NAME}<br><br>
        <b>Threshold</b><br>{THRESHOLD:.2f}<br><br>
        <b>Problem Type</b><br>Binary Classification
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### TECHNOLOGIES")

    for technology in [
        "Python",
        "Pandas",
        "Scikit-learn",
        "Streamlit",
        "SHAP",
        "Docker"
    ]:
        st.markdown(
            f'<div class="sidebar-info">• {technology}</div>',
            unsafe_allow_html=True
        )


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-heading">'
    'Fraud Detection & Risk Analytics'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subheading">'
    'Intelligent transaction monitoring powered by machine learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# TOP METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Selected ML Model</div>
            <div class="metric-value">🌲 {MODEL_NAME}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Decision Threshold</div>
            <div class="metric-value">{THRESHOLD:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">Detection Category</div>
            <div class="metric-value">Transaction Risk</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# TRANSACTION ANALYSIS
# ==========================================

st.write("")

st.markdown(
    '<div class="section-heading">Transaction Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Provide transaction details to assess potential fraud risk.'
    '</div>',
    unsafe_allow_html=True
)


with st.form("transaction_form"):

    st.markdown("### Basic Transaction Details")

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

    st.divider()

    st.markdown("### Anonymized PCA Features")

    st.caption(
        "Enter the 28 anonymized features used by the trained model."
    )

    with st.expander("Features V1 – V14", expanded=True):

        columns = st.columns(2)

        for i in range(1, 15):

            with columns[(i - 1) % 2]:

                transaction_data[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    key=f"feature_{i}"
                )

    with st.expander("Features V15 – V28"):

        columns = st.columns(2)

        for i in range(15, 29):

            with columns[(i - 15) % 2]:

                transaction_data[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    key=f"feature_{i}"
                )

    st.divider()

    submitted = st.form_submit_button(
        "Analyze Transaction",
        use_container_width=True
    )


# ==========================================
# PREDICTION RESULTS
# ==========================================

if submitted:

    try:

        result = predict_transaction(transaction_data)

        prediction = result["prediction"]
        fraud_score = result["fraud_probability"]
        threshold = result["threshold"]

        st.write("")

        st.markdown(
            '<div class="section-heading">Analysis Results</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:
                st.error("POTENTIAL FRAUD DETECTED")
            else:
                st.success("GENUINE TRANSACTION")

        with col2:

            st.metric(
                "Model Fraud Score",
                f"{fraud_score * 100:.2f}%"
            )

        st.markdown("#### Fraud Score")

        st.progress(fraud_score)

        st.caption(
            f"Decision threshold: {threshold:.2f}"
        )

        if prediction == 1:

            st.warning(
                "This transaction has been flagged as potentially "
                "fraudulent. Further verification is recommended."
            )

        else:

            st.info(
                "The model classified this transaction as genuine. "
                "This does not guarantee that the transaction is safe."
            )

        st.caption(
            "The model score is not a calibrated real-world "
            "probability of fraud."
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <b>FraudGuard | Financial Risk Analytics</b><br>
        Machine Learning · Python · Streamlit · Scikit-learn
    </div>
    """,
    unsafe_allow_html=True
)
