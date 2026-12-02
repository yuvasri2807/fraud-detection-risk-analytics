
import joblib
import pandas as pd

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "model" / "fraud_model.pkl"


# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
scaler = saved_data["scaler"]
threshold = saved_data["threshold"]


# Define input features
FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


def predict_transaction(transaction_data):

    # Convert input into a DataFrame
    transaction_df = pd.DataFrame(
        [transaction_data],
        columns=FEATURES
    )

    # Scale input data
    scaled_data = scaler.transform(transaction_df)

    # Predict fraud probability
    fraud_probability = model.predict_proba(
        scaled_data
    )[0][1]

    # Apply optimized threshold
    prediction = int(fraud_probability >= threshold)

    # Prepare result
    if prediction == 1:
        result = "Fraudulent Transaction"
    else:
        result = "Genuine Transaction"

    return {
        "prediction": prediction,
        "result": result,
        "fraud_probability": float(fraud_probability),
        "threshold": float(threshold)
    }


if __name__ == "__main__":

    print("Fraud Detection Prediction System")
    print("---------------------------------")

    # Example transaction
    sample_transaction = {
        feature: 0.0 for feature in FEATURES
    }

    result = predict_transaction(sample_transaction)

    print("\nPrediction Result:")

    for key, value in result.items():
        print(f"{key}: {value}")
