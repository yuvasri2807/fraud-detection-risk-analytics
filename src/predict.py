
import joblib
import pandas as pd
import math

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

    # Check whether input is a dictionary
    if not isinstance(transaction_data, dict):
        raise TypeError("Transaction data must be a dictionary.")

    # Check for missing features
    missing_features = [
        feature for feature in FEATURES
        if feature not in transaction_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Check for unexpected features
    extra_features = [
        feature for feature in transaction_data
        if feature not in FEATURES
    ]

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    # Validate and convert feature values
    validated_data = {}

    for feature in FEATURES:

        value = transaction_data[feature]

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{feature}' must contain a numeric value."
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Feature '{feature}' must contain a finite number."
            )

        validated_data[feature] = value

    # Convert validated input into a DataFrame
    transaction_df = pd.DataFrame(
        [validated_data],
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
