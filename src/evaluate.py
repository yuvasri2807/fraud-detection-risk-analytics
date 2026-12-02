
import joblib
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

from preprocess import load_and_clean_data


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "fraud_model.pkl"


# Load saved model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
scaler = saved_data["scaler"]


# Load test data
df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Scale test data using saved scaler
X_test_scaled = scaler.transform(X_test)


# Get fraud probabilities
y_probability = model.predict_proba(X_test_scaled)[:, 1]

print("PR-AUC:", average_precision_score(y_test, y_probability))


# Compare different thresholds
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

results = []

for threshold in thresholds:

    y_pred = (y_probability >= threshold).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)

    recall = recall_score(y_test, y_pred, zero_division=0)

    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "False Positives": cm[0][1],
        "False Negatives": cm[1][0]
    })


# Display results
results_df = pd.DataFrame(results)

print("\nThreshold Comparison:")
print(results_df.to_string(index=False))


# Select threshold with highest F1 score
best_result = results_df.loc[results_df["F1 Score"].idxmax()]

best_threshold = best_result["Threshold"]

print("\nBest Threshold:", best_threshold)
print("Best F1 Score:", best_result["F1 Score"])
print("Precision:", best_result["Precision"])
print("Recall:", best_result["Recall"])


# Save optimized threshold
saved_data["threshold"] = float(best_threshold)

joblib.dump(saved_data, MODEL_PATH)

print("\nOptimized threshold saved successfully!")
