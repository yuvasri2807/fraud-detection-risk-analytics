
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from preprocess import load_and_clean_data


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "fraud_model.pkl"


# Load preprocessed data
(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    scaler
) = load_and_clean_data(DATA_PATH)


# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]


# ==========================================
# STEP 1: THRESHOLD OPTIMIZATION
# USING VALIDATION DATA
# ==========================================

print("\n" + "=" * 50)
print("VALIDATION: THRESHOLD OPTIMIZATION")
print("=" * 50)


y_val_probability = model.predict_proba(X_val)[:, 1]


thresholds = [
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9
]

results = []

for threshold in thresholds:

    y_val_pred = (
        y_val_probability >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# Display threshold comparison
results_df = pd.DataFrame(results)

print("\nValidation Threshold Comparison:")
print(results_df.to_string(index=False))


# Select best threshold using validation F1
best_result = results_df.loc[
    results_df["F1 Score"].idxmax()
]

best_threshold = float(best_result["Threshold"])


print("\nSelected Threshold:", best_threshold)
print("Validation F1 Score:", best_result["F1 Score"])
print("Validation Precision:", best_result["Precision"])
print("Validation Recall:", best_result["Recall"])


# Save optimized threshold
saved_data["threshold"] = best_threshold

joblib.dump(saved_data, MODEL_PATH)

print("\nOptimized threshold saved successfully!")


# ==========================================
# STEP 2: FINAL TEST EVALUATION
# ==========================================

print("\n" + "=" * 50)
print("FINAL MODEL EVALUATION: TEST DATA")
print("=" * 50)


# Predict on untouched test data
y_test_probability = model.predict_proba(X_test)[:, 1]

y_test_pred = (
    y_test_probability >= best_threshold
).astype(int)


# Calculate final metrics
test_pr_auc = average_precision_score(
    y_test,
    y_test_probability
)

precision = precision_score(
    y_test,
    y_test_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_test_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_test_pred,
    zero_division=0
)


# Display final results
print("\nFinal Test Results:")

print("Model:", saved_data["model_name"])
print("Threshold:", best_threshold)
print("PR-AUC:", test_pr_auc)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_test_pred,
        zero_division=0
    )
)


print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_test_pred
    )
)


print("\nFinal test evaluation completed successfully!")
