
import joblib
import subprocess
import sys

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from preprocess import load_and_clean_data


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

MODEL_DIR = PROJECT_ROOT / "model"

MODEL_DIR.mkdir(exist_ok=True)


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


# Define machine learning models
models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# Train and evaluate models using validation data
results = {}

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    model.fit(X_train, y_train)

    y_val_probability = model.predict_proba(X_val)[:, 1]

    pr_auc = average_precision_score(
        y_val,
        y_val_probability
    )

    print("Validation PR-AUC:", pr_auc)

    results[model_name] = {
        "model": model,
        "pr_auc": pr_auc
    }


# Select the best model using validation PR-AUC
best_model_name = max(
    results,
    key=lambda name: results[name]["pr_auc"]
)

best_model = results[best_model_name]["model"]

best_pr_auc = results[best_model_name]["pr_auc"]


print("\n" + "=" * 50)
print("MODEL SELECTION RESULTS")
print("=" * 50)

print("Best Model:", best_model_name)

print("Best Validation PR-AUC:", best_pr_auc)


# Save the best model and scaler
joblib.dump(
    {
        "model": best_model,
        "scaler": scaler,
        "model_name": best_model_name,
        "validation_pr_auc": float(best_pr_auc),
        "threshold": 0.5
    },
    MODEL_DIR / "fraud_model.pkl"
)

print("\nBest model and scaler saved successfully!")


# Automatically run model evaluation
print("\n" + "=" * 50)
print("STARTING AUTOMATIC MODEL EVALUATION")
print("=" * 50)

EVALUATE_SCRIPT = PROJECT_ROOT / "src" / "evaluate.py"

subprocess.run(
    [sys.executable, str(EVALUATE_SCRIPT)],
    check=True
)

print("\n" + "=" * 50)
print("COMPLETE TRAINING AND EVALUATION WORKFLOW FINISHED")
print("=" * 50)
