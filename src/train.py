
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    confusion_matrix
)

from preprocess import load_and_clean_data


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_DIR = PROJECT_ROOT / "model"

MODEL_DIR.mkdir(exist_ok=True)


# Load preprocessed data
X_train, X_test, y_train, y_test, scaler = load_and_clean_data(
    DATA_PATH
)


# Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
}


# Train and evaluate models
results = {}

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    # Train model
    model.fit(X_train, y_train)

    # Predict on original testing data
    y_pred = model.predict(X_test)

    # Calculate fraud probabilities
    y_probability = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    pr_auc = average_precision_score(y_test, y_probability)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("PR-AUC:", pr_auc)

    results[model_name] = {
        "model": model,
        "pr_auc": pr_auc
    }


# Select the best model based on PR-AUC
best_model_name = max(
    results,
    key=lambda name: results[name]["pr_auc"]
)

best_model = results[best_model_name]["model"]

print("\nBest Model:", best_model_name)
print("Best PR-AUC:", results[best_model_name]["pr_auc"])


# Save the best model and scaler
joblib.dump(
    {
        "model": best_model,
        "scaler": scaler,
        "model_name": best_model_name
    },
    MODEL_DIR / "fraud_model.pkl"
)

print("\nBest model saved successfully!")
