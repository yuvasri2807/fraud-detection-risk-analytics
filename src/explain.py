
import joblib
import pandas as pd
import shap

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "fraud_model.pkl"


# Load saved model and scaler
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
scaler = saved_data["scaler"]


# Load dataset
df = pd.read_csv(DATA_PATH)

df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]


# Select a small sample for explanation
sample = X.sample(
    n=100,
    random_state=42
)


# Scale sample using the saved scaler
sample_scaled = scaler.transform(sample)

sample_scaled = pd.DataFrame(
    sample_scaled,
    columns=X.columns
)


# Create SHAP explainer
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(sample_scaled)


# Handle SHAP output for fraud class
if isinstance(shap_values, list):
    fraud_shap_values = shap_values[1]
elif len(shap_values.shape) == 3:
    fraud_shap_values = shap_values[:, :, 1]
else:
    fraud_shap_values = shap_values


# Display feature importance
print("\nTop 10 Important Features:")

shap.summary_plot(
    fraud_shap_values,
    sample_scaled,
    plot_type="bar",
    max_display=10,
    show=False
)

import matplotlib.pyplot as plt

plt.title("Top 10 Features Influencing Fraud Predictions")

plt.tight_layout()

OUTPUT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    bbox_inches="tight"
)

plt.show()

print("\nSHAP analysis completed successfully!")
print("Feature importance chart saved in reports folder.")
