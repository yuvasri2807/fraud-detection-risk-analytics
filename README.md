# Fraud Detection & Financial Risk Analytics

## Live Demo

[Open the Live Fraud Detection Dashboard](https://fraud-detection-risk-analytics-hfrthywtxuhlfgpneg7q7s.streamlit.app/)

An end-to-end machine learning application that detects potentially fraudulent credit card transactions using Python and Scikit-learn.

The project includes data preprocessing, exploratory data analysis, class imbalance handling, model comparison, automatic model selection, threshold optimization, model evaluation, SHAP-based feature importance, an interactive Streamlit dashboard, Docker containerization, automated testing, and Continuous Integration using GitHub Actions.

---

## Features

- Credit card transaction fraud detection
- Data cleaning and duplicate removal
- Exploratory Data Analysis (EDA)
- Feature scaling using StandardScaler
- Class imbalance handling using SMOTE
- Logistic Regression and Random Forest model comparison
- Model selection using validation PR-AUC
- Automatic classification threshold optimization
- Independent test dataset evaluation
- Precision, Recall, F1-score and PR-AUC metrics
- Confusion matrix analysis
- SHAP-based feature importance
- Interactive Streamlit dashboard
- Transaction-level fraud prediction
- Input validation for prediction requests
- Docker containerization
- Docker Compose deployment
- Automated testing using pytest
- Python syntax validation
- Continuous Integration using GitHub Actions

---

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib and Seaborn
- SHAP
- Joblib
- Streamlit
- Pytest
- Docker and Docker Compose
- Git and GitHub
- GitHub Actions

---

## Dataset

Credit Card Fraud Detection Dataset

Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains anonymized credit card transactions made by European cardholders.

Dataset details:

- Total transactions: 284,807
- Input features: 30
- Target column: Class
- Class 0: Genuine transactions
- Class 1: Fraudulent transactions

The dataset contains a highly imbalanced target variable, with fraudulent transactions representing a very small proportion of all transactions.

The dataset is not included in the repository. Download `creditcard.csv` from Kaggle and place it inside the `data` directory.

---

## Project Structure

    fraud-detection-risk-analytics/
    |
    |-- dashboard/
    |   |-- app.py
    |
    |-- data/
    |   |-- README.md
    |
    |-- model/
    |   |-- fraud_model.pkl
    |
    |-- reports/
    |   |-- shap_feature_importance.png
    |
    |-- src/
    |   |-- data_check.py
    |   |-- eda.py
    |   |-- evaluate.py
    |   |-- explain.py
    |   |-- predict.py
    |   |-- preprocess.py
    |   |-- train.py
    |
    |-- tests/
    |   |-- test_app.py
    |
    |-- .github/
    |   |-- workflows/
    |       |-- tests.yml
    |
    |-- .dockerignore
    |-- .gitignore
    |-- Dockerfile
    |-- compose.yaml
    |-- requirements.txt
    |-- README.md

---

## Setup

### Prerequisites

- Python 3.12
- pip
- Docker Desktop
- Git

### 1. Create a virtual environment

From the project root:

    python -m venv .venv

Activate the environment on Windows:

    .venv\Scripts\activate

### 2. Install dependencies

    pip install -r requirements.txt

### 3. Add the dataset

Download the Credit Card Fraud Detection dataset from Kaggle.

Place the downloaded file here:

    data/creditcard.csv

### 4. Train and evaluate the model

Run:

    python src/train.py

This single command:

1. Loads and preprocesses the dataset.
2. Splits the data into training, validation, and test sets.
3. Applies SMOTE only to the training data.
4. Trains Logistic Regression and Random Forest models.
5. Compares the models using validation PR-AUC.
6. Selects the best-performing model.
7. Saves the trained model and scaler.
8. Automatically runs threshold optimization.
9. Selects the classification threshold using validation F1-score.
10. Evaluates the final model on the independent test dataset.

### 5. Run the prediction script

    python src/predict.py

### 6. Start the Streamlit dashboard

    streamlit run dashboard/app.py

Open the URL printed by Streamlit, normally:

    http://localhost:8501

---

## Model Development

The project compares two supervised machine learning algorithms:

- Logistic Regression
- Random Forest Classifier

The dataset is divided into three subsets:

| Dataset | Split |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

Stratified splitting preserves the class distribution across all three datasets.

StandardScaler is fitted only on the training data. SMOTE is applied only to the training data to address class imbalance.

The validation dataset is used for model selection and threshold optimization. The test dataset is reserved for final model evaluation.

---

## Model Evaluation

The Random Forest Classifier achieved the best validation PR-AUC among the evaluated models.

**Selected Model:** Random Forest Classifier

**Validation PR-AUC:** 0.8779

**Optimized Classification Threshold:** 0.60

### Final Test Metrics

| Metric | Score |
|---|---:|
| PR-AUC | 0.8071 |
| Precision | 90.67% |
| Recall | 71.58% |
| F1-score | 80.00% |

### Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 56,644 | 7 |
| Actual Fraud | 27 | 68 |

The optimized threshold provides a balance between detecting fraudulent transactions and reducing false positive predictions.

---

## Streamlit Dashboard

The Streamlit dashboard provides an interactive interface for transaction-level fraud prediction.

Dashboard functionality:

- Transaction time input
- Transaction amount input
- Anonymized PCA feature inputs (V1–V28)
- Fraudulent or genuine transaction classification
- Model fraud score display
- Classification threshold display
- Prediction result visualization
- Input validation before prediction

The displayed model fraud score is not a calibrated real-world probability.

---

## Docker Deployment

The application is containerized using Docker and managed using Docker Compose.

### Build and start the application

From the project root:

    docker compose up -d --build

The dashboard is accessible at:

    http://localhost:8502

### Check container status

    docker compose ps

### Stop the application

    docker compose down

---

## Automated Testing

The project uses pytest for automated testing.

Run the test suite:

    pytest -v

The test suite currently contains 10 tests covering:

- Input feature count validation
- Prediction output structure
- Prediction value validation
- Prediction classification consistency
- Missing feature detection
- Unexpected feature detection
- Non-numeric input validation
- NaN value validation
- Infinite value validation
- Invalid input type validation

All 10 tests currently pass successfully.

---

## Continuous Integration

GitHub Actions is configured to automatically execute quality checks when code is pushed to the `main` branch or when a pull request is created.

The workflow performs:

- Repository checkout
- Python 3.12 environment setup
- Dependency installation
- Python syntax validation using `compileall`
- Automated pytest execution

The CI workflow must successfully complete before the code is considered verified by the automated pipeline.

---

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to analyze feature importance and understand the contribution of input features to model predictions.

The generated feature importance visualization is stored at:

    reports/shap_feature_importance.png

---

## Known Limitations

- The dataset contains anonymized PCA-transformed features, limiting direct interpretation of the original transaction attributes.
- The model is trained on historical transaction data and may not generalize to all real-world transactions.
- The model fraud score is not calibrated as a real-world probability.
- The project currently focuses on individual transaction classification rather than complete financial risk analytics.
- Alternative class imbalance techniques have not yet been comprehensively compared.
- The application is designed as a demonstration project rather than a production banking fraud prevention system.

---

## Future Improvements

- CSV-based batch transaction prediction
- Interactive SHAP explanations in the dashboard
- Financial risk analytics and transaction summaries
- Comparison of SMOTE, class weighting and other imbalance handling techniques
- Probability calibration
- Hyperparameter optimization
- Additional model validation and performance analysis
- Live application deployment

---

## Author

**Adit Ranganathan Suresh**

---

## License

This project was developed as a machine learning and data science portfolio project.