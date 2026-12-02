import sys
from pathlib import Path

# Add src folder to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_transaction, FEATURES


def test_features_count():
    assert len(FEATURES) == 30


def test_prediction_returns_expected_keys():

    transaction = {
        feature: 0.0 for feature in FEATURES
    }

    result = predict_transaction(transaction)

    assert "prediction" in result
    assert "result" in result
    assert "fraud_probability" in result
    assert "threshold" in result


def test_prediction_values_are_valid():

    transaction = {
        feature: 0.0 for feature in FEATURES
    }

    result = predict_transaction(transaction)

    assert result["prediction"] in [0, 1]
    assert 0 <= result["fraud_probability"] <= 1
    assert 0 <= result["threshold"] <= 1


def test_prediction_result_matches_class():

    transaction = {
        feature: 0.0 for feature in FEATURES
    }

    result = predict_transaction(transaction)

    if result["prediction"] == 1:
        assert result["result"] == "Fraudulent Transaction"
    else:
        assert result["result"] == "Genuine Transaction"