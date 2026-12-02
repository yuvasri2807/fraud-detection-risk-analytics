
import sys
from pathlib import Path

import pytest

# Add src folder to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_transaction, FEATURES


# Create a valid sample transaction
def create_transaction():
    return {
        feature: 0.0 for feature in FEATURES
    }


def test_features_count():
    assert len(FEATURES) == 30


def test_prediction_returns_expected_keys():

    transaction = create_transaction()

    result = predict_transaction(transaction)

    assert "prediction" in result
    assert "result" in result
    assert "fraud_probability" in result
    assert "threshold" in result


def test_prediction_values_are_valid():

    transaction = create_transaction()

    result = predict_transaction(transaction)

    assert result["prediction"] in [0, 1]
    assert 0 <= result["fraud_probability"] <= 1
    assert 0 <= result["threshold"] <= 1


def test_prediction_result_matches_class():

    transaction = create_transaction()

    result = predict_transaction(transaction)

    if result["prediction"] == 1:
        assert result["result"] == "Fraudulent Transaction"
    else:
        assert result["result"] == "Genuine Transaction"


# NEW INPUT VALIDATION TESTS

def test_missing_feature():

    transaction = create_transaction()

    transaction.pop("Amount")

    with pytest.raises(ValueError, match="Missing features"):
        predict_transaction(transaction)


def test_extra_feature():

    transaction = create_transaction()

    transaction["Unknown"] = 100

    with pytest.raises(ValueError, match="Unexpected features"):
        predict_transaction(transaction)


def test_non_numeric_value():

    transaction = create_transaction()

    transaction["Amount"] = "hello"

    with pytest.raises(ValueError, match="numeric value"):
        predict_transaction(transaction)


def test_nan_value():

    transaction = create_transaction()

    transaction["Amount"] = float("nan")

    with pytest.raises(ValueError, match="finite number"):
        predict_transaction(transaction)


def test_infinite_value():

    transaction = create_transaction()

    transaction["Amount"] = float("inf")

    with pytest.raises(ValueError, match="finite number"):
        predict_transaction(transaction)


def test_wrong_input_type():

    transaction = [0.0] * 30

    with pytest.raises(TypeError, match="dictionary"):
        predict_transaction(transaction)
