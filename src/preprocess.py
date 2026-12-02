
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def load_and_clean_data(file_path):

    # Load dataset
    df = pd.read_csv(file_path)

    print("Original dataset shape:", df.shape)

    # Remove duplicate records
    df = df.drop_duplicates()

    print("Dataset shape after removing duplicates:", df.shape)

    # Separate input features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # First split: 80% development data, 20% testing data
    X_development, X_test, y_development, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Second split: 60% training, 20% validation overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=42,
        stratify=y_development
    )

    print("\nTraining data class distribution:")
    print(y_train.value_counts())

    print("\nValidation data class distribution:")
    print(y_val.value_counts())

    print("\nTesting data class distribution:")
    print(y_test.value_counts())

    # Feature scaling
    scaler = StandardScaler()

    # Fit scaler only on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform validation and testing data
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE only to training data
    print("\nApplying SMOTE to training data...")

    smote = SMOTE(random_state=42)

    X_train_resampled, y_train_resampled = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    print("\nAfter SMOTE:")
    print(y_train_resampled.value_counts())

    print("\nValidation data remains unchanged:")
    print(y_val.value_counts())

    print("\nTesting data remains unchanged:")
    print(y_test.value_counts())

    return (
        X_train_resampled,
        X_val_scaled,
        X_test_scaled,
        y_train_resampled,
        y_val,
        y_test,
        scaler
    )


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        scaler
    ) = load_and_clean_data(DATA_PATH)

    print("\nPreprocessing completed successfully!")

    print("Training data shape:", X_train.shape)
    print("Validation data shape:", X_val.shape)
    print("Testing data shape:", X_test.shape)
