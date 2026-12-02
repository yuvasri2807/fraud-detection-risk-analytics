
import pandas as pd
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

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nBefore SMOTE:")
    print(y_train.value_counts())

    # Apply SMOTE only to training data
    smote = SMOTE(random_state=42)

    X_train_resampled, y_train_resampled = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    print("\nAfter SMOTE:")
    print(y_train_resampled.value_counts())

    print("\nTesting data remains unchanged:")
    print(y_test.value_counts())

    return (
        X_train_resampled,
        X_test_scaled,
        y_train_resampled,
        y_test,
        scaler
    )


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler = load_and_clean_data(
        "data/creditcard.csv"
    )

    print("\nSMOTE preprocessing completed successfully!")

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)
