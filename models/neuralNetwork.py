# NEURAL NETWORK

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from getData import getData

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

TEST_SIZE = 0.2

def NN(feature_selection: int = 0,
       df: pd.DataFrame | None = None,
       df_fs: pd.DataFrame | None = None,
       plot: bool = False):

    # Load dataset if not passed
    if df is None:
        df = getData()

    # Use feature-selected dataframe only if requested
    if feature_selection == 1:
        if df_fs is None:
            raise ValueError("feature_selection=1 but df_fs was not provided")
        df = df_fs

    # Sleep disorder targets
    sleep_cols = [
        "Sleep_Disorder_None",
        "Sleep_Disorder_Insomnia",
        "Sleep_Disorder_Sleep Apnea"
    ]

    for col in sleep_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Feature selection
    feature_cols = [c for c in df.columns if c not in sleep_cols]
    X = df[feature_cols]
    y = np.argmax(df[sleep_cols].values, axis=1)
    class_names = [c.replace("Sleep_Disorder_", "") for c in sleep_cols]

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=5,
        stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Neural network
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32, 20, 10),
        activation='relu',
        solver='lbfgs',
        max_iter=5000,
        random_state=25,
        early_stopping=True,
        alpha=0.2
    )

    # Train
    clf.fit(X_train_s, y_train)

    # Predictions
    y_train_pred = clf.predict(X_train_s)
    y_val_pred = clf.predict(X_val_s)

    # Accuracy
    train_acc = accuracy_score(y_train, y_train_pred)
    valid_acc = accuracy_score(y_val, y_val_pred)

    # Print only when NOT timing
    if plot:
        print("Training accuracy =", train_acc)
        print("Validation accuracy =", valid_acc)

        print("\nClassification Report:")
        print(classification_report(y_val, y_val_pred, target_names=class_names))

        # Confusion matrix
        cm = confusion_matrix(y_val, y_val_pred)
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(cmap="Blues")
        plt.title("Confusion Matrix - Validation Data")
        plt.tight_layout()
        plt.show()

        # Example plot
        if "Sleep Duration" in X.columns and "Daily Steps" in X.columns:
            f1, f2 = "Sleep Duration", "Daily Steps"
            i1, i2 = X.columns.get_loc(f1), X.columns.get_loc(f2)

            plt.figure(figsize=(7,6))
            plt.scatter(X_train.iloc[:, i1], X_train.iloc[:, i2], c=y_train_pred, cmap="viridis")
            plt.title("Training Data Predictions")
            plt.xlabel(f1); plt.ylabel(f2)
            plt.tight_layout(); plt.show()

            plt.figure(figsize=(7,6))
            plt.scatter(X_val.iloc[:, i1], X_val.iloc[:, i2], c=y_val_pred, cmap="viridis")
            plt.title("Validation Data Predictions")
            plt.xlabel(f1); plt.ylabel(f2)
            plt.tight_layout(); plt.show()

    return valid_acc

if __name__ == "__main__":
    NN()