# RANDOM FOREST

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from getData import getData

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.ensemble import RandomForestClassifier

TEST_SIZE = 0.2
RANDOM_STATE = 0


def random_forest(feature_selection: int = 0,
                  df: pd.DataFrame | None = None,
                  df_fs: pd.DataFrame | None = None,
                  plot: bool = False):

    #Load dataset
    if df is None:
        df = getData()

    if feature_selection == 1:
        if df_fs is None:
            raise ValueError("feature_selection=1 but df_fs was not provided.")
        df = df_fs

    #Targets
    sleep_cols = [
        "Sleep_Disorder_None",
        "Sleep_Disorder_Insomnia",
        "Sleep_Disorder_Sleep Apnea",
    ]

    for col in sleep_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Features
    feature_cols = [c for c in df.columns if c not in sleep_cols]
    X = df[feature_cols].values
    y = np.argmax(df[sleep_cols].values, axis=1)
    class_names = [c.replace("Sleep_Disorder_", "") for c in sleep_cols]

    has_plot_features = ("Sleep Duration" in df.columns and "Daily Steps" in df.columns)

    if has_plot_features:
        qs = df["Sleep Duration"].values
        ds = df["Daily Steps"].values
        split_args = [X, y, qs, ds]
    else:
        qs = ds = None
        split_args = [X, y]

    # Split data
    split_result = train_test_split(
        *split_args,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    if has_plot_features:
        (
            X_train, X_test,
            y_train, y_test,
            qs_train, qs_test,
            ds_train, ds_test
        ) = split_result
    else:
        X_train, X_test, y_train, y_test = split_result
        qs_train = qs_test = ds_train = ds_test = None

    # Train
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Plot
    if plot:
        print("\n=== Random Forest ===")
        print("Classes:", class_names)
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print(classification_report(y_test, y_pred, target_names=class_names))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(cmap="Blues", values_format="d")
        plt.title("Random Forest - Confusion Matrix")
        plt.tight_layout()
        plt.show()

        # Scatter plots (only if Sleep Duration + Daily Steps exist)
        if has_plot_features:

            def plot_classes(x_vals, y_vals, labels, title):
                plt.figure(figsize=(7, 6))
                plt.scatter(x_vals[labels == 0], y_vals[labels == 0],
                            c="blue", marker="o", label="None", alpha=0.6)
                plt.scatter(x_vals[labels == 1], y_vals[labels == 1],
                            c="orange", marker="s", label="Insomnia", alpha=0.8)
                plt.scatter(x_vals[labels == 2], y_vals[labels == 2],
                            c="red", marker="^", label="Sleep Apnea", alpha=0.8)

                plt.xlabel("Sleep Duration")
                plt.ylabel("Daily Steps")
                plt.title(title)
                plt.legend()
                plt.tight_layout()
                plt.show()

            plot_classes(qs_train, ds_train, y_train,
                         "Random Forest - Training (Actual)")

            plot_classes(qs_test, ds_test, y_pred,
                         "Random Forest - Test (Predicted)")

    return accuracy_score(y_test, y_pred)

if __name__ == "__main__":
    random_forest()