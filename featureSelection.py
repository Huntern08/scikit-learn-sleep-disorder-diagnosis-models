import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from getData import getData

from sklearn.ensemble import RandomForestClassifier


NUMBER_FEATURES_SELECTED = 5

def select_important_features(
    top_n: int = 20,
    random_state: int = 0,
    n_estimators: int = 500,
    max_depth: int | None = None,
):

    # Load preprocessed data
    df = getData().copy()

    # Make sure to remove person id (should be redundant)
    id_like_cols = [c for c in df.columns if "id" in c.lower()]
    df = df.drop(columns=id_like_cols, errors="ignore")

    # Identify target and feature columns
    sleep_cols = [col for col in df.columns if col.startswith("Sleep_Disorder_")]
    if len(sleep_cols) < 2:
        raise ValueError(f"Expected Sleep_Disorder_* columns, found: {sleep_cols}")

    feature_cols = [c for c in df.columns if c not in sleep_cols]

    # Make sure only numeric and boolean features are used
    X = df[feature_cols].select_dtypes(include=["number", "bool", "int", "uint"])
    X = X.astype(float)
    feature_cols = X.columns.tolist()

    # Build multiclass target
    y_matrix = df[sleep_cols].values
    y = np.argmax(y_matrix, axis=1)

    #Train RandomForest to get importances
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)

    importances = rf.feature_importances_

    # Build importance dataframe
    imp_df = (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
    )

    # Select top n features and remove the rest (by default will keep all features)
    if top_n is None or top_n >= len(imp_df):
        selected_features = imp_df["feature"].tolist()
    else:
        selected_features = imp_df.head(top_n)["feature"].tolist()

    #Plot  feature importances
    plt.figure(figsize=(10, max(4, 0.3 * len(imp_df))))

    # Reverse so that the most important feature is at the top of the plot
    imp_df_sorted = imp_df.iloc[::-1]

    bars = plt.barh(imp_df_sorted["feature"], imp_df_sorted["importance"])

    # Add numeric labels to the right of each bar
    for bar, value in zip(bars, imp_df_sorted["importance"]):
        plt.text(
            bar.get_width() + 0.001,                     # a bit to the right of bar
            bar.get_y() + bar.get_height() / 2,          # vertical center
            f"{value:.4f}",
            va="center",
            fontsize=8,
        )

    # Expand x axis so labels don't get cut off
    max_val = imp_df_sorted["importance"].max()
    plt.xlim(0, max_val * 1.15)

    plt.xlabel("Feature Importance (Random Forest)")
    plt.title("Feature Importances for Sleep Disorder Prediction")
    plt.tight_layout()
    plt.show()

    # Return dataframe with selected features and target columns
    selected_cols = selected_features + sleep_cols
    df_selected = df[selected_cols].copy()

    return df_selected

if __name__ == "__main__":
    df_important = select_important_features(top_n= NUMBER_FEATURES_SELECTED)
    print(df_important.columns)
    df_important.head()
