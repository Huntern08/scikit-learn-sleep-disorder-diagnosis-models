# COLLECT DATA
# NEW LINK:
# https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset

import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

def downloadData():
    # Set the path
    file_path = "Sleep_health_and_lifestyle_dataset.csv"

    # Load the latest version
    df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "uom190346a/sleep-health-and-lifestyle-dataset",file_path)

    return df

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Split Blood Pressure into systolic and diastolic\
    if "Blood Pressure" not in df.columns:
        raise ValueError("DataFrame must contain a 'Blood Pressure' column.")

    bp_split = df["Blood Pressure"].str.split("/", expand=True)
    bp_split.columns = ["Systolic Blood Pressure", "Diastolic Blood Pressure"]
    bp_split = bp_split.astype(int)

    df = df.drop(columns=["Person ID"])
    df = df.drop(columns=["Blood Pressure"])
    df = pd.concat([df, bp_split], axis=1)

    #Handle Sleep Disorder
    if "Sleep Disorder" not in df.columns:
        raise ValueError("DataFrame must contain 'Sleep Disorder' column.")

    # Clean and normalize the text
    df["Sleep Disorder"] = (
        df["Sleep Disorder"]
        .fillna("None")
        .astype(str)
        .str.strip()
        .str.title()  # ensures consistent capitalization (e.g., "Sleep Apnea")
    )

    # Create binary indicator columns for each diagnosis
    disorder_dummies = pd.get_dummies(
        df["Sleep Disorder"],
        prefix="Sleep_Disorder"
    )

    # Merge with original dataframe, then drop the old column
    df = pd.concat([df.drop(columns=["Sleep Disorder"]), disorder_dummies], axis=1)

    # One-hot encode categorical feature columns
    categorical_cols = ["Gender", "Occupation", "BMI Category"]

    for col in categorical_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain '{col}' column.")

        df[col] = (
            df[col]
            .fillna("none")
            .astype(str)
            .str.strip()
        )

    # Fix sales person labels
    if "Occupation" in df.columns:
        df["Occupation"] = df["Occupation"].replace(
            {
                "Sales Representative": "Salesperson",
            }
        )

    # Fix normal weight labels
    if "BMI Category" in df.columns:
        df["BMI Category"] = df["BMI Category"].replace(
            {
                "Normal Weight": "Normal",
            }
        )

        # Set category order for dummies
        df["BMI Category"] = pd.Categorical(
            df["BMI Category"],
            categories=["Normal", "Overweight", "Obese"],
            ordered=True
        )

    # Encode
    df = pd.get_dummies(
        df,
        columns=categorical_cols,
        prefix=["Gender", "Occupation", "BMI"],
        drop_first=True  # drops one category per feature
    )

    return df


def getData():
    raw = downloadData()
    df = preprocess(raw)
    return df

def getDataRaw():
    raw = downloadData()
    return raw

if __name__ == "__main__":
    df = getData()
    print(df.columns.tolist())
    df.head()
