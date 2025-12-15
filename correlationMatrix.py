# FEATURE CORRELATION

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from getData import getData


def plot_corr_heatmap(
    df: pd.DataFrame,
    include_binary: bool = True,
    title: str = "Updated heatmap of column correlations",
    figsize: tuple[int, int] = (12, 10),
):
    # Drop id columns
    id_like_cols = [col for col in df.columns if "id" in col.lower() or "ID" in col]
    df = df.drop(columns=id_like_cols, errors="ignore")

    # Select numeric/boolean columns
    if include_binary:
        num_df = df.select_dtypes(include=["number", "bool", "int", "uint"])
    else:
        num_df = df.select_dtypes(include=["float", "int"])

    # Find grouped columns
    all_disorders = [c for c in num_df.columns if c.startswith("Sleep_Disorder_")]
    all_occupation = [c for c in num_df.columns if c.startswith("Occupation_")]
    all_bmi = [c for c in num_df.columns if c.startswith("BMI_")]
    all_gender = [c for c in num_df.columns if c.startswith("Gender_")]

    # Order BMI to be more readable
    bmi_order = ["BMI_Overweight", "BMI_Obese"]
    bmi_cols = [c for c in bmi_order if c in all_bmi]

    # Same thing
    disorder_order = [
        "Sleep_Disorder_None",
        "Sleep_Disorder_Insomnia",
        "Sleep_Disorder_Sleep Apnea",
    ]
    disorder_cols = [c for c in disorder_order if c in all_disorders]
    # add any unexpected disorder dummy columns
    disorder_cols += [c for c in sorted(all_disorders) if c not in disorder_cols]

    # Group dummy variables
    grouped_cols = set(disorder_cols + all_occupation + bmi_cols + all_gender)

    # Anything not in a dummy category is considered in another category
    other_cols = [c for c in num_df.columns if c not in grouped_cols]

    # Final order
    ordered_cols = (
        other_cols +
        all_gender +
        all_occupation +
        bmi_cols +
        disorder_cols
    )

    num_df = num_df[ordered_cols]

    # Correlation
    corr = num_df.corr()

    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr, cmap="PRGn", vmin=-1, vmax=1)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Correlation", rotation=270, labelpad=15)

    # Axis labels
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    # Write values
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            value = corr.iloc[i, j]
            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center", va="center",
                fontsize=8,
                color="white" if abs(value) > 0.7 else "black"
            )

    ax.set_title(title, fontsize=14, pad=10)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    df = getData()
    plot_corr_heatmap(df, title="Correlation of numeric features")
