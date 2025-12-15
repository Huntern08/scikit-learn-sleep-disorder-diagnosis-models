import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from getData import getDataRaw

def display_categorical_pie_charts(
    df: pd.DataFrame,
    categorical_cols: list[str] | None = None,
    max_categories: int = 10,
    title_prefix: str = "Distribution of",
    figsize: tuple[int, int] = (6, 6),
):

    # Find categorical columns
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

    if not categorical_cols:
        raise ValueError("No categorical columns found.")

    # Helper to detect overlap between bounding boxes
    def any_overlaps(texts, fig):
        if len(texts) <= 1:
            return False
        fig.canvas.draw()  # needed to get correct text extents
        bboxes = [txt.get_window_extent(fig.canvas.get_renderer()) for txt in texts]
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                if bboxes[i].overlaps(bboxes[j]):
                    return True
        return False

    # One pie chart per feature
    for col in categorical_cols:

        # Clean text values
        series = (
            df[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        # Apply consistent merges you used during preprocessing
        if col.lower() == "occupation":
            series = series.replace({"Sales Representative": "Salesperson"})

        if col.lower() == "bmi category":
            series = series.replace({"Normal Weight": "Normal"})

        if col.lower() == "sleep disorder":
            series = (
        series
        .str.strip()
        .str.title()
        .replace({
            "Nan": "None",      # strings that look like NaN
            "": "None",         # empty strings
            " ": "None",        # blank spaces
            "Unknown": "None"
        })
    )


        # Count categories
        counts = series.value_counts()

        # If too many categories, merge the rare ones into "Other"
        if len(counts) > max_categories:
            top = counts.iloc[:max_categories - 1]
            other_sum = counts.iloc[max_categories - 1:].sum()
            counts = pd.concat([top, pd.Series({"Other": other_sum})])

        labels = counts.index.tolist()
        sizes = counts.values
        total = sizes.sum()
        percents = [100.0 * v / total for v in sizes]

        # Decide if we should use a legend instead of labels directly
        use_legend = len(labels) > 6 or any(len(str(lbl)) > 15 for lbl in labels)

        # Create chart
        fig, ax = plt.subplots(figsize=figsize)

        wedges, _ = ax.pie(
            sizes,
            labels=None if use_legend else labels,
            startangle=90,
            counterclock=False
        )

        # Add legend if too many categories
        if use_legend:
            legend_labels = [f"{lab} ({p:.1f}%)" for lab, p in zip(labels, percents)]
            ax.legend(
                wedges, legend_labels,
                title=col,
                loc="center left",
                bbox_to_anchor=(1, 0.5)
            )
        else:
            # Place percentage labels inside first
            percent_texts = []
            for wedge, pct in zip(wedges, percents):
                theta = 0.5 * (wedge.theta1 + wedge.theta2) * np.pi / 180.0
                # radius a bit inside the wedge
                r = 0.7 * wedge.r
                x = r * np.cos(theta)
                y = r * np.sin(theta)
                txt = ax.text(
                    x, y,
                    f"{pct:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10
                )
                percent_texts.append(txt)

            # If any of those labels overlap, move them OUTSIDE instead
            if any_overlaps(percent_texts, fig):
                for txt, wedge in zip(percent_texts, wedges):
                    theta = 0.5 * (wedge.theta1 + wedge.theta2) * np.pi / 180.0
                    r = 1.2 * wedge.r   # outside the circle
                    x = r * np.cos(theta)
                    y = r * np.sin(theta)
                    txt.set_position((x, y))
                    txt.set_ha("center")
                    txt.set_va("center")

        ax.set_title(f"{title_prefix} {col}", fontsize=14)
        ax.axis("equal")  # Ensure pie is circular
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    data = getDataRaw()
    display_categorical_pie_charts(df = data)