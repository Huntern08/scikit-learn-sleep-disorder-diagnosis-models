import time
import numpy as np
import matplotlib.pyplot as plt

from getData import getData
from models.gradientBoosting import gradient_boosting
from models.logistic import logistic_multiclass
from models.neuralNetwork import NN
from models.randomForest import random_forest
from featureSelection import select_important_features


def plot_model_accuracies():

    # Precompute full and feature-selected data once
    df_full = getData()
    df_fs = select_important_features(top_n=10)

    # Each entry
    models = [
        ("Logistic Regression",
         lambda fs: logistic_multiclass(feature_selection=fs,
                                        df=df_full, df_fs=df_fs, plot=False)),

        ("Neural Network",
         lambda fs: NN(feature_selection=fs,
                       df=df_full, df_fs=df_fs, plot=False)),

        ("Random Forest",
         lambda fs: random_forest(feature_selection=fs,
                                  df=df_full, df_fs=df_fs, plot=False)),

        ("Gradient Boosting",
         lambda fs: gradient_boosting(feature_selection=fs,
                                      df=df_full, df_fs=df_fs, plot=False)),
    ]

    acc_no_fs, acc_fs = [], []
    t_no_fs, t_fs = [], []

    # Run each model twice: without and with feature selection
    for name, model_fn in models:
        # No feature selection
        t0 = time.time()
        a0 = model_fn(0)
        t1 = time.time()
        acc_no_fs.append(a0)
        t_no_fs.append(t1 - t0)

        # With feature selection
        t0 = time.time()
        a1 = model_fn(1)
        t1 = time.time()
        acc_fs.append(a1)
        t_fs.append(t1 - t0)

    acc_no_fs = np.array(acc_no_fs)
    acc_fs = np.array(acc_fs)
    t_no_fs = np.array(t_no_fs)
    t_fs = np.array(t_fs)

    x = np.arange(len(models))
    width = 0.35
    model_names = [m[0] for m in models]

    # Accuracy graph
    fig, ax = plt.subplots(figsize=(9, 5))

    bars_no = ax.bar(x - width/2, acc_no_fs, width, label="No Feature Selection")
    bars_fs = ax.bar(x + width/2, acc_fs, width, label="With Feature Selection")

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")

    # Add numeric labels above bars
    for bar in list(bars_no) + list(bars_fs):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.01,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Place legend below the plot so it doesn't cover bars
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
    )

    # Extra bottom margin for legend
    fig.subplots_adjust(bottom=0.22)
    plt.tight_layout()
    plt.show()

    # Exectution time
    fig, ax = plt.subplots(figsize=(9, 5))

    bars_no_t = ax.bar(x - width/2, t_no_fs, width, label="No Feature Selection")
    bars_fs_t = ax.bar(x + width/2, t_fs, width, label="With Feature Selection")

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15)
    ax.set_ylabel("Execution Time (sec)")
    ax.set_title("Model Execution Time Comparison")

    # Numeric labels
    for bar in list(bars_no_t) + list(bars_fs_t):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.01,
            f"{h:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Legend below, same style
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
    )

    fig.subplots_adjust(bottom=0.22)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_model_accuracies()