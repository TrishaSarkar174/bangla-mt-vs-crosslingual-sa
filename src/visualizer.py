import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_results_plots(results_list, test_labels, cfg):
    results_dir = cfg["paths"]["results_dir"]
    target_names = cfg["dataset"]["target_names"]

    models = [r["model"] for r in results_list]
    accuracies = [r["accuracy"] for r in results_list]
    f1_scores = [r["macro_f1"] for r in results_list]

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(models))
    width = 0.35

    ax.bar([i - width / 2 for i in x], accuracies, width, label="Accuracy", color="#2b5c8f")
    ax.bar([i + width / 2 for i in x], f1_scores, width, label="Macro F1", color="#e07a5f")

    ax.set_ylabel("Score")
    ax.set_title("Bangla Sentiment Analysis: Direct vs. Machine Translation Pipelines")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "model_comparison.png"), dpi=300)
    plt.close()

    # 2. Confusion Matrices Grid
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, res in enumerate(results_list):
        ax = axes[idx // 2][idx % 2]
        cm = confusion_matrix(test_labels, res["y_pred"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax,
        )
        ax.set_title(f"{res['model']} (F1: {res['macro_f1']:.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrices.png"), dpi=300)
    plt.close()
    print(f"Saved plots to '{results_dir}/'.")