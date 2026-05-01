import os
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "model_outputs_clientco"
FIGURES_DIR = BASE_DIR / "figures"
CONFUSION_FILE = OUTPUT_DIR / "campaign_success_confusion_matrix.csv"
OUTPUT_IMAGE = FIGURES_DIR / "clientco-confusion-matrices.png"


MATRIX_LABELS = {
    "test_optimized_f1_threshold": {
        "title": "Umbral F1 optimizado",
        "subtitle": "threshold = 0.3978",
    },
    "test_threshold_0_50": {
        "title": "Umbral 0.50",
        "subtitle": "threshold = 0.5000",
    },
    "test_top_30_percent": {
        "title": "Ranking top 30%",
        "subtitle": "6 campanas mejor rankeadas",
    },
}


def metrics_from_matrix(matrix):
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    total = tn + fp + fn + tp
    accuracy = (tn + tp) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    return accuracy, precision, recall, f1


def load_matrices():
    if not CONFUSION_FILE.exists():
        raise FileNotFoundError(
            "No existe campaign_success_confusion_matrix.csv. "
            "Ejecuta primero python train_xgboost_campaign_success.py"
        )

    data = pd.read_csv(CONFUSION_FILE)
    matrices = []
    for evaluation, labels in MATRIX_LABELS.items():
        subset = data[data["evaluation"] == evaluation].copy()
        if len(subset) != 2:
            raise ValueError(f"Matriz incompleta para {evaluation}")
        subset = subset.sort_values("actual_label")
        matrix = subset[["predicted_0", "predicted_1"]].to_numpy(dtype=int)
        matrices.append((evaluation, labels, matrix))
    return matrices


def plot_confusion_matrices():
    # Keep matplotlib cache inside the project so the script works in restricted environments.
    os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib_cache"))

    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(exist_ok=True)
    matrices = load_matrices()
    max_count = max(int(matrix.max()) for _, _, matrix in matrices)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    fig.suptitle("ClientCo campaign success classifier: confusion matrices on 2024 holdout", fontsize=14, weight="bold")

    for axis, (_, labels, matrix) in zip(axes, matrices):
        accuracy, precision, recall, f1 = metrics_from_matrix(matrix)
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        axis.set_title(f"{labels['title']}\n{labels['subtitle']}", fontsize=11, weight="bold")
        axis.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
        axis.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
        axis.tick_params(axis="both", labelsize=9)

        for row in range(2):
            for col in range(2):
                count = matrix[row, col]
                text_color = "white" if count > max_count * 0.52 else "#172033"
                axis.text(col, row, str(count), ha="center", va="center", fontsize=20, weight="bold", color=text_color)

        axis.set_xlabel(
            f"Acc {accuracy:.2f} | Prec {precision:.2f}\nRecall {recall:.2f} | F1 {f1:.2f}",
            fontsize=9,
        )

    colorbar = fig.colorbar(image, ax=axes, shrink=0.78, pad=0.02)
    colorbar.set_label("Number of campaigns", fontsize=9)
    fig.savefig(OUTPUT_IMAGE, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return OUTPUT_IMAGE


def main():
    image_path = plot_confusion_matrices()
    print(f"Figure created: {image_path}")


if __name__ == "__main__":
    main()
