import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter
from sklearn.metrics import ConfusionMatrixDisplay


def save_figure(figure, results_folder, file_name):
    os.makedirs(results_folder, exist_ok=True)
    output_path = os.path.join(results_folder, file_name)
    figure.savefig(output_path, dpi=150)
    print(f"Figura salvata in: {output_path}")


def plot_convergence(history, mean_history, results_folder="results"):
    figure, convergence_axis = plt.subplots(figsize=(8, 5))
    generations = list(range(1, len(history) + 1))
    convergence_axis.plot(generations, [value * 100 for value in history],
                          marker="o", label="Cel mai bun", clip_on=False)
    convergence_axis.plot(generations, [value * 100 for value in mean_history],
                          marker="s", label="Media populatiei", clip_on=False)
    convergence_axis.set_xlabel("Generatia")
    convergence_axis.set_ylabel("Acuratete CV (%)")
    convergence_axis.set_title("Convergenta DE")
    convergence_axis.set_xticks(generations)
    convergence_axis.set_xlim(0.5, len(generations) + 1)
    convergence_axis.set_ylim(max(0, min(mean_history) * 100 - 2), 100)
    convergence_axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    convergence_axis.yaxis.set_minor_locator(AutoMinorLocator())
    convergence_axis.grid(True, which="major")
    convergence_axis.grid(True, which="minor", axis="y", alpha=0.3)

    best_final = history[-1] * 100
    mean_final = mean_history[-1] * 100
    convergence_axis.annotate(f"{best_final:.2f}%", (generations[-1], best_final), textcoords="offset points", xytext=(0, 8), ha="center")
    convergence_axis.annotate(f"{mean_final:.2f}%", (generations[-1], mean_final), textcoords="offset points", xytext=(0, -15), ha="center")
    convergence_axis.legend(loc="lower right")
    figure.tight_layout()
    save_figure(figure, results_folder, "convergence.png")


def plot_confusion_matrix(splitted, y_pred, results_folder="results"):
    figure, confusion_matrix_axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(splitted["y_test"], y_pred, ax=confusion_matrix_axis)
    confusion_matrix_axis.set_title("Matricea de confuzie")
    figure.tight_layout()
    save_figure(figure, results_folder, "confusion_matrix.png")


def plot_digits(splitted, y_pred, results_folder="results"):
    digit_classes = np.unique(splitted["y_test"])
    figure, digit_axes = plt.subplots(1, len(digit_classes), figsize=(1.6 * len(digit_classes), 2.4))

    for digit_axis, digit_class in zip(digit_axes, digit_classes):
        index = np.where(splitted["y_test"] == digit_class)[0][0]
        real_label = splitted["y_test"][index]
        predicted_label = y_pred[index]
        title_color = "green" if predicted_label == real_label else "red"
        digit_axis.imshow(splitted["x_test"][index].reshape(8, 8), cmap="gray_r")
        digit_axis.set_title(f"pred {predicted_label}\nreal {real_label}", color=title_color)
        digit_axis.axis("off")

    figure.suptitle("Cate un exemplu din fiecare cifra pentru testare")
    figure.tight_layout()
    save_figure(figure, results_folder, "digits.png")