import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, MultipleLocator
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


def plot_gridsearch_heatmap(scores, results_folder="results"):

    kernel_names = ["linear", "poly", "rbf", "sigmoid"]
    C_values = sorted({s["C"] for s in scores})
    gamma_values = sorted({s["gamma"] for s in scores if s["gamma"] is not None})
    all_values = [s["cv_accuracy"] * 100 for s in scores]
    best = max(scores, key=lambda s: s["cv_accuracy"])

    figure, axes = plt.subplots(1, 4, figsize=(16, 5), layout="constrained",
                                gridspec_kw={"width_ratios": [1.2, len(gamma_values), len(gamma_values), len(gamma_values)]})
    for axis, kernel in zip(axes, kernel_names):
        # linear nu foloseste gamma, deci are o singura coloana
        columns = [None] if kernel == "linear" else gamma_values
        matrix = np.full((len(C_values), len(columns)), np.nan)
        for s in scores:
            if s["kernel"] == kernel:
                matrix[C_values.index(s["C"]), columns.index(s["gamma"])] = s["cv_accuracy"] * 100
        image = axis.imshow(matrix, origin="lower", aspect="auto", cmap="viridis",
                            vmin=min(all_values), vmax=max(all_values))
        for (row, column), value in np.ndenumerate(matrix):
            middle = (min(all_values) + max(all_values)) / 2
            axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=8,
                      color="black" if value > middle else "white")
        if kernel == best["kernel"]:
            axis.add_patch(plt.Rectangle((columns.index(best["gamma"]) - 0.5, C_values.index(best["C"]) - 0.5),
                                         1, 1, fill=False, edgecolor="red", linewidth=2.5))
        axis.set_title(kernel)
        axis.set_yticks(range(len(C_values)), [f"{np.log10(C):.0f}" for C in C_values])
        if kernel == "linear":
            axis.set_xticks([])
            axis.set_ylabel("log10(C)")
        else:
            axis.set_xticks(range(len(columns)), [f"{np.log10(gamma):.0f}" for gamma in columns])
            axis.set_xlabel("log10(gamma)")

    figure.colorbar(image, ax=axes, label="Acuratete CV (%)")
    figure.suptitle(f"Grid search: cel mai bun {best['cv_accuracy'] * 100:.2f}% (chenar rosu)")
    save_figure(figure, results_folder, "heatmap.png")
    plt.close(figure)


def plot_convergence_comparison(history, randomsearch_cv, default_cv, results_folder="results"):

    figure, axis = plt.subplots(figsize=(8, 5))
    generations = range(1, len(history) + 1)
    axis.plot(generations, [value * 100 for value in history], marker="o", color="tab:blue",
              label=f"DE, cel mai bun ({history[-1] * 100:.2f}%)")
    axis.axhline(randomsearch_cv * 100, color="tab:orange", linestyle="--",
                 label=f"Random search, final ({randomsearch_cv * 100:.2f}%)")
    axis.axhline(default_cv * 100, color="tab:green", linestyle=":", linewidth=2,
                 label=f"SVC default ({default_cv * 100:.2f}%)")
    axis.set_xlabel("Generatia DE")
    axis.set_ylabel("Acuratete CV (%)")
    axis.set_title("DE vs random search vs default")
    axis.set_xticks(generations)
    axis.grid(True, alpha=0.4)
    axis.legend(loc="best")
    figure.tight_layout()
    save_figure(figure, results_folder, "convergence_comparison.png")
    plt.close(figure)


def plot_methods_comparison(summary, results_folder="results"):
    labels = {"de": "DE", "randomsearch": "Random search", "default": "Default"}
    colors = {"de": "tab:blue", "randomsearch": "tab:orange", "default": "tab:green"}
    names = [name for name in labels if name in summary]
    x = np.arange(len(names))
    bar_labels = [labels[name] for name in names]
    bar_colors = [colors[name] for name in names]

    figure, (accuracy_axis, duration_axis) = plt.subplots(1, 2, figsize=(11, 5))
    means = np.array([summary[name]["test_mean"] for name in names]) * 100
    stds = np.array([summary[name]["test_std"] for name in names]) * 100
    # puncte, nu bare: axa nu porneste de la 0, iar barele ar exagera diferentele
    for i in range(len(names)):
        accuracy_axis.errorbar(x[i], means[i], yerr=stds[i], fmt="o", markersize=10, capsize=8, color=bar_colors[i])
        accuracy_axis.annotate(f"{means[i]:.2f} ± {stds[i]:.2f}%", (x[i], means[i] + stds[i]),
                               textcoords="offset points", xytext=(0, 8), ha="center")
    accuracy_axis.set_xticks(x, bar_labels)
    accuracy_axis.set_xlim(-0.6, len(names) - 0.4)
    accuracy_axis.margins(y=0.2)
    accuracy_axis.set_ylabel("Acuratete test (%)")
    accuracy_axis.set_title(f"Acuratete (medie ± std, {len(summary[names[0]]['runs'])} seed-uri)")
    accuracy_axis.yaxis.set_major_locator(MultipleLocator(0.5))
    accuracy_axis.grid(True, axis="y", alpha=0.4)

    bars = duration_axis.bar(x, [summary[name]["duration_mean"] for name in names], color=bar_colors)
    duration_axis.bar_label(bars, fmt="%.0f s", padding=3)
    duration_axis.set_xticks(x, bar_labels)
    duration_axis.set_ylabel("Durata medie (s)")
    duration_axis.set_title("Durata pe seed")
    duration_axis.margins(y=0.12)

    figure.tight_layout()
    save_figure(figure, results_folder, "methods_comparison.png")
    plt.close(figure)


def plot_methods_boxplot(summary, results_folder="results"):

    labels = {"de": "DE", "randomsearch": "Random search", "default": "Default"}
    colors = {"de": "tab:blue", "randomsearch": "tab:orange", "default": "tab:green"}
    names = [name for name in labels if name in summary]
    positions = np.arange(1, len(names) + 1)
    n_runs = len(summary[names[0]]["runs"])

    figure, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for axis, metric, title in zip(axes, ("test_accuracy", "cv_accuracy"), ("Acuratete test", "Acuratete CV")):
        values = [[r[metric] * 100 for r in summary[name]["runs"]] for name in names]

        boxes = axis.boxplot(values, positions=positions, widths=0.5, whis=(0, 100), patch_artist=True,
                             medianprops={"color": "black", "linewidth": 1.5})
        for position, name, box, runs in zip(positions, names, boxes["boxes"], values):
            box.set(facecolor=colors[name], alpha=0.4)
            offsets = np.linspace(-0.12, 0.12, len(runs)) if len(runs) > 1 else [0]
            axis.scatter(position + np.array(offsets), runs, color=colors[name], edgecolor="black",
                         linewidth=0.6, s=35, zorder=3)
            axis.annotate(f"mediana {np.median(runs):.2f}%", (position, max(runs)),
                          textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
        axis.set_xticks(positions, [labels[name] for name in names])
        axis.set_title(title)
        axis.margins(y=0.1)
        axis.yaxis.set_major_locator(MultipleLocator(0.5))
        axis.grid(True, axis="y", alpha=0.4)
    axes[0].set_ylabel("Acuratete (%)")
    figure.suptitle(f"Distributia rezultatelor pe {n_runs} seed-uri")
    figure.tight_layout()
    save_figure(figure, results_folder, "methods_boxplot.png")
    plt.close(figure)
