import json
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
import config
from common.DifferentialEvolution import DifferentialEvolution
from fitness import kernels, make_fitness
from plot import (plot_confusion_matrix, plot_convergence, plot_convergence_comparison,
                  plot_gridsearch_heatmap, plot_methods_comparison)


CSV_FILES = {
    "plant_pca": "train_features_pca.csv",
    "plant_raw": "train_features_raw.csv",
}
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")



def load_csv(dataset_name):
    dataframe = pd.read_csv(os.path.join(HERE, CSV_FILES[dataset_name]))
    labels = dataframe["class"].to_numpy()
    data = dataframe.drop(columns=["file", "class"]).to_numpy(dtype=float)
    return data, labels


def make_split_csv(dataset_name, seed=42):
    data, labels = load_csv(dataset_name)

    (n_samples, n_features), n_classes = data.shape, np.unique(labels).size
    print(f"{dataset_name}: # classes: {n_classes}; # samples: {n_samples}; # features: {n_features}")

    x_train, x_test, y_train, y_test = train_test_split( data, labels, test_size=0.2, random_state=seed, stratify=labels)
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
    }


def run(population_size, no_genes, upper_genes_limit, lower_genes_limit, max_generations, f, cr, seed, dataset_name):

    splitted = make_split_csv(dataset_name, seed=seed)

    diff_evolution = DifferentialEvolution(
        population_size=population_size,
        no_genes=no_genes,
        upper_genes_limit=upper_genes_limit,
        lower_genes_limit=lower_genes_limit,
        max_generations=max_generations,
        f=f,
        cr=cr,
        seed=seed,
        fitness_function=make_fitness(splitted, n_jobs=-1, use_scaler=False),
    )

    best, best_cv, history, mean_history = diff_evolution.evolve(minimize=False, show_neam_history=True)
    C, gamma, kernel = 10 ** best[0], 10 ** best[1], kernels[min(int(best[2]), len(kernels) - 1)]
    print(f"C: {C}, gamma: {gamma}, kernel: {kernel}")

    model = SVC(kernel=kernel, C=C, gamma=gamma, max_iter=200000)
    model.fit(splitted["x_train"], splitted["y_train"])
    y_pred = model.predict(splitted["x_test"])
    accuracy = accuracy_score(splitted["y_test"], y_pred)

    results_folder = os.path.join(RESULTS_DIR, dataset_name, f"seed_{seed}", "de")
    plot_convergence(history, mean_history, results_folder)
    plot_confusion_matrix(splitted, y_pred, results_folder)

    return C, gamma, kernel, accuracy, history, best_cv, best



def evaluate_on_test(model, splitted, results_folder):
    model.fit(splitted["x_train"], splitted["y_train"])
    y_pred = model.predict(splitted["x_test"])
    accuracy = accuracy_score(splitted["y_test"], y_pred)
    plot_confusion_matrix(splitted, y_pred, results_folder)
    return accuracy


def run_gridsearch(dataset_name, seed, n_points=8):
    splitted = make_split_csv(dataset_name, seed=seed)

    C_values = np.logspace(config.lower_genes_limit[0], config.upper_genes_limit[0], n_points)
    gamma_values = np.logspace(config.lower_genes_limit[1], config.upper_genes_limit[1], n_points)
    param_grid = [
        {"svc__kernel": ["linear"], "svc__C": C_values},
        {"svc__kernel": ["poly", "rbf", "sigmoid"], "svc__C": C_values, "svc__gamma": gamma_values},
    ]

    pipeline = make_pipeline(SVC(max_iter=200000))
    search = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
    search.fit(splitted["x_train"], splitted["y_train"])

    params = search.best_params_
    C, gamma, kernel = params["svc__C"], params.get("svc__gamma", "scale"), params["svc__kernel"]
    print(f"C: {C}, gamma: {gamma}, kernel: {kernel}")

    results_folder = os.path.join(RESULTS_DIR, dataset_name, f"seed_{seed}", "gridsearch")
    accuracy = evaluate_on_test(search.best_estimator_, splitted, results_folder)

    scores = [
        {"kernel": p["svc__kernel"], "C": float(p["svc__C"]),
         "gamma": float(p["svc__gamma"]) if "svc__gamma" in p else None, "cv_accuracy": float(score)}
        for p, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])
    ]
    plot_gridsearch_heatmap(scores, results_folder)

    return C, gamma, kernel, accuracy, search.best_score_, {"grid_scores": scores}


def run_default(dataset_name, seed):
    splitted = make_split_csv(dataset_name, seed=seed)

    model = make_pipeline(SVC())
    cv_scores = cross_val_score(model, splitted["x_train"], splitted["y_train"], cv=5, scoring="accuracy", n_jobs=-1)

    svc = model.named_steps["svc"]
    C, gamma, kernel = svc.C, svc.gamma, svc.kernel
    print(f"C: {C}, gamma: {gamma}, kernel: {kernel}")

    results_folder = os.path.join(RESULTS_DIR, dataset_name, f"seed_{seed}", "default")
    accuracy = evaluate_on_test(model, splitted, results_folder)

    return C, gamma, kernel, accuracy, cv_scores.mean(), {}




def run_de(dataset_name, seed):
    C, gamma, kernel, accuracy, history, best_cv, _ = run(
        population_size=config.population_size,
        no_genes=config.no_genes,
        upper_genes_limit=config.upper_genes_limit,
        lower_genes_limit=config.lower_genes_limit,
        max_generations=config.max_generations,
        f=config.f,
        cr=config.cr,
        seed=seed,
        dataset_name=dataset_name)
    return C, gamma, kernel, accuracy, best_cv, {"history": [float(value) for value in history]}



METHODS = {"de": run_de, "gridsearch": run_gridsearch, "default": run_default}
SEEDS = [42, 0, 1, 2, 3]
if __name__ == "__main__":
    dataset_name = f"plant_{sys.argv[1] if len(sys.argv) > 1 else 'pca'}"

    results = {name: [] for name in METHODS}
    for seed in SEEDS:
        for name, method in METHODS.items():
            print(f"\n===== {name} | seed {seed} =====")
            start = time.perf_counter()
            C, gamma, kernel, accuracy, best_cv, extra = method(dataset_name, seed)
            results[name].append({
                "seed": seed,
                "cv_accuracy": float(best_cv),
                "test_accuracy": float(accuracy),
                "C": float(C),
                "gamma": gamma if isinstance(gamma, str) else float(gamma),
                "kernel": kernel,
                "duration": time.perf_counter() - start,
                **extra,
            })
        de, gridsearch, default = (results[name][-1] for name in ("de", "gridsearch", "default"))
        plot_convergence_comparison(de["history"], gridsearch["cv_accuracy"], default["cv_accuracy"],
                                    os.path.join(RESULTS_DIR, dataset_name, f"seed_{seed}"))

    summary = {}
    print(f"\n===== {dataset_name}: medie pe {len(SEEDS)} seed-uri =====")
    for name, runs in results.items():
        test = np.array([r["test_accuracy"] for r in runs])
        cv = np.array([r["cv_accuracy"] for r in runs])
        duration = np.array([r["duration"] for r in runs])
        summary[name] = {
            "test_mean": test.mean(), "test_std": test.std(),
            "cv_mean": cv.mean(), "cv_std": cv.std(),
            "duration_mean": duration.mean(),
            "runs": runs,
        }
        print(f"{name:>10}: test {test.mean():.4f} +- {test.std():.4f} | cv {cv.mean():.4f} +- {cv.std():.4f} | {duration.mean():.1f}s")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(RESULTS_DIR, f"comparison_{dataset_name}.json")
    with open(output_path, "w") as file:
        json.dump(summary, file, indent=4)
    print(f"Rezultate salvate in: {output_path}")
    plot_methods_comparison(summary, os.path.join(RESULTS_DIR, dataset_name))
