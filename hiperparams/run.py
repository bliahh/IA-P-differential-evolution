import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common.DifferentialEvolution import *
from fitness import kernels
from sklearn.svm import SVC
from hiperparams.dataset import make_split
from hiperparams.fitness import make_fitness
from hiperparams.plot import  plot_convergence, plot_confusion_matrix, plot_digits
import config



def run_default(splitted):
    default_model = make_pipeline(StandardScaler(), SVC())

    default_cv = cross_val_score(default_model, splitted["x_train"], splitted["y_train"], cv=5, scoring="accuracy").mean()

    default_model.fit(splitted["x_train"], splitted["y_train"])

    default_accuracy = accuracy_score(splitted["y_test"], default_model.predict(splitted["x_test"]))

    print(f"Default -> CV: {default_cv:.4f}   Test: {default_accuracy:.4f}")


    return default_cv,default_accuracy

def run(population_size,no_genes,upper_genes_limit,lower_genes_limit,max_generations,f,cr,seed,dataset_name):

    splitted = make_split(dataset_name= dataset_name, seed = seed)

    diff_evolution = DifferentialEvolution(
        population_size=population_size,
        no_genes=no_genes,
        upper_genes_limit=upper_genes_limit,
        lower_genes_limit=lower_genes_limit,
        max_generations=max_generations,
        f = f,
        cr = cr,
        seed = seed,
        fitness_function = make_fitness(splitted),
    )

    best, best_cv, history, mean_history = diff_evolution.evolve(minimize=False,show_neam_history = True)
    C, gamma, kernel = 10 ** best[0], 10 ** best[1],kernels[min(int(best[2]), len(kernels) - 1)]

    print(f"C: {C}, gamma: {gamma}, kernel: {kernel}")

    model = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, gamma=gamma))

    model.fit(splitted["x_train"],splitted["y_train"])

    y_pred = model.predict(splitted["x_test"])

    accuracy = accuracy_score(splitted["y_test"],y_pred)


    default_cv,default_accuracy = run_default(splitted=splitted)


    results_folder = os.path.join(config.results_folder, dataset_name)
    plot_convergence(history,mean_history, results_folder)
    plot_confusion_matrix(splitted, y_pred, results_folder)
    if dataset_name == "digits":
        plot_digits(splitted, y_pred, results_folder)


    return C,gamma,kernel,accuracy,history,best_cv,best,default_cv,default_accuracy


if __name__ == "__main__":
    summary = {}
    for dataset_name in config.DATASETS:
        start = time.perf_counter()
        C, gamma, kernel, accuracy, history, best_cv, best, default_cv, default_accuracy = run(
            population_size=config.population_size,
            no_genes=config.no_genes,
            upper_genes_limit=config.upper_genes_limit,
            lower_genes_limit=config.lower_genes_limit,
            max_generations=config.max_generations,
            f=config.f,
            cr=config.cr,
            seed=config.seed,
            dataset_name=dataset_name)
        print(f"CV: {best_cv:.4f}   Test: {accuracy:.4f}")
        summary[dataset_name] = {
            "cv_accuracy": float(best_cv),
            "test_accuracy": float(accuracy),
            "C": float(C),
            "gamma": float(gamma),
            "kernel": kernel,
            "duration": time.perf_counter() - start,
            "default_cv_accuracy": float(default_cv),
            "default_test_accuracy": float(default_accuracy),
        }
        os.makedirs(config.results_folder, exist_ok=True)
        summary_path = os.path.join(config.results_folder, "summary.json")
        with open(summary_path, "w") as file:
            json.dump(summary, file, indent=4)
        print(f"Rezultate salvate in: {summary_path}")


