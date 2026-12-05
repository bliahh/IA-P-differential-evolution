import os

from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.DifferentialEvolution import *
from fitness import kernels
from sklearn.svm import SVC

from hiperparams.dataset import make_split
from hiperparams.fitness import make_fitness
from hiperparams.plot import  plot_convergence, plot_confusion_matrix, plot_digits

DATASETS = [
    "digits",
    "wine",
    "breast_cancer",
    "iris",
    "vehicle",
    "penguin"
]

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

    results_folder = os.path.join("results", dataset_name)
    plot_convergence(history,mean_history, results_folder)
    plot_confusion_matrix(splitted, y_pred, results_folder)
    if dataset_name == "digits":
        plot_digits(splitted, y_pred, results_folder)


    return C,gamma,kernel,accuracy,history,best_cv,best


if __name__ == "__main__":

    for dataset_name in DATASETS:
        C, gamma, kernel, accuracy, history, best_cv, best = run(
            population_size=15,
            no_genes=3,
            upper_genes_limit=[5, 0, 4],
            lower_genes_limit=[-2, -5, 0],
            max_generations=20,
            f=0.8,
            cr=0.9,
            seed=42,
            dataset_name=dataset_name)
        print(f"CV: {best_cv:.4f}   Test: {accuracy:.4f}")



