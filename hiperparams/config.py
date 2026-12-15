import os

results_name = "smoke_test"
results_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), results_name)

population_size=15
no_genes=3
upper_genes_limit=[5, 2, 4]
lower_genes_limit=[-2, -5, 0]
max_generations=20
f=0.8
cr=0.9
seed=42


DATASETS = [
    "digits",
    "wine",
    # "breast_cancer",
    # "iris",
    # "vehicle",
    # "penguin",
    # "penguins_sex",
    # "penguins_island",
    # "madelon",
    # "diabetes_pima",
    # "olivetti",
]
