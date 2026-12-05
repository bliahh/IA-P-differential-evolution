import numpy as np

from sklearn.datasets import load_digits,load_iris,load_wine,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
from palmerpenguins import load_penguins as load_penguins_dataframe

def load_penguins(return_X_y=True):
    dataframe = load_penguins_dataframe()
    columns = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    dataframe = dataframe.dropna(subset=columns + ["species"])
    return dataframe[columns].to_numpy(), dataframe["species"].to_numpy()

def load_vehicle(return_X_y=True):
    return fetch_openml("vehicle", version=1, return_X_y=True, as_frame=False)



DATASETS = {
    "digits": load_digits,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
    "iris": load_iris,
    "vehicle": load_vehicle,
    "penguin": load_penguins
}


def make_split(dataset_name="digits",seed = 42):
    data, labels = DATASETS[dataset_name](return_X_y=True)

    (n_samples, n_features), n_classes = data.shape, np.unique(labels).size
    print(f"{dataset_name}: # classes: {n_classes}; # samples: {n_samples}; # features: {n_features}")


    x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=seed, stratify=labels)
    return {
        'x_train': x_train,
        'y_train': y_train,
        'x_test': x_test,
        'y_test': y_test,
    }