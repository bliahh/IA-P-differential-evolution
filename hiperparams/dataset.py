import numpy as np
import config
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml, load_digits, load_wine, load_breast_cancer, load_iris
from palmerpenguins import load_penguins as load_penguins_dataframe
from sklearn.datasets import fetch_olivetti_faces


PENGUIN_FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]



def load_penguins_by(target_column):
    dataframe = load_penguins_dataframe()
    dataframe = dataframe.dropna(subset=PENGUIN_FEATURES + [target_column])
    return dataframe[PENGUIN_FEATURES].to_numpy(), dataframe[target_column].to_numpy()


def load_penguins(return_X_y=True):
    return load_penguins_by("species")


def load_penguins_sex(return_X_y=True):
    return load_penguins_by("sex")


def load_penguins_island(return_X_y=True):
    return load_penguins_by("island")

def load_vehicle(return_X_y=True):
    return fetch_openml("vehicle", version=1, return_X_y=True, as_frame=False)

def load_madelon(return_X_y=True):
    return fetch_openml("madelon", version=1, return_X_y=True, as_frame=False, parser="liac-arff")

def load_diabetes_pima(return_X_y=True):
    return fetch_openml("diabetes", version=1, return_X_y=True, as_frame=False)


def load_olivetti(return_X_y=True):
    return fetch_olivetti_faces(return_X_y=True)



DATASETS_names = {
    "digits": load_digits,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
    "iris": load_iris,
    "vehicle": load_vehicle,
    "penguin": load_penguins,
    "penguins_sex": load_penguins_sex,
    "penguins_island": load_penguins_island,
    "madelon": load_madelon,
    "diabetes_pima": load_diabetes_pima,
    "olivetti": load_olivetti,
}


def make_split(dataset_name="digits",seed = 42):
    data, labels = DATASETS_names[dataset_name](return_X_y=True)

    (n_samples, n_features), n_classes = data.shape, np.unique(labels).size
    print(f"{dataset_name}: # classes: {n_classes}; # samples: {n_samples}; # features: {n_features}")


    x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=seed, stratify=labels)
    return {
        'x_train': x_train,
        'y_train': y_train,
        'x_test': x_test,
        'y_test': y_test,
    }