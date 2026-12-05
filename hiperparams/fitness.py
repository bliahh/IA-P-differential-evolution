import time

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import make_split
from sklearn.svm import SVC
SEED = 42

kernels = ['linear','poly','rbf','sigmoid']


def make_fitness(splitted):
    def fitness(chromosome):

        C = 10 ** chromosome[0]
        gamma = 10 ** chromosome[1]
        kernel = kernels[min(int(chromosome[2]), len(kernels)-1)]

        model = make_pipeline(StandardScaler(), SVC( C=C,
                                                            gamma=gamma,
                                                            kernel=kernel,
                                                            max_iter=200000))

        start = time.perf_counter()
        scores = cross_val_score(model,splitted['x_train'],splitted['y_train'],cv=5,scoring='accuracy')
        duration = time.perf_counter() - start
        print(f"Accuracy: {scores.mean()*100} +- {scores.std()*100}% computed in {duration} seconds")
        return scores.mean()
    return fitness