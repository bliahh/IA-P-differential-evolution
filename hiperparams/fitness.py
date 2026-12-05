from sklearn.model_selection import cross_val_score

from dataset import make_split
from sklearn.svm import SVC
SEED = 42

kernels = ['linear','poly','rbf','sigmoid']
splitted = make_split(SEED)



def fitness(chromosome):

    C = 10 ** chromosome[0]
    gamma = 10 ** chromosome[1]
    kernel = kernels[min(int(chromosome[2]), len(kernels)-1)]

    model = SVC(C=C, gamma=gamma, kernel=kernel)

    scores = cross_val_score(model,splitted['x_train'],splitted['y_train'],cv=5,scoring='accuracy')

    print(f"Accuracy: {scores.mean()*100} +- {scores.std()*100}%")
    return scores.mean()