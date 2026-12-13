import numpy as np


class Chromosome:
    """
    retine un cromosom
    """
    def __init__(self,genes,val_fitness_function):
        """
        constructorul clasei cromosom: contine urmatoarele
        :param genes: vector numpy care reprezinta genele
        :param val_fitness_function: valoarea calculata a functie de fitness aplicata pe cromosom
        """
        self.genes = np.asarray(genes)
        self.val_fitness_function = val_fitness_function
