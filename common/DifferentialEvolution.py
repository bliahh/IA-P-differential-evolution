import numpy as np
from .Chromosome import Chromosome




class DifferentialEvolution:

    def __init__(self, population_size,fitness_function,no_genes,upper_genes_limit,lower_genes_limit,max_generations,f = 0.8,cr = 0.9,seed = 42):

        #marimea populatiei initiale
        self.population_size = population_size
        #functia de fitness
        self.fitness_function = fitness_function
        #numarul de gene a unui cromosom
        self.no_genes = no_genes
        #limita superioara domeniului de def. pentru valoarea unei gene
        self.upper_genes_limit = np.asarray(upper_genes_limit, dtype=float)
        #limita inferioara domeniului de def. pentru valoarea unei gene
        self.lower_genes_limit = np.asarray(lower_genes_limit, dtype=float)
        #factor de scalare
        self.F = f
        #crossover rate
        self.CR = cr
        self.max_generations = max_generations

        self.random_seed = np.random.default_rng(seed)

        self.population = self.initialize_population()






    def initialize_population(self):
        """
        initializare a populatiei, fiecare cromosom va avea genele initializate aleator in intervalul de def [min,max]
        :return: un vector de lungime self.population_size care contine tipuri Chromosome, care reprezinta populatia initiala
        """
        population = []
        for i in range(self.population_size):
            genes = self.lower_genes_limit + self.random_seed.random(self.no_genes) * (self.upper_genes_limit - self.lower_genes_limit)
            population.append(Chromosome(genes, self.compute_fitness(genes)))
        return population



    def compute_fitness(self,chromosome):
        """
        calculeaza functia de fitness
        :param chromosome: cromosomul pentru care se doreste calcularea fct de fitness
        :return: valoarea functiei de fitness a unui cromosom
        """
        return self.fitness_function(chromosome)

    def mutate(self,individ):
        """
        functie pentru mutatie, care cuprinde urmatoarele etape:
            1) determinarea multimii de candidatie pentru r1,r2,r3 (ai i != r1,r2,r3)
            2) alegere r1,r2,r3 in mod aleator din multimea de def
            3) Vi = r1 + F * (r2 - r3)
            4) daca V1 iese din dom de def. se va face clip
        :param individ:
        :return:
        """

        #construieste lista indiciilor indiviziilor,
        # excluzand individul i astfel incat i !=r1,r2,r3
        candidates = [k for k in range(self.population_size) if k != individ ]

        #aleg aleator r1,r2,r3 din candidati
        r1, r2, r3 = self.random_seed.choice(candidates, 3, replace=False)

        # Vi = r1 + F*(r2-r3)
        v_i = self.population[r1].genes + self.F*(self.population[r2].genes - self.population[r3].genes)

        #clip ca sa nu iasa din domeniu de definitie
        v_i_clipped = np.clip(v_i,self.lower_genes_limit,self.upper_genes_limit)

        return v_i_clipped

    # asta e incrucisarea binomiala din cursu 5 slide 10
    def crossover(self, individ, mutant):
        trial_vector = individ.copy()
        k = self.random_seed.integers(0, self.no_genes)
        for j in range(self.no_genes):
            if self.random_seed.random() < self.CR or j == k:
                trial_vector[j] = mutant[j]
        return trial_vector



    #curs 5 slide 14 (?) + populatie noua slide 16 17
    def selection(self,current,trial, minimize=True):

        f_trial = self.compute_fitness(trial)
        f_current = self.population[current].val_fitness_function

        if minimize:
            better = f_trial <= f_current
        else:
            better = f_trial >= f_current

        return better,f_trial


    def next_gen(self, minimize=True):
        new_population = []
        for i in range(self.population_size):
            mutant = self.mutate(i)
            trial = self.crossover(self.population[i].genes, mutant)

            better,f_trial = self.selection(current = i,trial = trial,minimize = minimize)

            if better:
                new_population.append(Chromosome(trial, f_trial))
            else:
                new_population.append(self.population[i])

        self.population = new_population





    def evolve(self,minimize = True,show_neam_history = False):
        history = []
        mean_history = []
        for generation in range(self.max_generations):


            self.next_gen(minimize)

            fitness_vals = [x.val_fitness_function for x in self.population]

            best_idx = np.argmin(fitness_vals) if minimize else np.argmax(fitness_vals)

            history.append(fitness_vals[best_idx])
            mean_history.append(np.mean(fitness_vals))
        if show_neam_history:
            return self.population[best_idx].genes, fitness_vals[best_idx], history, mean_history
        else:
            return self.population[best_idx].genes, fitness_vals[best_idx], history
