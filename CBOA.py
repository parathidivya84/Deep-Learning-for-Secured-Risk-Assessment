import time
import numpy as np


# Chef-Based Optimization Algorithm (CBOA)
def CBOA(population, objective_function, VRmin, VRmax, max_iterations):
    population_size, dimension = population.shape[0], population.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]
    alpha = 0.5
    beta = 0.5
    # Evaluate initial population
    fitness = objective_function(population[:])

    # Find the best individual
    best_index = np.argmin(fitness)
    best_solution = population[best_index]
    best_fitness = fitness[best_index]

    Convergence_curve = np.zeros((max_iterations, 1))

    t = 0
    ct = time.time()
    for t in range(max_iterations):
        for i in range(population_size):
            # Generate a random index different from the current index
            j = np.random.choice([idx for idx in range(population_size) if idx != i])

            # Chef hat exchange operator
            if fitness[i] < fitness[j]:
                population[i] = population[i] + alpha * (population[i] - population[j])
            else:
                population[i] = population[i] + beta * (population[i] - population[j])

            # Clip position to stay within bounds
            population[i] = np.clip(population[i], lb, ub)

            # Evaluate fitness
            current_fitness = objective_function(population[i])

            # Update the best solution if a better one is found
            if current_fitness < best_fitness:
                best_solution = population[i]
                best_fitness = current_fitness
        Convergence_curve[t] = best_fitness
        t = t + 1
    best_fitness = Convergence_curve[max_iterations - 1][0]
    ct = time.time() - ct

    return best_fitness, Convergence_curve, best_solution, ct
