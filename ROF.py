import time

import numpy as np


def hunting_strategy(fox_index, t, num_dimensions, max_iter, best_fox, foxes):
    alpha = 2 - t * (2 / max_iter)
    beta = np.random.uniform(-1, 1, num_dimensions)
    D = np.abs(beta * best_fox - foxes[fox_index])
    new_position = best_fox - alpha * D
    return new_position


def social_behavior(fox_index, t, foxes, num_foxes):
    beta = np.random.uniform(0, 1)
    partner_index = np.random.choice([i for i in range(num_foxes) if i != fox_index])
    partner = foxes[partner_index]
    new_position = foxes[fox_index] + beta * (partner - foxes[fox_index])
    return new_position


def ROF(foxes, fobj, VRmin, VRmax, Max_iter):
    num_foxes, num_dimensions = foxes.shape[0], foxes.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]

    best_fox = np.zeros((num_dimensions, 1))
    best_fitness = float('inf')

    Convergence_curve = np.zeros((Max_iter, 1))

    t = 0
    ct = time.time()
    for t in range(Max_iter):
        fitness = np.apply_along_axis(fobj, 1, foxes)
        best_index = np.argmin(fitness)

        if fitness[best_index] < best_fitness:
            best_fitness = fitness[best_index]
            best_fox = foxes[best_index]

        for i in range(num_foxes):
            if np.random.rand() < 0.5:
                foxes[i] = hunting_strategy(i, t, num_dimensions, Max_iter, best_fox, foxes)
            else:
                foxes[i] = social_behavior(i, t, foxes, num_foxes)

        foxes = np.clip(foxes, lb, ub)
        Convergence_curve[t] = best_fitness
        t = t + 1
    best_fitness = Convergence_curve[Max_iter - 1][0]
    ct = time.time() - ct

    return best_fitness, Convergence_curve, best_fox, ct
