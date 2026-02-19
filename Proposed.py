import time

import numpy as np


def update_position(individual, best, dim, lb, ub, w=0.5, c1=1.5, c2=1.5):
    score = individual
    currentfit = best['position']
    meanfit = np.mean(best['position'])
    worstfit = max(best['position'])
    r1 = currentfit / (meanfit + worstfit)
    r2 = currentfit / (meanfit + worstfit)
    new_velocity = w * individual['velocity'] + c1 * r1 * (
            individual['best_position'] - individual['position']) + c2 * r2 * (
                           best['position'] - individual['position'])
    new_position = individual['position'] + new_velocity

    # Clip new position to bounds
    for i in range(dim):
        new_position[i] = np.clip(new_position[i], lb[i], ub[i])

    return new_position, new_velocity


# Improved Sparrow Search Algorithm (ISSA) Starting line No. 7
def Proposed(population, objfun, VRmin, VRmax, max_iter):
    population_size, dim = population.shape[0], population.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]
    w = 0.5
    c1 = 1.5
    c2 = 1.5
    velocities = np.zeros((population_size, dim))
    personal_bests = population.copy()
    personal_best_scores = objfun(population)

    global_best = population[np.argmin(personal_best_scores)]
    global_best_score = np.min(personal_best_scores)
    Convergence_curve = np.zeros((max_iter, 1))

    t = 0
    ct = time.time()
    for t in range(max_iter):
        for i in range(population_size):

            fit = objfun(population)

            population[i], velocities[i] = update_position(
                {'position': population[i], 'velocity': velocities[i], 'best_position': personal_bests[i]},
                {'position': global_best}, dim, lb, ub
            )

            score = objfun(population[i])

            if score < personal_best_scores[i]:
                personal_bests[i] = population[i].copy()
                personal_best_scores[i] = score

            if score < global_best_score:
                global_best = population[i].copy()
                global_best_score = score
        Convergence_curve[t] = global_best_score
        t = t + 1

    global_best_score = Convergence_curve[max_iter - 1][0]
    ct = time.time() - ct

    return global_best_score, Convergence_curve, global_best, ct
