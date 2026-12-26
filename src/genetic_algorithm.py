"""Generational Genetic Algorithm for the symmetric TSP (implemented from scratch).

Permutation encoding, tournament selection, Order Crossover (OX),
inversion mutation and elitism. No local search, no seeded strong tours.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np

from .objective import Evaluator


@dataclass
class GAConfig:
    population_size: int = 150
    crossover_rate: float = 0.85
    mutation_rate: float = 0.25
    tournament_size: int = 4
    elitism: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


def ga_generations_for_budget(cfg: GAConfig, budget: int) -> int:
    """Generations so that P + G*(P - elitism) == budget exactly."""
    per_gen = cfg.population_size - cfg.elitism
    rest = budget - cfg.population_size
    if rest < 0 or rest % per_gen != 0:
        raise ValueError(f"budget {budget} not reachable exactly with P={cfg.population_size}, e={cfg.elitism}")
    return rest // per_gen


def random_population(rng: np.random.Generator, size: int, n: int) -> np.ndarray:
    return np.array([rng.permutation(n) for _ in range(size)], dtype=np.int64)


def tournament_select(rng: np.random.Generator, costs: np.ndarray, k: int) -> int:
    """Index of the lowest-cost individual among k drawn without replacement."""
    contenders = rng.choice(costs.size, size=k, replace=False)
    return int(contenders[np.argmin(costs[contenders])])


def order_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """OX: copy p1[a..b]; fill remaining slots (from b+1, wrapping) in p2's order from b+1."""
    n = p1.size
    a, b = np.sort(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=np.int64)
    child[a:b + 1] = p1[a:b + 1]
    in_segment = np.zeros(n, dtype=bool)
    in_segment[p1[a:b + 1]] = True
    donor = np.roll(p2, -(b + 1))
    fill = donor[~in_segment[donor]]
    positions = np.roll(np.arange(n), -(b + 1))[: n - (b - a + 1)]
    child[positions] = fill
    return child


def inversion_mutation(tour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reverse the segment between two distinct random positions (inclusive)."""
    i, j = np.sort(rng.choice(tour.size, size=2, replace=False))
    out = tour.copy()
    out[i:j + 1] = out[i:j + 1][::-1]
    return out


def population_diversity(pop: np.ndarray, best: np.ndarray) -> float:
    """Mean edge-Jaccard distance (1 - similarity) of the population to its best tour."""
    n = best.size
    adj = np.zeros((n, n), dtype=bool)
    nxt = np.roll(best, -1)
    adj[best, nxt] = True
    adj[nxt, best] = True
    shared = adj[pop, np.roll(pop, -1, axis=1)].sum(axis=1)
    jac = shared / (2 * n - shared)
    return float(np.mean(1.0 - jac))


def run_ga(D: np.ndarray, cfg: GAConfig, seed: int, budget: int) -> dict:
    """Run the GA until exactly `budget` fitness evaluations have been spent."""
    n = D.shape[0]
    P, e = cfg.population_size, cfg.elitism
    generations = ga_generations_for_budget(cfg, budget)
    rng_init, rng_sel, rng_cx, rng_mut = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4))
    ev = Evaluator(D, budget)
    trace = np.empty(budget, dtype=float)  # best-so-far after each FE
    history = []
    t0 = time.perf_counter()

    pop = random_population(rng_init, P, n)
    costs = ev.evaluate_batch(pop)
    trace[: ev.count] = np.minimum.accumulate(costs)
    best_idx = int(np.argmin(costs))
    best_cost, best_tour = float(costs[best_idx]), pop[best_idx].copy()

    def record(gen):
        history.append({
            "generation": gen, "fe": ev.count, "best_so_far": best_cost,
            "mean_cost": float(costs.mean()), "diversity": population_diversity(pop, best_tour),
            "elapsed_s": time.perf_counter() - t0,
        })

    record(0)
    n_off = P - e
    for gen in range(1, generations + 1):
        elite_idx = np.argsort(costs, kind="stable")[:e]
        offspring = []
        while len(offspring) < n_off:
            p1 = pop[tournament_select(rng_sel, costs, cfg.tournament_size)]
            p2 = pop[tournament_select(rng_sel, costs, cfg.tournament_size)]
            if rng_cx.random() < cfg.crossover_rate:
                children = [order_crossover(p1, p2, rng_cx), order_crossover(p2, p1, rng_cx)]
            else:
                children = [p1.copy(), p2.copy()]
            for c in children:
                if rng_mut.random() < cfg.mutation_rate:
                    c = inversion_mutation(c, rng_mut)
                if len(offspring) < n_off:
                    offspring.append(c)
        offspring = np.array(offspring, dtype=np.int64)
        start = ev.count
        off_costs = ev.evaluate_batch(offspring)  # elites keep cached fitness: not re-evaluated
        trace[start: ev.count] = np.minimum(best_cost, np.minimum.accumulate(off_costs))
        pop = np.vstack([pop[elite_idx], offspring])
        costs = np.concatenate([costs[elite_idx], off_costs])
        i = int(np.argmin(costs))
        if costs[i] < best_cost:
            best_cost, best_tour = float(costs[i]), pop[i].copy()
        record(gen)

    runtime = time.perf_counter() - t0
    assert ev.count == budget
    return {
        "algorithm": "GA", "seed": seed, "config": cfg.to_dict(), "best_cost": best_cost,
        "best_tour": best_tour, "fe": ev.count, "iterations": generations,
        "runtime_s": runtime, "history": history, "trace": trace,
    }
