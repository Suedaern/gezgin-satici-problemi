"""Ant System (Dorigo, Maniezzo & Colorni, 1996) for the symmetric TSP, from scratch.

Every ant deposits Q/L on each edge of its tour (closing edge included) after
evaporation tau <- (1 - rho) * tau. No elitist ants, no local search.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np

from .objective import Evaluator


@dataclass
class ACOConfig:
    n_ants: int = 42
    alpha: float = 1.0
    beta: float = 4.0
    rho: float = 0.30
    q: float = 100.0
    initial_pheromone: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def aco_iterations_for_budget(cfg: ACOConfig, budget: int) -> int:
    if budget % cfg.n_ants != 0:
        raise ValueError(f"budget {budget} not divisible by n_ants={cfg.n_ants}")
    return budget // cfg.n_ants


def heuristic_matrix(D: np.ndarray) -> np.ndarray:
    """eta[i,j] = 1/D[i,j] for i != j; diagonal set to 0 (never selectable)."""
    eta = np.zeros_like(D, dtype=float)
    off = ~np.eye(D.shape[0], dtype=bool)
    eta[off] = 1.0 / D[off]
    return eta


def transition_probabilities(tau, eta, alpha, beta, current: int, visited: np.ndarray) -> np.ndarray:
    """P(current -> j) proportional to tau^alpha * eta^beta over unvisited j only."""
    w = (tau[current] ** alpha) * (eta[current] ** beta)
    w = np.where(visited, 0.0, w)
    total = w.sum()
    if not np.isfinite(total) or total <= 0.0:  # numerical fallback: uniform over unvisited
        w = (~visited).astype(float)
        total = w.sum()
    return w / total


def construct_tours(tau, eta, alpha, beta, n_ants: int, rng: np.random.Generator) -> np.ndarray:
    """Build n_ants tours in parallel with roulette-wheel selection (same rule as above)."""
    n = tau.shape[0]
    W = (tau ** alpha) * (eta ** beta)
    tours = np.empty((n_ants, n), dtype=np.int64)
    visited = np.zeros((n_ants, n), dtype=bool)
    rows = np.arange(n_ants)
    cur = rng.integers(0, n, size=n_ants)  # random starting cities
    tours[:, 0] = cur
    visited[rows, cur] = True
    for step in range(1, n):
        w = np.where(visited, 0.0, W[cur])
        cum = np.cumsum(w, axis=1)
        total = cum[:, -1]
        bad = ~np.isfinite(total) | (total <= 0.0)
        if np.any(bad):  # uniform fallback over unvisited cities
            w[bad] = (~visited[bad]).astype(float)
            cum[bad] = np.cumsum(w[bad], axis=1)
            total = cum[:, -1]
        r = rng.random(n_ants) * total
        nxt = np.minimum((cum <= r[:, None]).sum(axis=1), n - 1)
        if np.any(visited[rows, nxt]):
            raise RuntimeError("ACO selected an already visited city")
        tours[:, step] = nxt
        visited[rows, nxt] = True
        cur = nxt
    return tours


def update_pheromone(tau: np.ndarray, tours: np.ndarray, costs: np.ndarray, rho: float, q: float) -> np.ndarray:
    """Evaporation followed by Ant System deposition Q/L on every tour edge (incl. closing edge).

    Deposits are accumulated on the upper triangle and mirrored, so tau stays exactly symmetric.
    """
    n = tau.shape[0]
    a = tours
    b = np.roll(tours, -1, axis=1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    amount = np.repeat(q / costs, n)
    delta = np.zeros_like(tau)
    np.add.at(delta, (lo.ravel(), hi.ravel()), amount)
    delta = delta + delta.T
    return (1.0 - rho) * tau + delta


def run_aco(D: np.ndarray, cfg: ACOConfig, seed: int, budget: int) -> dict:
    """Run Ant System until exactly `budget` fitness evaluations have been spent."""
    n = D.shape[0]
    iterations = aco_iterations_for_budget(cfg, budget)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    eta = heuristic_matrix(D)
    tau = np.full((n, n), cfg.initial_pheromone, dtype=float)
    np.fill_diagonal(tau, 0.0)
    ev = Evaluator(D, budget)
    trace = np.empty(budget, dtype=float)
    history = []
    best_cost, best_tour = np.inf, None
    t0 = time.perf_counter()

    for it in range(1, iterations + 1):
        tours = construct_tours(tau, eta, cfg.alpha, cfg.beta, cfg.n_ants, rng)
        start = ev.count
        costs = ev.evaluate_batch(tours)
        trace[start: ev.count] = np.minimum(best_cost, np.minimum.accumulate(costs))
        i = int(np.argmin(costs))
        if costs[i] < best_cost:
            best_cost, best_tour = float(costs[i]), tours[i].copy()
        tau = update_pheromone(tau, tours, costs, cfg.rho, cfg.q)
        np.fill_diagonal(tau, 0.0)
        history.append({
            "iteration": it, "fe": ev.count, "best_so_far": best_cost,
            "mean_cost": float(costs.mean()), "elapsed_s": time.perf_counter() - t0,
        })

    runtime = time.perf_counter() - t0
    assert ev.count == budget
    return {
        "algorithm": "ACO", "seed": seed, "config": cfg.to_dict(), "best_cost": best_cost,
        "best_tour": best_tour, "fe": ev.count, "iterations": iterations,
        "runtime_s": runtime, "history": history, "trace": trace,
    }
