"""Closed-tour TSP objective, independent verification and edge-set utilities.

Internal city indices are zero-based; externally reported routes use one-based IDs.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


class InvalidTourError(ValueError):
    """Raised when a tour is not a permutation of 0..n-1."""


def validate_tour(tour, n: int) -> np.ndarray:
    """Return the tour as an int array after checking it is a permutation of 0..n-1."""
    t = np.asarray(tour)
    if t.ndim != 1 or t.size != n:
        raise InvalidTourError(f"tour must contain exactly {n} cities, got {t.size}")
    if not np.issubdtype(t.dtype, np.integer):
        if not np.all(np.equal(np.mod(t, 1), 0)):
            raise InvalidTourError("tour entries must be integers")
        t = t.astype(np.int64)
    if t.min() < 0 or t.max() >= n:
        raise InvalidTourError("tour contains out-of-range city indices")
    if np.unique(t).size != n:
        raise InvalidTourError("tour contains duplicated cities")
    return t.astype(np.int64, copy=False)


def tour_cost(tour, D: np.ndarray) -> float:
    """Production objective: f(pi) = sum_i D[pi_i, pi_{i+1}] + D[pi_n, pi_1]."""
    t = validate_tour(tour, D.shape[0])
    return float(D[t, np.roll(t, -1)].sum())


def verify_tour_cost(tour, D: np.ndarray) -> float:
    """Independent cost check by explicit edge-by-edge summation (no NumPy fancy indexing).

    Deliberately does not call tour_cost(); used for post-hoc validation only.
    """
    cities = [int(c) for c in tour]
    n = len(D)
    if len(cities) != n or sorted(cities) != list(range(n)):
        raise InvalidTourError("verification: tour is not a valid permutation")
    total = 0.0
    for k in range(n):
        a = cities[k]
        b = cities[(k + 1) % n]  # the last step wraps around: closing edge
        total += float(D[a][b])
    return total


class Evaluator:
    """Objective wrapper that counts fitness evaluations (FE).

    One FE = one objective evaluation of one complete candidate tour.
    """

    def __init__(self, D: np.ndarray, budget: int | None = None):
        self.D = D
        self.n = D.shape[0]
        self.budget = budget
        self.count = 0

    def remaining(self) -> int:
        return np.inf if self.budget is None else self.budget - self.count

    def evaluate_batch(self, tours: np.ndarray) -> np.ndarray:
        """Evaluate a (m, n) array of tours; each row counts as one FE."""
        tours = np.atleast_2d(tours)
        m = tours.shape[0]
        if self.budget is not None and self.count + m > self.budget:
            raise RuntimeError("fitness evaluation budget exceeded")
        for t in tours:
            validate_tour(t, self.n)
        costs = self.D[tours, np.roll(tours, -1, axis=1)].sum(axis=1)
        self.count += m
        return costs.astype(float)


def to_external(tour) -> list:
    """Zero-based internal tour -> one-based city IDs."""
    return [int(c) + 1 for c in tour]


def from_external(route) -> np.ndarray:
    return np.asarray([int(c) - 1 for c in route], dtype=np.int64)


def edge_set(tour) -> frozenset:
    """Undirected edge set including the closing edge (rotation/reversal invariant)."""
    t = [int(c) for c in tour]
    n = len(t)
    return frozenset(tuple(sorted((t[k], t[(k + 1) % n]))) for k in range(n))


def jaccard_edges(a, b) -> float:
    ea, eb = edge_set(a), edge_set(b)
    return len(ea & eb) / len(ea | eb)


def mean_pairwise_jaccard(tours) -> tuple[float, list]:
    """Mean edge-Jaccard similarity over all unordered pairs of tours."""
    pairs = [(i, j, jaccard_edges(tours[i], tours[j])) for i, j in combinations(range(len(tours)), 2)]
    return float(np.mean([p[2] for p in pairs])), pairs


def canonical_tour(tour) -> list:
    """Rotate to start at city 0 and pick the direction with the smaller second city."""
    t = [int(c) for c in tour]
    k = t.index(0)
    t = t[k:] + t[:k]
    if t[-1] < t[1]:
        t = [t[0]] + t[1:][::-1]
    return t
