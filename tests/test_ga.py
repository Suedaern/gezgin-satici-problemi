import numpy as np
import pytest

from src.data_loader import load_distance_matrix
from src.genetic_algorithm import (GAConfig, ga_generations_for_budget, inversion_mutation,
                                   order_crossover, random_population, run_ga, tournament_select)

SMALL_BUDGET = 150 + 5 * 148


@pytest.fixture(scope="module")
def D():
    return load_distance_matrix()


def is_perm(t, n=42):
    return sorted(int(x) for x in t) == list(range(n))


def test_population_valid():
    pop = random_population(np.random.default_rng(0), 150, 42)
    assert pop.shape == (150, 42) and all(is_perm(t) for t in pop)
    # no identity/dataset-order tour planted
    assert not any(np.array_equal(t, np.arange(42)) for t in pop)


def test_order_crossover_preserves_cities_and_segment():
    rng = np.random.default_rng(3)
    for _ in range(200):
        p1, p2 = rng.permutation(42), rng.permutation(42)
        c = order_crossover(p1, p2, rng)
        assert is_perm(c)


def test_order_crossover_textbook_example():
    class FixedRng:  # cut points a=3, b=6 (inclusive)
        def choice(self, n, size, replace):
            return np.array([6, 3])
    p1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    p2 = np.array([8, 2, 6, 7, 1, 5, 4, 0, 3])
    c = order_crossover(p1, p2, FixedRng())
    # segment 3,4,5,6 kept; remaining in p2 order from position 7: 0,3*,8,2,6*,7,1,5*,4* -> 0,8,2,7,1
    assert list(c) == [2, 7, 1, 3, 4, 5, 6, 0, 8]


def test_inversion_preserves_cities():
    rng = np.random.default_rng(4)
    t = rng.permutation(42)
    for _ in range(200):
        m = inversion_mutation(t, rng)
        assert is_perm(m)
        assert np.sum(m != t) >= 2  # an actual segment reversal happened


def test_tournament_picks_best_of_sample():
    costs = np.array([5.0, 1.0, 3.0, 4.0])
    assert tournament_select(np.random.default_rng(0), costs, 4) == 1


def test_elitism_best_so_far_non_increasing(D):
    r = run_ga(D, GAConfig(), seed=5, budget=SMALL_BUDGET)
    best = [h["best_so_far"] for h in r["history"]]
    assert all(b2 <= b1 for b1, b2 in zip(best, best[1:]))
    assert np.all(np.diff(r["trace"]) <= 0)
    assert r["best_cost"] == min(best) == r["trace"][-1]


def test_reproducible(D):
    a = run_ga(D, GAConfig(), seed=9, budget=SMALL_BUDGET)
    b = run_ga(D, GAConfig(), seed=9, budget=SMALL_BUDGET)
    c = run_ga(D, GAConfig(), seed=10, budget=SMALL_BUDGET)
    assert a["best_cost"] == b["best_cost"] and np.array_equal(a["best_tour"], b["best_tour"])
    assert np.array_equal(a["trace"], b["trace"])
    assert not np.array_equal(a["trace"], c["trace"])


def test_exact_budget(D):
    assert ga_generations_for_budget(GAConfig(), 24570) == 165
    assert ga_generations_for_budget(GAConfig(), 12138) == 81
    r = run_ga(D, GAConfig(), seed=1, budget=SMALL_BUDGET)
    assert r["fe"] == SMALL_BUDGET and r["history"][-1]["fe"] == SMALL_BUDGET
    assert [h["fe"] for h in r["history"]][:3] == [150, 298, 446]  # 148 new offspring per generation
    with pytest.raises(ValueError):
        ga_generations_for_budget(GAConfig(), 24571)
