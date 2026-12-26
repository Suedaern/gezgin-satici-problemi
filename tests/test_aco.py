import numpy as np
import pytest

from src.ant_colony import (ACOConfig, aco_iterations_for_budget, construct_tours, heuristic_matrix,
                            run_aco, transition_probabilities, update_pheromone)
from src.data_loader import load_distance_matrix

SMALL_BUDGET = 42 * 10


@pytest.fixture(scope="module")
def D():
    return load_distance_matrix()


def test_heuristic_from_distance(D):
    eta = heuristic_matrix(D)
    assert np.all(np.diag(eta) == 0)
    assert eta[0, 1] == pytest.approx(1 / D[0, 1])
    assert np.all(np.isfinite(eta))


def test_constructed_tours_are_permutations(D):
    tau = np.ones_like(D)
    tours = construct_tours(tau, heuristic_matrix(D), 1.0, 4.0, 42, np.random.default_rng(0))
    for t in tours:
        assert sorted(t.tolist()) == list(range(42))


def test_transition_probabilities_valid(D):
    tau = np.random.default_rng(1).uniform(0.1, 2.0, D.shape)
    tau = (tau + tau.T) / 2
    eta = heuristic_matrix(D)
    visited = np.zeros(42, dtype=bool); visited[[0, 5, 9]] = True
    p = transition_probabilities(tau, eta, 1.0, 4.0, 0, visited)
    assert p.sum() == pytest.approx(1.0)
    assert np.all(p >= 0) and np.all(p[visited] == 0)
    expected = tau[0] * eta[0] ** 4
    expected[visited] = 0
    assert np.allclose(p, expected / expected.sum())


def test_transition_fallback_on_underflow():
    tau = np.zeros((4, 4))
    eta = np.ones((4, 4))
    visited = np.array([True, False, True, False])
    p = transition_probabilities(tau, eta, 1.0, 1.0, 0, visited)
    assert np.allclose(p, [0, 0.5, 0, 0.5])


def test_pheromone_evaporation_and_deposit():
    tau = np.full((4, 4), 2.0); np.fill_diagonal(tau, 0)
    tours = np.array([[0, 1, 2, 3]])
    new = update_pheromone(tau, tours, np.array([10.0]), rho=0.5, q=100.0)
    # tour edges: 2*0.5 + 100/10 = 11 ; non-tour edges (0-2, 1-3): 1
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        assert new[a, b] == pytest.approx(11.0)
    assert new[0, 2] == pytest.approx(1.0) and new[1, 3] == pytest.approx(1.0)


def test_closing_edge_deposit_and_symmetry():
    tau = np.ones((5, 5)); np.fill_diagonal(tau, 0)
    tours = np.array([[2, 0, 4, 1, 3], [1, 3, 0, 2, 4]])
    new = update_pheromone(tau, tours, np.array([20.0, 25.0]), rho=0.3, q=100.0)
    assert np.array_equal(new, new.T)
    assert new[3, 2] > 0.7  # closing edge 3->2 of the first tour received deposit
    assert new[3, 2] == pytest.approx(0.7 + 100 / 20)


def test_run_pheromone_healthy_and_tours_valid(D):
    r = run_aco(D, ACOConfig(), seed=3, budget=SMALL_BUDGET)
    assert sorted(r["best_tour"].tolist()) == list(range(42))
    assert np.all(np.diff(r["trace"]) <= 0)
    # pheromone matrix after many updates: recompute through a short manual loop
    rng = np.random.default_rng(0)
    eta = heuristic_matrix(D)
    tau = np.ones_like(D); np.fill_diagonal(tau, 0)
    for _ in range(30):
        tours = construct_tours(tau, eta, 1.0, 4.0, 42, rng)
        costs = D[tours, np.roll(tours, -1, axis=1)].sum(axis=1)
        tau = update_pheromone(tau, tours, costs, 0.3, 100.0)
        np.fill_diagonal(tau, 0)
        assert np.all(np.isfinite(tau)) and np.all(tau >= 0) and np.array_equal(tau, tau.T)


def test_reproducible(D):
    a = run_aco(D, ACOConfig(), seed=11, budget=SMALL_BUDGET)
    b = run_aco(D, ACOConfig(), seed=11, budget=SMALL_BUDGET)
    assert a["best_cost"] == b["best_cost"] and np.array_equal(a["best_tour"], b["best_tour"])
    assert np.array_equal(a["trace"], b["trace"])


def test_exact_budget(D):
    assert aco_iterations_for_budget(ACOConfig(), 24570) == 585
    assert aco_iterations_for_budget(ACOConfig(), 12138) == 289
    r = run_aco(D, ACOConfig(), seed=2, budget=SMALL_BUDGET)
    assert r["fe"] == SMALL_BUDGET and r["history"][-1]["fe"] == SMALL_BUDGET
    with pytest.raises(ValueError):
        aco_iterations_for_budget(ACOConfig(), 24571)
