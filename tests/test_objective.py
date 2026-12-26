import numpy as np
import pytest

from src.data_loader import load_distance_matrix
from src.objective import (Evaluator, InvalidTourError, canonical_tour, edge_set, from_external,
                           to_external, tour_cost, verify_tour_cost)

# 4-city toy instance solvable by hand
TOY = np.array([[0, 1, 4, 2],
                [1, 0, 3, 5],
                [4, 3, 0, 6],
                [2, 5, 6, 0]], dtype=float)


def test_toy_manual_cost():
    # 0-1-2-3-0: 1 + 3 + 6 + 2 = 12
    assert tour_cost([0, 1, 2, 3], TOY) == 12
    # 0-2-1-3-0: 4 + 3 + 5 + 2 = 14
    assert tour_cost([0, 2, 1, 3], TOY) == 14


def test_closing_edge_included():
    open_path = TOY[0, 1] + TOY[1, 2] + TOY[2, 3]
    assert tour_cost([0, 1, 2, 3], TOY) - open_path == TOY[3, 0]


def test_production_and_independent_agree():
    D = load_distance_matrix()
    rng = np.random.default_rng(0)
    for _ in range(50):
        t = rng.permutation(42)
        assert tour_cost(t, D) == verify_tour_cost(t, D)


def test_rotation_and_reversal_invariance():
    D = load_distance_matrix()
    t = np.random.default_rng(1).permutation(42)
    c = tour_cost(t, D)
    for k in (1, 7, 41):
        assert tour_cost(np.roll(t, k), D) == c
    assert tour_cost(t[::-1], D) == c


@pytest.mark.parametrize("bad", [[0, 1, 2], [0, 1, 1, 3], [0, 1, 2, 4], [-1, 1, 2, 3], [0, 1, 2, 3, 0]])
def test_invalid_tours_rejected(bad):
    with pytest.raises(InvalidTourError):
        tour_cost(bad, TOY)
    with pytest.raises(InvalidTourError):
        verify_tour_cost(bad, TOY)


def test_evaluator_counts_and_budget():
    ev = Evaluator(TOY, budget=3)
    costs = ev.evaluate_batch(np.array([[0, 1, 2, 3], [0, 2, 1, 3]]))
    assert list(costs) == [12, 14] and ev.count == 2
    with pytest.raises(RuntimeError):
        ev.evaluate_batch(np.array([[0, 1, 2, 3], [1, 2, 3, 0]]))


def test_external_ids_roundtrip():
    t = [3, 0, 2, 1]
    assert to_external(t) == [4, 1, 3, 2]
    assert list(from_external(to_external(t))) == t


def test_equivalent_tours_same_edges_and_canonical():
    t = list(np.random.default_rng(2).permutation(10))
    rot = t[3:] + t[:3]
    rev = t[::-1]
    assert edge_set(t) == edge_set(rot) == edge_set(rev)
    assert len(edge_set(t)) == 10  # closing edge included
    assert canonical_tour(t) == canonical_tour(rot) == canonical_tour(rev)
