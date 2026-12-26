import json

import numpy as np
import pytest

from src import analysis, experiments
from src.data_loader import load_distance_matrix
from src.objective import edge_set, from_external, verify_tour_cost

S = experiments.STATS
HAVE_RESULTS = (S / "final_runs.csv").exists() and (S / "summary_stats.csv").exists()
needs_results = pytest.mark.skipif(not HAVE_RESULTS, reason="experiments not yet run")


def test_seeds_disjoint_and_budgets_exact():
    cfg = experiments.load_config()
    assert not set(cfg["tuning_seeds"]) & set(cfg["final_seeds"])
    assert len(cfg["final_seeds"]) >= 5
    for b in (cfg["fe_budget"], cfg["reduced_fe_budget"]):
        assert (b - 150) % 148 == 0 and b % 42 == 0


def test_selection_rule_synthetic():
    rows = [
        {"algorithm": "GA", "parameter": "mutation_rate", "value": 0.15, "order": 0, "n_runs": 3, "n_ok": 3, "mean": 800, "std": 5},
        {"algorithm": "GA", "parameter": "mutation_rate", "value": 0.25, "order": 1, "n_runs": 3, "n_ok": 3, "mean": 790, "std": 9},
        {"algorithm": "GA", "parameter": "mutation_rate", "value": 0.35, "order": 2, "n_runs": 3, "n_ok": 3, "mean": 790, "std": 4},
        {"algorithm": "ACO", "parameter": "rho", "value": 0.2, "order": 0, "n_runs": 3, "n_ok": 3, "mean": 720, "std": 3},
        {"algorithm": "ACO", "parameter": "rho", "value": 0.3, "order": 1, "n_runs": 3, "n_ok": 3, "mean": 720, "std": 3},
    ]
    assert analysis.select_configuration(rows, "GA")["value"] == 0.35   # tie on mean -> lower std
    assert analysis.select_configuration(rows, "ACO")["value"] == 0.2   # full tie -> predefined order


def test_describe_uses_sample_std():
    d = analysis.describe([1, 2, 3, 4])
    assert d["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))


def test_reversed_rotated_tours_same_edge_set():
    t = list(range(42))
    assert edge_set(t) == edge_set(t[::-1]) == edge_set(t[17:] + t[:17])


@needs_results
def test_saved_selection_follows_rule():
    cfg = experiments.load_config()
    sens = analysis.sensitivity_summary(experiments.read_csv(S / "tuning_runs.csv"), cfg)
    saved = analysis.load_selection()
    for alg in ("GA", "ACO"):
        assert analysis.select_configuration(sens, alg)["value"] == saved[alg]["value"]


@needs_results
def test_histories_non_increasing_and_complete():
    cfg = experiments.load_config()
    for r in experiments.read_csv(S / "final_runs.csv"):
        tr = analysis.load_trace(r["algorithm"], int(r["seed"]))
        assert tr.size == experiments.budget_of(cfg)
        assert np.all(np.diff(tr) <= 0)
        assert tr[-1] == float(r["final_cost"])


@needs_results
def test_summary_matches_raw_runs():
    final = experiments.read_csv(S / "final_runs.csv")
    summary = {r["algorithm"]: r for r in experiments.read_csv(S / "summary_stats.csv")}
    js = json.load(open(S / "summary.json", encoding="utf-8"))
    for alg in ("GA", "ACO"):
        costs = [float(r["final_cost"]) for r in final if r["algorithm"] == alg]
        assert len(costs) == 5
        assert float(summary[alg]["mean"]) == pytest.approx(np.mean(costs), abs=1e-3)
        assert float(summary[alg]["std"]) == pytest.approx(np.std(costs, ddof=1), abs=1e-3)
        assert float(summary[alg]["min"]) == min(costs)
        assert sorted(js["per_seed"][alg].values()) == sorted(costs)


@needs_results
def test_saved_routes_match_reported_costs():
    D = load_distance_matrix()
    summary = {r["algorithm"]: r for r in experiments.read_csv(S / "summary_stats.csv")}
    for alg in ("GA", "ACO"):
        text = (experiments.ROUTES / f"{alg.lower()}_best_route.txt").read_text(encoding="utf-8")
        route = [ln for ln in text.splitlines() if not ln.startswith("#")][0].split()
        assert verify_tour_cost(from_external(route), D) == float(summary[alg]["min"])
    for r in experiments.read_csv(S / "final_runs.csv") + experiments.read_csv(S / "tuning_runs.csv"):
        assert verify_tour_cost(from_external(r["best_route"].split()), D) == float(r["final_cost"])
