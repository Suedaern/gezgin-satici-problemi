"""Statistics, parameter selection, convergence metrics and route diversity.

All values are computed from the recorded result files (single source of truth).
"""
from __future__ import annotations

import json
import math

import numpy as np

from .data_loader import load_distance_matrix
from .experiments import (HIST, ROUTES, STATS, budget_of, environment_info, load_config, read_csv,
                          timestamp, write_csv)
from .objective import from_external, jaccard_edges, verify_tour_cost


def describe(values) -> dict:
    v = np.asarray(values, dtype=float)
    std = float(np.std(v, ddof=1)) if v.size > 1 else float("nan")
    mean = float(v.mean())
    return {"n": int(v.size), "min": float(v.min()), "max": float(v.max()), "mean": mean,
            "median": float(np.median(v)), "std": std, "cv": std / mean if mean else float("nan")}


def ok_rows(rows):
    return [r for r in rows if r["status"] == "ok"]


# ---------------------------------------------------------------- sensitivity / selection

def sensitivity_summary(tuning_rows: list[dict], cfg: dict) -> list[dict]:
    out = []
    for alg, key in (("GA", "ga"), ("ACO", "aco")):
        for order, value in enumerate(cfg[key]["candidates"]):
            runs = [r for r in tuning_rows if r["algorithm"] == alg and float(r["param_value"]) == value]
            good = ok_rows(runs)
            d = describe([float(r["final_cost"]) for r in good])
            out.append({"algorithm": alg, "parameter": cfg[key]["tuned_parameter"], "value": value,
                        "order": order, "n_runs": len(runs), "n_ok": len(good),
                        "best": d["min"], "worst": d["max"], "mean": round(d["mean"], 4),
                        "median": d["median"], "std": round(d["std"], 4),
                        "mean_runtime_s": round(float(np.mean([float(r["runtime_s"]) for r in good])), 4)})
    return out


def select_configuration(summary: list[dict], alg: str) -> dict:
    """Predefined rule: min mean cost -> lower std -> predefined candidate order."""
    cands = [s for s in summary if s["algorithm"] == alg and s["n_ok"] == s["n_runs"]]
    best = min(cands, key=lambda s: (float(s["mean"]), float(s["std"]), int(s["order"])))
    return {"parameter": best["parameter"], "value": float(best["value"]),
            "mean": float(best["mean"]), "std": float(best["std"])}


def save_selection(summary: list[dict], cfg: dict) -> dict:
    sel = {alg: select_configuration(summary, alg) for alg in ("GA", "ACO")}
    payload = {"selection_rule": "minimum mean final cost over tuning seeds; ties -> lower sample std; "
                                 "then predefined candidate order",
               "tuning_seeds": cfg["tuning_seeds"], "fe_budget": budget_of(cfg),
               "selected_at": timestamp(), **sel}
    with open(STATS / "selected_parameters.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return sel


def load_selection() -> dict:
    with open(STATS / "selected_parameters.json", "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {alg: data[alg] for alg in ("GA", "ACO")}


# ---------------------------------------------------------------- convergence

def load_trace(alg: str, seed: int) -> np.ndarray:
    return np.load(HIST / f"{alg.lower()}_seed{seed}_trace.npy")


def checkpoint_fes(budget: int, fractions) -> list[int]:
    return [int(math.floor(f * budget)) for f in fractions]


def normalized_auc(trace: np.ndarray) -> float:
    """Area under the best-so-far step curve over FE 1..B divided by B (= mean best-so-far cost).

    Convergence-efficiency metric (lower is better); unrelated to classification ROC-AUC.
    """
    return float(np.mean(trace))


def convergence_tables(final_rows, cfg) -> tuple[list[dict], dict]:
    budget = budget_of(cfg)
    fracs = cfg["checkpoint_fractions"]
    fes = checkpoint_fes(budget, fracs)
    rows, agg = [], {}
    for alg in ("GA", "ACO"):
        seeds = [int(r["seed"]) for r in ok_rows(final_rows) if r["algorithm"] == alg]
        per_cp = {f: [] for f in fracs}
        aucs = []
        for s in seeds:
            tr = load_trace(alg, s)
            aucs.append(normalized_auc(tr))
            for f, fe in zip(fracs, fes):
                val = float(tr[fe - 1])
                per_cp[f].append(val)
                rows.append({"algorithm": alg, "seed": s, "fraction": f, "fe": fe, "best_so_far": val})
        for f, fe in zip(fracs, fes):
            d = describe(per_cp[f])
            rows.append({"algorithm": alg, "seed": "mean", "fraction": f, "fe": fe, "best_so_far": round(d["mean"], 4)})
            rows.append({"algorithm": alg, "seed": "std", "fraction": f, "fe": fe, "best_so_far": round(d["std"], 4)})
        agg[alg] = {"checkpoints": {str(f): describe(per_cp[f]) for f in fracs},
                    "auc_per_seed": dict(zip(map(str, seeds), aucs)), "auc": describe(aucs)}
    return rows, agg


# ---------------------------------------------------------------- diversity

def route_diversity(final_rows, reference_tour=None) -> tuple[list[dict], dict]:
    rows, agg = [], {}
    for alg in ("GA", "ACO"):
        runs = [r for r in ok_rows(final_rows) if r["algorithm"] == alg]
        tours = [from_external(r["best_route"].split()) for r in runs]
        sims = []
        for i in range(len(tours)):
            for j in range(i + 1, len(tours)):
                s = jaccard_edges(tours[i], tours[j])
                sims.append(s)
                rows.append({"algorithm": alg, "seed_a": runs[i]["seed"], "seed_b": runs[j]["seed"],
                             "jaccard_similarity": round(s, 4)})
        identical = sum(1 for s in sims if s == 1.0)
        agg[alg] = {"mean_pairwise_jaccard": float(np.mean(sims)), "min_pairwise_jaccard": float(np.min(sims)),
                    "max_pairwise_jaccard": float(np.max(sims)), "identical_pairs": identical,
                    "n_pairs": len(sims)}
        if reference_tour is not None:
            ref = [jaccard_edges(t, reference_tour) for t in tours]
            agg[alg]["mean_jaccard_to_reference_optimal_tour"] = float(np.mean(ref))
    return rows, agg


# ---------------------------------------------------------------- final summary

def final_summary(final_rows, cfg, D) -> list[dict]:
    opt = cfg["reference_optimum"]["value"]
    out = []
    for alg in ("GA", "ACO"):
        runs = [r for r in final_rows if r["algorithm"] == alg]
        good = ok_rows(runs)
        costs = [float(r["final_cost"]) for r in good]
        rts = [float(r["runtime_s"]) for r in good]
        d = describe(costs)
        best = min(good, key=lambda r: (float(r["final_cost"]), int(r["seed"])))
        route = from_external(best["best_route"].split())
        out.append({
            "algorithm": alg, "n_runs": len(runs), "n_ok": len(good),
            "min": d["min"], "max": d["max"], "mean": round(d["mean"], 4), "median": d["median"],
            "std": round(d["std"], 4), "cv": round(d["cv"], 6), "range": d["max"] - d["min"],
            "runtime_mean_s": round(float(np.mean(rts)), 4), "runtime_std_s": round(float(np.std(rts, ddof=1)), 4),
            "fe_per_s_mean": round(float(np.mean([int(r["fe"]) / float(r["runtime_s"]) for r in good])), 1),
            "fe_counts": ";".join(sorted({r["fe"] for r in good})),
            "gap_best_pct": round(100 * (d["min"] - opt) / opt, 4),
            "gap_mean_pct": round(100 * (d["mean"] - opt) / opt, 4),
            "best_seed": int(best["seed"]), "best_route": best["best_route"],
            "best_route_verified_cost": verify_tour_cost(route, D),
        })
    return out


def write_route_files(summary_rows) -> None:
    for s in summary_rows:
        with open(ROUTES / f"{s['algorithm'].lower()}_best_route.txt", "w", encoding="utf-8") as fh:
            fh.write(f"# {s['algorithm']} best final route (1-based city IDs, closed tour)\n")
            fh.write(f"# seed: {s['best_seed']}\n")
            fh.write(f"# reported_cost: {s['min']}\n")
            fh.write(f"# independently_verified_cost: {s['best_route_verified_cost']}\n")
            fh.write(s["best_route"] + "\n")


def run_analysis(stage_times: dict | None = None) -> dict:
    cfg = load_config()
    D = load_distance_matrix()
    tuning = read_csv(STATS / "tuning_runs.csv")
    final = read_csv(STATS / "final_runs.csv")
    sens = sensitivity_summary(tuning, cfg)
    write_csv(STATS / "sensitivity_summary.csv", sens, list(sens[0].keys()))
    summ = final_summary(final, cfg, D)
    write_csv(STATS / "summary_stats.csv", summ, list(summ[0].keys()))
    write_route_files(summ)
    cp_rows, conv = convergence_tables(final, cfg)
    write_csv(STATS / "convergence_checkpoints.csv", cp_rows, list(cp_rows[0].keys()))
    ref_tour = np.arange(D.shape[0])  # dataset-order tour; its cost equals the TSPLIB optimum (checked below)
    ref_ok = verify_tour_cost(ref_tour, D) == cfg["reference_optimum"]["value"]
    div_rows, div = route_diversity(final, ref_tour if ref_ok else None)
    write_csv(STATS / "route_diversity.csv", div_rows, list(div_rows[0].keys()))

    all_runs = tuning + final
    summary = {
        "generated_at": timestamp(), "environment": environment_info(), "fe_budget": budget_of(cfg),
        "reduced_budget_used": bool(cfg.get("use_reduced_budget")),
        "reference_optimum": {**cfg["reference_optimum"], "dataset_order_tour_cost_equals_optimum": ref_ok},
        "selected_parameters": load_selection(),
        "experiment_counts": {"tuning_runs": len(tuning), "final_runs": len(final),
                              "failed_runs": sum(1 for r in all_runs if r["status"] != "ok")},
        "total_optimization_runtime_s": round(sum(float(r["runtime_s"]) for r in ok_rows(all_runs)), 3),
        "stage_wall_times_s": stage_times or {},
        "sensitivity": sens, "final_summary": summ,
        "per_seed": {alg: {r["seed"]: float(r["final_cost"]) for r in ok_rows(final) if r["algorithm"] == alg}
                     for alg in ("GA", "ACO")},
        "convergence": conv, "route_diversity": div,
    }
    prev = STATS / "summary.json"
    if prev.exists() and not stage_times:  # keep previously recorded stage wall times on re-analysis
        try:
            summary["stage_wall_times_s"] = json.load(open(prev, encoding="utf-8")).get("stage_wall_times_s", {})
        except Exception:
            pass
    with open(prev, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary
