"""Command-line entry point.

    python src/tsp_solver.py --smoke      # quick correctness/performance check
    python src/tsp_solver.py --run-all    # tuning (18 runs) -> selection -> final (10 runs) -> analysis -> figures
    python src/tsp_solver.py --verify     # independent consistency checks of all saved results
    python src/tsp_solver.py --analyze    # recompute statistics from saved runs
    python src/tsp_solver.py --figures    # regenerate figures from saved runs

Completed expensive stages are skipped unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # allow `python src/tsp_solver.py` from the project root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import analysis, experiments, visualization  # noqa: E402
from src.data_loader import load_distance_matrix  # noqa: E402
from src.objective import from_external, validate_tour, verify_tour_cost  # noqa: E402


def cmd_smoke() -> None:
    rows, est = experiments.smoke_test()
    for r in rows:
        print(f"{r['algorithm']}: cost={r['final_cost']} verified={r['verified_cost']} fe={r['fe']} "
              f"t={r['runtime_s']}s status={r['status']} -> est. full run {r['estimated_full_run_s']}s")
    print(f"Estimated time for all 28 scientific runs: {est / 60:.1f} min "
          f"({'full budget OK' if est < 3600 else 'exceeds 1 h: consider reduced budget'})")


def cmd_run_all(force: bool) -> None:
    experiments.ensure_dirs()
    cfg = experiments.load_config()
    times = {}
    fresh = force or not (experiments.STATS / "final_runs.csv").exists()
    t = time.perf_counter()
    print(f"FE budget per run: {experiments.budget_of(cfg)}")
    print("Stage 2a: parameter sensitivity (tuning seeds)")
    tuning = experiments.run_tuning(force)
    times["tuning"] = round(time.perf_counter() - t, 2)
    sel_path = experiments.STATS / "selected_parameters.json"
    if sel_path.exists() and not force:
        selected = analysis.load_selection()
        print(f"[skip] selection already saved: {selected}")
    else:
        sens = analysis.sensitivity_summary(tuning, cfg)
        experiments.write_csv(experiments.STATS / "sensitivity_summary.csv", sens, list(sens[0].keys()))
        selected = analysis.save_selection(sens, cfg)
        print(f"Selected: {selected}")
    t = time.perf_counter()
    print("Stage 2b: final repeated-seed study")
    experiments.run_final(selected, force)
    times["final"] = round(time.perf_counter() - t, 2)
    print("Stage 3: analysis and figures")
    analysis.run_analysis(stage_times=times if fresh else None)
    print("Figures:", ", ".join(visualization.make_all_figures()))


def cmd_verify() -> int:
    """Re-check every saved result independently of the optimization code."""
    D = load_distance_matrix()
    cfg = experiments.load_config()
    budget = experiments.budget_of(cfg)
    S = experiments.STATS
    problems = []
    rows = experiments.read_csv(S / "tuning_runs.csv") + experiments.read_csv(S / "final_runs.csv")
    for r in rows:
        tag = f"{r['experiment_type']} {r['algorithm']} seed={r['seed']} {r['param_name']}={r['param_value']}"
        if r["status"] != "ok":
            problems.append(f"{tag}: status {r['status']}")
            continue
        tour = from_external(r["best_route"].split())
        validate_tour(tour, D.shape[0])
        c = verify_tour_cost(tour, D)
        if c != float(r["final_cost"]):
            problems.append(f"{tag}: cost {r['final_cost']} != verified {c}")
        if int(r["fe"]) != budget:
            problems.append(f"{tag}: FE {r['fe']} != budget {budget}")
    print(f"Checked {len(rows)} run records (routes, costs, FE = {budget}).")
    if len([r for r in rows if r["experiment_type"] == "tuning"]) != 18:
        problems.append("expected 18 tuning runs")
    if len([r for r in rows if r["experiment_type"] == "final"]) != 10:
        problems.append("expected 10 final runs")
    if set(cfg["tuning_seeds"]) & set(cfg["final_seeds"]):
        problems.append("tuning and final seeds overlap")
    # selection rule re-applied from raw tuning runs
    sens = analysis.sensitivity_summary(experiments.read_csv(S / "tuning_runs.csv"), cfg)
    saved = analysis.load_selection()
    for alg in ("GA", "ACO"):
        if analysis.select_configuration(sens, alg)["value"] != saved[alg]["value"]:
            problems.append(f"{alg}: saved selection does not follow the rule")
    # summaries vs raw
    final = experiments.read_csv(S / "final_runs.csv")
    for s in experiments.read_csv(S / "summary_stats.csv"):
        d = analysis.describe([float(r["final_cost"]) for r in final if r["algorithm"] == s["algorithm"]])
        for k in ("min", "max", "median"):
            if abs(d[k] - float(s[k])) > 1e-9:
                problems.append(f"summary {s['algorithm']} {k} mismatch")
        if abs(d["mean"] - float(s["mean"])) > 1e-3 or abs(d["std"] - float(s["std"])) > 1e-3:
            problems.append(f"summary {s['algorithm']} mean/std mismatch")
        rf = experiments.ROUTES / f"{s['algorithm'].lower()}_best_route.txt"
        lines = [ln for ln in rf.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
        c = verify_tour_cost(from_external(lines[0].split()), D)
        if c != float(s["min"]):
            problems.append(f"route file {rf.name}: verified {c} != reported {s['min']}")
        else:
            print(f"{s['algorithm']} best route file verified: cost {c:.0f}")
    # convergence traces non-increasing and consistent with final cost
    for r in final:
        tr = analysis.load_trace(r["algorithm"], int(r["seed"]))
        if tr.size != budget or np.any(np.diff(tr) > 0) or tr[-1] != float(r["final_cost"]):
            problems.append(f"trace {r['algorithm']} seed {r['seed']} inconsistent")
    for name in ("convergence", "boxplot", "ga_best_route", "aco_best_route",
                 "parameter_sensitivity", "convergence_checkpoints"):
        for ext in ("pdf", "png"):
            if not (experiments.FIGS / f"{name}.{ext}").exists():
                problems.append(f"missing figure {name}.{ext}")
    if problems:
        print("VERIFY FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("VERIFY PASSED: all routes valid, costs independently confirmed, equal FE budgets, "
          "summaries consistent with raw runs, figures present.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="DANTZIG42 GA vs ACO experiments")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run-all", action="store_true")
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--figures", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun stages even if results exist")
    a = p.parse_args(argv)
    if not any([a.smoke, a.run_all, a.analyze, a.figures, a.verify]):
        p.print_help()
        return 0
    if a.smoke:
        cmd_smoke()
    if a.run_all:
        cmd_run_all(a.force)
    if a.analyze:
        s = analysis.run_analysis()
        print(json.dumps(s["final_summary"], indent=2, ensure_ascii=False))
    if a.figures:
        print("Figures:", ", ".join(visualization.make_all_figures()))
    if a.verify:
        return cmd_verify()
    return 0


if __name__ == "__main__":
    sys.exit(main())
