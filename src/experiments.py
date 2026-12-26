"""Experiment runner: smoke test, parameter sensitivity (tuning) and final repeated-seed study."""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .ant_colony import ACOConfig, run_aco
from .data_loader import PROJECT_ROOT, dataset_hashes, load_distance_matrix
from .genetic_algorithm import GAConfig, run_ga
from .objective import to_external, validate_tour, verify_tour_cost

CONFIG_FILE = PROJECT_ROOT / "configs" / "experiment.json"
RESULTS = PROJECT_ROOT / "results"
STATS = RESULTS / "statistics"
HIST = RESULTS / "histories"
ROUTES = RESULTS / "routes"
FIGS = RESULTS / "figures"

RUN_FIELDS = ["algorithm", "experiment_type", "param_name", "param_value", "config", "seed",
              "final_cost", "verified_cost", "best_route", "fe", "iterations", "runtime_s", "status"]


def ensure_dirs() -> None:
    for d in (STATS, HIST, ROUTES, FIGS):
        d.mkdir(parents=True, exist_ok=True)


def load_config(path: Path = CONFIG_FILE) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if set(cfg["tuning_seeds"]) & set(cfg["final_seeds"]):
        raise ValueError("tuning and final seeds must be disjoint")
    return cfg


def budget_of(cfg: dict) -> int:
    return cfg["reduced_fe_budget"] if cfg.get("use_reduced_budget") else cfg["fe_budget"]


def make_alg_config(alg: str, cfg: dict, value=None):
    if alg == "GA":
        params = dict(cfg["ga"]["defaults"])
        if value is not None:
            params[cfg["ga"]["tuned_parameter"]] = value
        return GAConfig(**params)
    params = dict(cfg["aco"]["defaults"])
    if value is not None:
        params[cfg["aco"]["tuned_parameter"]] = value
    return ACOConfig(**params)


def run_algorithm(alg: str, D: np.ndarray, alg_cfg, seed: int, budget: int) -> dict:
    return (run_ga if alg == "GA" else run_aco)(D, alg_cfg, seed, budget)


def execute_run(alg, D, alg_cfg, seed, budget, experiment_type, param_name, param_value) -> tuple[dict, dict | None]:
    """Run once, validate the result independently and build a CSV record."""
    row = {"algorithm": alg, "experiment_type": experiment_type, "param_name": param_name,
           "param_value": param_value, "config": json.dumps(alg_cfg.to_dict(), sort_keys=True), "seed": seed}
    try:
        res = run_algorithm(alg, D, alg_cfg, seed, budget)
        validate_tour(res["best_tour"], D.shape[0])
        verified = verify_tour_cost(res["best_tour"], D)
        ok = verified == res["best_cost"] and res["fe"] == budget
        row.update(final_cost=res["best_cost"], verified_cost=verified,
                   best_route=" ".join(map(str, to_external(res["best_tour"]))), fe=res["fe"],
                   iterations=res["iterations"], runtime_s=round(res["runtime_s"], 4),
                   status="ok" if ok else "validation_failed")
        return row, res
    except Exception as exc:  # failed runs are recorded, never silently dropped
        row.update(final_cost="", verified_cost="", best_route="", fe="", iterations="",
                   runtime_s="", status=f"failed: {exc!r}")
        return row, None


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_history(res: dict, prefix: str) -> None:
    hist = res["history"]
    with open(HIST / f"{prefix}_history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    np.save(HIST / f"{prefix}_trace.npy", res["trace"])  # best-so-far after every FE


def environment_info() -> dict:
    def pkg(name):
        try:
            return __import__(name).__version__
        except Exception:
            return "not installed"
    cpu = platform.processor()
    try:
        if sys.platform == "win32":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name; "
                                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                                 capture_output=True, text=True, timeout=30).stdout.split("\n")
            cpu, ram = out[0].strip(), out[1].strip().replace(",", ".") + " GB"
        else:
            ram = "unknown"
    except Exception:
        ram = "unknown"
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "os": platform.platform(), "cpu": cpu, "ram": ram,
            "numpy": pkg("numpy"), "matplotlib": pkg("matplotlib"), "pytest": pkg("pytest"),
            "dataset_sha256": dataset_hashes()}


# ---------------------------------------------------------------- stages

def smoke_test() -> tuple[list[dict], float]:
    """Quick correctness/performance check on small budgets (never part of scientific results).

    GA: 150 + 10*148 = 1630 FE, ACO: 39*42 = 1638 FE (smallest exact budgets near 1600).
    Returns the run rows and an estimate of the total time of all 28 scientific runs.
    """
    D = load_distance_matrix()
    cfg = load_config()
    out = []
    for alg, b in (("GA", 150 + 10 * 148), ("ACO", 42 * 39)):
        row, res = execute_run(alg, D, make_alg_config(alg, cfg), seed=0, budget=b,
                               experiment_type="smoke", param_name="", param_value="")
        out.append(row)
    full = budget_of(cfg)
    for r in out:
        per_fe = float(r["runtime_s"]) / int(r["fe"])
        r["estimated_full_run_s"] = round(per_fe * full, 2)
    est_total = sum(r["estimated_full_run_s"] for r in out) * 14  # 14 runs per algorithm
    return out, est_total


def run_tuning(force: bool = False) -> list[dict]:
    ensure_dirs()
    path = STATS / "tuning_runs.csv"
    if path.exists() and not force:
        print(f"[skip] {path.name} already exists (use --force to rerun)")
        return read_csv(path)
    cfg, D = load_config(), load_distance_matrix()
    budget = budget_of(cfg)
    rows = []
    for alg, key in (("GA", "ga"), ("ACO", "aco")):
        pname = cfg[key]["tuned_parameter"]
        for value in cfg[key]["candidates"]:
            for seed in cfg["tuning_seeds"]:
                row, _ = execute_run(alg, D, make_alg_config(alg, cfg, value), seed, budget, "tuning", pname, value)
                rows.append(row)
                print(f"  tuning {alg} {pname}={value} seed={seed}: cost={row['final_cost']} "
                      f"t={row['runtime_s']}s [{row['status']}]")
    write_csv(path, rows, RUN_FIELDS)
    return read_csv(path)


def run_final(selected: dict, force: bool = False) -> list[dict]:
    ensure_dirs()
    path = STATS / "final_runs.csv"
    if path.exists() and not force:
        print(f"[skip] {path.name} already exists (use --force to rerun)")
        return read_csv(path)
    cfg, D = load_config(), load_distance_matrix()
    budget = budget_of(cfg)
    rows = []
    for alg in ("GA", "ACO"):
        sel = selected[alg]
        for seed in cfg["final_seeds"]:
            alg_cfg = make_alg_config(alg, cfg, sel["value"])
            row, res = execute_run(alg, D, alg_cfg, seed, budget, "final", sel["parameter"], sel["value"])
            rows.append(row)
            if res is not None:
                save_history(res, f"{alg.lower()}_seed{seed}")
            print(f"  final {alg} seed={seed}: cost={row['final_cost']} t={row['runtime_s']}s [{row['status']}]")
    write_csv(path, rows, RUN_FIELDS)
    return read_csv(path)


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
