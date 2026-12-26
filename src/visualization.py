"""Publication figures (PDF + 300-dpi PNG) generated only from recorded result files."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import checkpoint_fes, load_trace  # noqa: E402
from .data_loader import load_coordinates, load_distance_matrix  # noqa: E402
from .experiments import FIGS, STATS, budget_of, load_config, read_csv  # noqa: E402
from .objective import from_external, verify_tour_cost  # noqa: E402

COLORS = {"GA": "#257de0", "ACO": "#f47230"}  # validated categorical slots 1-2
LABELS = {"GA": "GA", "ACO": "ACO"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def _save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    plt.close(fig)


def _final_ok(final_rows, alg):
    return [r for r in final_rows if r["algorithm"] == alg and r["status"] == "ok"]


def fig_convergence(final_rows, cfg, opt):
    budget = budget_of(cfg)
    fe = np.arange(1, budget + 1)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for alg in ("GA", "ACO"):
        traces = np.array([load_trace(alg, int(r["seed"])) for r in _final_ok(final_rows, alg)])
        m, s = traces.mean(axis=0), traces.std(axis=0, ddof=1)
        ax.fill_between(fe, m - s, m + s, color=COLORS[alg], alpha=0.18, linewidth=0)
        ax.plot(fe, m, color=COLORS[alg], lw=1.8, label=f"{LABELS[alg]} (ortalama ± 1 ss, n={len(traces)})")
    ax.axhline(opt, color=INK2, lw=1, ls="--")
    ax.text(budget * 0.99, opt + 4, f"optimum {opt}", ha="right", va="bottom", fontsize=7.5, color=INK2)
    # Only the budget checkpoints get vertical lines; regular x-grid lines would be confused with them.
    ax.grid(False, axis="x")
    for f in cfg["checkpoint_fractions"]:
        if f < 1:
            ax.axvline(f * budget, color=INK2, lw=0.9, ls=":", zorder=1)
            ax.text(f * budget + budget * 0.006, 1166, f"%{int(f * 100)}", ha="left", va="bottom",
                    fontsize=7.5, color=INK2)
    ax.set_xlim(0, budget)
    ax.set_ylim(opt - 25, 1300)
    ax.set_xlabel("Kümülatif uygunluk değerlendirmesi (FE)")
    ax.set_ylabel("En iyi tur maliyeti (şimdiye kadar)")
    ax.set_title("Yakınsama: 5 bağımsız koşunun ortalama en-iyi-maliyet eğrisi")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    ax.text(0.5, -0.24, "Y ekseni 1300'de kesilmiştir (GA'nın rastgele başlangıç turları daha yüksektir). "
             "Gölgeli bant: ± 1 örneklem ss.", ha="center", fontsize=7, color=INK2,
            transform=ax.transAxes)
    _save(fig, "convergence")


def fig_boxplot(final_rows, opt):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    data = [[float(r["final_cost"]) for r in _final_ok(final_rows, a)] for a in ("GA", "ACO")]
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2},
                    capprops={"color": INK2}, boxprops={"edgecolor": INK2})
    for patch, a in zip(bp["boxes"], ("GA", "ACO")):
        patch.set_facecolor(COLORS[a]); patch.set_alpha(0.25)
    offsets = np.linspace(-0.12, 0.12, 5)
    for k, (vals, a) in enumerate(zip(data, ("GA", "ACO")), start=1):
        order = np.argsort(vals, kind="stable")
        xs = k + offsets[: len(vals)]
        ax.scatter(xs, np.asarray(vals)[order], s=36, color=COLORS[a], edgecolor="white", linewidth=1.2, zorder=3)
    ax.axhline(opt, color=INK2, lw=1, ls="--")
    ax.text(2.45, opt + 2, f"optimum {opt}", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks([1, 2], [f"GA (n={len(data[0])})", f"ACO (n={len(data[1])})"])
    ax.set_ylabel("Nihai tur maliyeti")
    ax.set_title("Nihai maliyet dağılımı (5 tohum)")
    _save(fig, "boxplot")


def fig_route(alg, coords, D, summary_row):
    route = from_external(summary_row["best_route"].split())
    cost = verify_tour_cost(route, D)  # independent verification at plot time
    pad = 8
    xmin, xmax = coords[:, 0].min() - pad, coords[:, 0].max() + pad
    ymin, ymax = coords[:, 1].min() - pad, coords[:, 1].max() + pad
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    closed = np.append(route, route[0])
    ax.plot(coords[closed, 0], coords[closed, 1], color=COLORS[alg], lw=1.6, zorder=2)
    ax.scatter(coords[:, 0], coords[:, 1], s=22, color="white", edgecolor=INK, linewidth=0.9, zorder=3)
    s = route[0]
    ax.scatter([coords[s, 0]], [coords[s, 1]], s=110, marker="*", color=INK, zorder=4)
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i + 1), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=INK)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(f"{alg} en iyi turu (tohum {summary_row['best_seed']}) — "
                 f"doğrulanmış maliyet: {cost:.0f}")
    ax.text(0.5, -0.2, f"★ başlangıç şehri ({s + 1}). Koordinatlar yalnızca görselleştirme içindir; "
             "maliyet intercityDistance.txt matrisinden hesaplanmıştır.", ha="center", fontsize=7, color=INK2,
            transform=ax.transAxes)
    _save(fig, f"{alg.lower()}_best_route")


def fig_sensitivity(tuning_rows, sens_rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=False)
    spec = (("GA", "Mutasyon oranı ($p_m$)"), ("ACO", "Buharlaşma oranı ($\\rho$)"))
    for ax, (alg, xlabel) in zip(axes, spec):
        rows = [s for s in sens_rows if s["algorithm"] == alg]
        vals = [float(s["value"]) for s in rows]
        pos = np.arange(len(vals))
        for p, v in zip(pos, vals):
            pts = [float(r["final_cost"]) for r in tuning_rows
                   if r["algorithm"] == alg and float(r["param_value"]) == v and r["status"] == "ok"]
            ax.scatter(np.full(len(pts), p) + np.linspace(-0.08, 0.08, len(pts)), pts, s=18,
                       color=COLORS[alg], alpha=0.45, edgecolor="none", zorder=2)
        means = [float(s["mean"]) for s in rows]
        stds = [float(s["std"]) for s in rows]
        ax.errorbar(pos, means, yerr=stds, fmt="o-", color=COLORS[alg], ecolor=INK2, elinewidth=1,
                    capsize=3, ms=6, lw=1.4, zorder=3, label="ortalama ± 1 ss")
        for p, m in zip(pos, means):
            ax.annotate(f"{m:.1f}", (p, m), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK)
        ax.set_xticks(pos, [f"{v:.2f}" for v in vals])
        ax.set_xlim(-0.4, len(vals) - 0.4)
        ax.set_xlabel(xlabel)
        ax.set_title(f"{alg}: {len(rows)} ayar × 3 ayar tohumu")
        ax.legend(loc="best", frameon=False)
    axes[0].set_ylabel("Nihai tur maliyeti")
    fig.tight_layout()
    _save(fig, "parameter_sensitivity")


def fig_checkpoints(cp_rows, cfg):
    fracs = cfg["checkpoint_fractions"]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    pos = np.arange(len(fracs))
    for k, alg in enumerate(("GA", "ACO")):
        means = [float(r["best_so_far"]) for f in fracs for r in cp_rows
                 if r["algorithm"] == alg and r["seed"] == "mean" and float(r["fraction"]) == f]
        stds = [float(r["best_so_far"]) for f in fracs for r in cp_rows
                if r["algorithm"] == alg and r["seed"] == "std" and float(r["fraction"]) == f]
        x = pos + (-0.1 if k == 0 else 0.1)
        ax.errorbar(x, means, yerr=stds, fmt="o", color=COLORS[alg], ecolor=COLORS[alg], capsize=3,
                    ms=6, elinewidth=1.2, label=LABELS[alg])
        for xi, m in zip(x, means):
            ax.annotate(f"{m:.1f}", (xi, m), xytext=(-7, 0) if k == 0 else (7, 0), textcoords="offset points",
                        ha="right" if k == 0 else "left", va="center", fontsize=7, color=INK)
    fes = checkpoint_fes(budget_of(cfg), fracs)
    ax.set_xticks(pos, [f"%{int(f * 100)}\n({fe} FE)" for f, fe in zip(fracs, fes)])
    ax.set_xlim(-0.7, len(fracs) - 0.5)  # extra room on the left for the first GA value label
    ax.set_xlabel("FE bütçesinin oranı")
    ax.set_ylabel("Ortalama en iyi maliyet (± 1 ss)")
    ax.set_title("Kontrol noktalarında en iyi maliyet (5 tohum)")
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "convergence_checkpoints")


def make_all_figures() -> list[str]:
    cfg = load_config()
    D = load_distance_matrix()
    coords = load_coordinates()
    opt = cfg["reference_optimum"]["value"]
    final = read_csv(STATS / "final_runs.csv")
    tuning = read_csv(STATS / "tuning_runs.csv")
    sens = read_csv(STATS / "sensitivity_summary.csv")
    summ = {r["algorithm"]: r for r in read_csv(STATS / "summary_stats.csv")}
    summ = {a: {**r, "best_seed": int(r["best_seed"])} for a, r in summ.items()}
    cps = read_csv(STATS / "convergence_checkpoints.csv")
    fig_convergence(final, cfg, opt)
    fig_boxplot(final, opt)
    for alg in ("GA", "ACO"):
        fig_route(alg, coords, D, summ[alg])
    fig_sensitivity(tuning, sens)
    fig_checkpoints(cps, cfg)
    return sorted(p.name for p in FIGS.iterdir())
