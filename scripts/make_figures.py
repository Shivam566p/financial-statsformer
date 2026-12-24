"""Make the README figures and copy summary tables from the final Phase 4.2 run.

    python -m scripts.make_figures --results ../phase42_results_final
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.phase41.portfolio import sharpe  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NULL_GRAY = "#b5b5b5"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TABLES = ["summary.csv", "comparisons.csv", "shuffle_tests.csv", "shock_tests.csv",
          "redundancy_interaction.csv", "manifest.json"]
SETS = {"core_9": "9 per-ETF features", "high_dim_51": "51 features"}
COSTS = [0, 1, 2, 5, 10, 15, 25]

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def run(results, spec):
    return results / "_".join(map(str, spec))


def daily(results, spec):
    return pd.read_csv(run(results, spec) / "daily.csv", index_col=0, parse_dates=[0])


def net_sharpe(results, spec, bps=5):
    d = daily(results, spec)
    return sharpe(d.gross - bps / 1e4 * d.turnover)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT, fontweight="bold")


def prior_controls(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharex=True)
    for ax, (fs, label) in zip(axes, SETS.items()):
        null = [net_sharpe(results, (fs, "fixed", "ridge", "shuffled", s, 63, 504)) for s in range(49)]
        jitter = np.random.default_rng(0).uniform(-.18, .18, len(null))
        ax.scatter(null, jitter, s=22, color=NULL_GRAY, edgecolor="white", linewidth=.6, zorder=2)
        marks = [("real", "LLM priors", SERIES[0]), ("uniform", "uniform", SERIES[1]),
                 ("inverted", "inverted", SERIES[2])]
        for row, (mode, name, color) in enumerate(marks, start=1):
            value = net_sharpe(results, (fs, "fixed", "ridge", mode, -1, 63, 504))
            ax.scatter([value], [.42 + .22 * row], s=64, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{name} {value:.2f}", (value, .42 + .22 * row), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.text(min(null), -.42, "49 block-shuffled priors", fontsize=8.5, color=MUTED)
        ax.set_ylim(-.55, 1.25)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=MUTED, linewidth=.8)
        ax.set_xlabel("Net Sharpe after 5 bps")
        title(ax, f"Fixed Ridge, {label}")
    fig.suptitle("LLM rankings do no better than random rankings", x=.01, ha="left",
                 fontsize=12.5, fontweight="bold", y=1.06)
    fig.savefig(out / "prior_controls.png")
    plt.close(fig)


def positive_control(results, out):
    fig, ax = plt.subplots(figsize=(7, 3))
    priors = [("real", "correct prior"), ("uniform", "uniform prior"), ("misled", "misleading prior")]
    width = .24
    for i, (mode, name) in enumerate(priors):
        values = [net_sharpe(results, ("high_dim_51", "planted", "ridge", mode, s, 63, 504)) for s in (3, 10)]
        x = np.arange(2) + (i - 1) * (width + .02)
        ax.bar(x, values, width, color=SERIES[i], label=name, zorder=2)
        for xi, v in zip(x, values):
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                        ha="center", fontsize=8.5, color=TEXT)
    ax.axhline(0, color=MUTED, linewidth=.8)
    ax.set_xticks([0, 1], ["planted correlation 0.03", "planted correlation 0.10"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Net Sharpe after 5 bps")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    title(ax, "Positive control: the test detects a prior that is truly informative")
    fig.savefig(out / "positive_control.png")
    plt.close(fig)


def model_comparison(results, out):
    models = [("stack", "stack", "real", "Stack, LLM priors"), ("stack", "stack", "uniform", "Stack, uniform priors"),
              ("baseline", "ridge", "uniform", "Ridge"), ("baseline", "elasticnet", "uniform", "Elastic Net"),
              ("baseline", "lightgbm", "uniform", "LightGBM")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True, sharex=True)
    for ax, (fs, label) in zip(axes, SETS.items()):
        d0 = daily(results, (fs, "stack", "stack", "real", -1, 63, 504))
        band = 1.96 * np.sqrt(252 / len(d0))
        ax.axvspan(-band, band, color="#f0f0f0", zorder=0)
        values = [net_sharpe(results, (fs, exp, fam, mode, -1, 63, 504)) for exp, fam, mode, _ in models]
        y = np.arange(len(models))[::-1]
        ax.barh(y, values, .55, color=SERIES[0], zorder=2)
        for yi, v in zip(y, values):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(y, [m[3] for m in models])
        ax.axvline(0, color=MUTED, linewidth=.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Net Sharpe after 5 bps")
        title(ax, label)
    fig.text(.01, -.06, f"Shaded: ±{band:.2f}, the 95% sampling band for a single Sharpe estimate near zero.",
             fontsize=8.5, color=MUTED)
    fig.suptitle("No model's Sharpe is distinguishable from zero", x=.01, ha="left",
                 fontsize=12.5, fontweight="bold", y=1.04)
    fig.savefig(out / "model_comparison.png")
    plt.close(fig)


def cost_sensitivity(results, out, tables):
    models = [(("stack", "stack", "real"), "Stack, LLM priors"), (("stack", "stack", "uniform"), "Stack, uniform"),
              (("baseline", "ridge", "uniform"), "Ridge"), (("baseline", "lightgbm", "uniform"), "LightGBM")]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    for ax, (fs, label) in zip(axes, SETS.items()):
        for i, ((exp, fam, mode), name) in enumerate(models):
            spec = (fs, exp, fam, mode, -1, 63, 504)
            values = [net_sharpe(results, spec, c) for c in COSTS]
            rows += [dict(feature_set=fs, model=name, bps=c, net_sharpe=v) for c, v in zip(COSTS, values)]
            ax.plot(COSTS, values, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=name)
        ax.axhline(0, color=MUTED, linewidth=.8)
        ax.axvline(5, color=MUTED, linewidth=.8, linestyle="--")
        ax.text(5.4, ax.get_ylim()[1], "base case", fontsize=8, color=MUTED, va="top")
        ax.set_xlabel("Cost per unit traded (bps)")
        title(ax, label)
    axes[0].set_ylabel("Net Sharpe")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Net Sharpe falls steadily as trading costs rise", x=.01, ha="left",
                 fontsize=12.5, fontweight="bold", y=1.04)
    fig.savefig(out / "cost_sensitivity.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(tables / "cost_sensitivity.csv", index=False)


def window_sweep(results, out):
    windows = [63, 126, 252, 504]
    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    for i, (mode, name) in enumerate([("real", "LLM priors"), ("uniform", "uniform"), ("inverted", "inverted")]):
        values = [net_sharpe(results, ("high_dim_51", "fixed", "ridge", mode, -1, 63, w)) for w in windows]
        ax.plot(windows, values, color=SERIES[i], linewidth=2, marker="o", markersize=5, label=name)
    ax.axhline(0, color=MUTED, linewidth=.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(windows, [str(w) for w in windows])
    ax.minorticks_off()
    ax.set_xlabel("Training window (sessions)")
    ax.set_ylabel("Net Sharpe after 5 bps")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    title(ax, "Fixed Ridge, 51 features: the rankings trade places across training lengths")
    fig.savefig(out / "window_sweep.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("../phase42_results_final"))
    args = parser.parse_args()
    manifest = json.loads((args.results / "manifest.json").read_text(encoding="utf8"))
    if manifest.get("target") != "demeaned" or manifest.get("jobs") != 296:
        raise SystemExit("Expected the preregistered final run (296 jobs, demeaned target).")
    figures, tables = Path("figures"), Path("results/phase42_final")
    figures.mkdir(exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        shutil.copy2(args.results / name, tables / name)
    prior_controls(args.results, figures)
    positive_control(args.results, figures)
    model_comparison(args.results, figures)
    cost_sensitivity(args.results, figures, tables)
    window_sweep(args.results, figures)
    print("Wrote figures to", figures, "and tables to", tables)


if __name__ == "__main__":
    main()
