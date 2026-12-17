#!/usr/bin/env python3
"""Generate all 5 visualizations for Round 10 (Redesigned Continual Learning Protocol)."""

import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "experiments"
OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 9.5,
})

METHODS = [
    ("Adam", "Adam (continual)", "#6c757d", "-"),
    ("AdamO", "AdamO", "#f0ad4e", "-"),
    ("STR_f5", "STR (first 5)", "#3b82f6", "--"),
    ("STR_frozen_cos", "STR (freeze + cos)", "#8b5cf6", "--"),
    ("Hybrid_frozen_cos", "AdamO + STR (freeze + cos)", "#10b981", "-"),
    ("AdamO_DeadGradCorr", "AdamO + DeadGradCorr", "#e11d48", "-"),
]


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def agg_by_task(rows, key_col, filter_method=None):
    by_mt = defaultdict(list)
    for r in rows:
        m = r.get("method", "Reference_Fresh_Adam")
        if filter_method is not None and m != filter_method:
            continue
        by_mt[(m, int(r["task"]))].append(float(r[key_col]))
    return by_mt


def plot_metric_vs_task(by_mt, tasks, ylabel, title, out_name, ref_line=None, ref_by_t=None, pct=True):
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    if ref_by_t is not None:
        ys = np.array([np.mean(ref_by_t[("Reference_Fresh_Adam", t)]) * (100 if pct else 1) for t in tasks])
        ax.plot(tasks, ys, color="#111827", linestyle=":", linewidth=2.0, label="Reference Fresh Adam ($A_i^*$)")
    if ref_line is not None:
        ax.axhline(ref_line, color="#111827", linestyle=":", linewidth=1.4)

    for m, label, col, ls in METHODS:
        means, sds = [], []
        for t in tasks:
            vals = np.array(by_mt[(m, t)]) * (100 if pct else 1)
            means.append(np.mean(vals))
            sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        means, sds = np.array(means), np.array(sds)
        ax.plot(tasks, means, color=col, linestyle=ls, linewidth=1.9, marker="o", markersize=3, label=label)
        ax.fill_between(tasks, means - sds, means + sds, color=col, alpha=0.10)

    ax.set_xlabel("Task Index $i$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.legend(loc="best", frameon=True, ncol=2, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(OUT_DIR / out_name, bbox_inches="tight")
    plt.close(fig)


def main():
    ref_rows = load_csv(EXP_DIR / "round10_ref_baseline.csv")
    cont_rows = load_csv(EXP_DIR / "round10_continual_metrics.csv")
    curve_rows = load_csv(EXP_DIR / "round10_learning_curves.csv")
    tasks = list(range(1, 31))

    ref_by_t = agg_by_task(ref_rows, "A_star")
    ai_by_t = agg_by_task(cont_rows, "A_i")
    pi_by_t = agg_by_task(cont_rows, "P_i")
    gi_by_t = agg_by_task(cont_rows, "G_i")
    dead_by_t = agg_by_task(cont_rows, "dead_pct")
    kap_by_t = agg_by_task(cont_rows, "kappa")

    # 1. Validation Accuracy vs Task Index
    plot_metric_vs_task(
        ai_by_t, tasks,
        ylabel="Best Validation Accuracy $A_i$ (%)",
        title="Validation Accuracy vs Task Index (Permuted MNIST, 3 seeds ± SD)",
        out_name="01_val_acc_vs_task.png",
        ref_by_t=ref_by_t,
        pct=True,
    )

    # 2. Relative Plasticity vs Task Index
    plot_metric_vs_task(
        pi_by_t, tasks,
        ylabel="Relative Plasticity $P_i = A_i / A_i^*$",
        title="Relative Plasticity ($P_i = A_i / A_i^*$) vs Task Index",
        out_name="02_relative_plasticity_vs_task.png",
        ref_line=1.0,
        pct=False,
    )

    # 3. Absolute Performance Gap vs Task Index
    plot_metric_vs_task(
        gi_by_t, tasks,
        ylabel="Absolute Performance Gap $G_i = A_i^* - A_i$ (pp)",
        title="Absolute Performance Gap ($G_i = A_i^* - A_i$) vs Task Index",
        out_name="03_abs_performance_gap_vs_task.png",
        ref_line=0.0,
        pct=True,
    )

    # 4. Learning curves for selected tasks (1, 10, 20, 30)
    sel_tasks = [1, 10, 20, 30]
    by_mte = defaultdict(list)
    by_mte_loss = defaultdict(list)
    for r in curve_rows:
        m = r["method"]
        t = int(r["task"])
        if t in sel_tasks:
            ep = int(r["epoch"])
            by_mte[(m, t, ep)].append(float(r["val_acc"]) * 100.0)
            by_mte_loss[(m, t, ep)].append(float(r["train_loss"]))

    epochs = list(range(35))
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.6), sharex=True)
    fig.suptitle("Learning Curves on Selected Tasks (Tasks 1, 10, 20, 30 — Mean over 3 seeds)", fontsize=13, fontweight="bold", y=0.98)
    all_plot_methods = [("Reference_Fresh_Adam", "Ref Fresh Adam", "#111827", ":")] + METHODS

    for col_idx, t in enumerate(sel_tasks):
        ax_acc = axes[0, col_idx]
        ax_loss = axes[1, col_idx]
        for m, label, col, ls in all_plot_methods:
            va = [np.mean(by_mte[(m, t, ep)]) for ep in epochs]
            tl = [np.mean(by_mte_loss[(m, t, ep)]) for ep in epochs]
            ax_acc.plot(epochs, va, color=col, linestyle=ls, linewidth=1.7, label=label)
            ax_loss.plot(epochs, tl, color=col, linestyle=ls, linewidth=1.7, label=label)
        ax_acc.set_title(f"Task {t}", fontweight="bold")
        ax_acc.set_ylim(50, 92)
        ax_loss.set_yscale("log")
        ax_loss.set_xlabel("Epoch")
        if col_idx == 0:
            ax_acc.set_ylabel("Validation Accuracy (%)")
            ax_loss.set_ylabel("Training Loss (log)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(OUT_DIR / "04_learning_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Diagnostic metrics vs Task Index (Dead ReLU % & kappa)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.suptitle("Diagnostic Metrics vs Task Index (at Best Validation Checkpoint)", fontsize=12.5, fontweight="bold", y=0.98)
    for m, label, col, ls in METHODS:
        d_m = [np.mean(dead_by_t[(m, t)]) for t in tasks]
        k_m = [np.mean(kap_by_t[(m, t)]) for t in tasks]
        ax1.plot(tasks, d_m, color=col, linestyle=ls, linewidth=1.8, marker="o", markersize=2.5, label=label)
        ax2.plot(tasks, k_m, color=col, linestyle=ls, linewidth=1.8, marker="o", markersize=2.5, label=label)
    ax1.set_xlabel("Task Index $i$")
    ax1.set_ylabel("Dead ReLU Units (%)")
    ax1.set_title("Dead ReLU Fraction vs Task Index")
    ax2.set_xlabel("Task Index $i$")
    ax2.set_ylabel(r"Mean Condition Number $\kappa(W)$")
    ax2.set_yscale("log")
    ax2.set_title(r"Weight Condition Number $\kappa(W)$ vs Task Index")
    ax1.legend(loc="best", frameon=True, fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "05_diagnostics_vs_task.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
    print("Generated all 5 Round 10 plots in", OUT_DIR)
