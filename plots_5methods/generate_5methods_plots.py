#!/usr/bin/env python3
"""Generate individual & overview plots for the 5 requested methods from existing summaries.
No new trainings are run. Sources:
- experiments/round5_timing_summary.txt (Part E: Adam, AdamO_all, STR_f5, Hybrid_f5)
- experiments/round7_summary.txt (STR_f5_epoch, STR_frozen_cos, Hybrid_frozen_exp5)
- experiments/round8_recos_summary.txt (STR_cos_grad_gate, Hybrid_recos_gate)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
plt.rcParams.update({
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10,
})


def plot_single_method(filename, title, subtitle, first5, mean, mean_sd, last5, last5_sd, dead_pct, kappa_str, color):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.0), gridspec_kw={"width_ratios": [2.2, 1.2]})
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.90, subtitle, ha="center", fontsize=9.5, color="#444444")

    labels = ["First-5 Acc", "Mean Acc (30 tasks)", "Last-5 Acc"]
    vals = [first5, mean, last5]
    errs = [0.0, mean_sd, last5_sd]
    bars = ax1.bar(labels, vals, yerr=errs, capsize=5, color=[color, color, color], alpha=0.88, edgecolor="#222222", linewidth=0.8)
    bars[0].set_alpha(0.65)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)")
    for b, v, e in zip(bars, vals, errs):
        txt = f"{v:.2f}%" if e == 0 else f"{v:.2f}±{e:.2f}%"
        ax1.text(b.get_x() + b.get_width() / 2, v + e + 2.2, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax2.bar(["Dead ReLU (%)"], [dead_pct], color="#d9534f" if dead_pct > 10 else "#5cb85c", alpha=0.85, edgecolor="#222222", width=0.45)
    ax2.set_ylim(0, max(65, dead_pct + 12))
    ax2.set_ylabel("Dead Units (%)")
    ax2.text(0, dead_pct + 1.8, f"{dead_pct:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.text(0.5, 0.88, f"κ(W) = {kappa_str}", transform=ax2.transAxes, ha="center",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5", edgecolor="#cccccc"), fontsize=9.5)

    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def main():
    # 1) Adam
    plot_single_method(
        "01_adam.png",
        "1) Adam Baseline (30 tasks × 35 ep, Random-Label MNIST)",
        "Source: round5_timing_summary.txt / round7_summary.txt (3 seeds, bs=256)",
        first5=67.58, mean=21.15, mean_sd=0.73, last5=10.86, last5_sd=0.08,
        dead_pct=56.4, kappa_str="2,948.2", color="#6c757d",
    )

    # 2) AdamO
    plot_single_method(
        "02_adamo.png",
        "2) AdamO Continuous Isometry (λ = 0.01)",
        "Source: round5_timing_summary.txt Part E (3 seeds, bs=256)",
        first5=91.07, mean=87.47, mean_sd=3.18, last5=87.05, last5_sd=2.52,
        dead_pct=0.4, kappa_str="435.0", color="#f0ad4e",
    )

    # 3) STR (Projected vs Residual, epoch-cached f5)
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    fig.suptitle("3) STR (Epoch-Cached, First 5 Epochs K=5)", fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.90, "Sources: round5_timing_summary.txt (Projected STR) & round7_summary.txt (Residual STR)", ha="center", fontsize=9.2, color="#444444")
    x = np.arange(4)
    w = 0.34
    proj = [97.20, 78.87, 65.60, 0.7]
    proj_e = [0, 1.29, 2.33, 0]
    res = [91.55, 59.23, 46.06, 5.0]
    res_e = [0, 2.22, 6.21, 0]
    b1 = ax.bar(x - w / 2, proj, w, yerr=proj_e, capsize=4, label="Projected STR f5 (κ=758.2)", color="#2b6cb0", edgecolor="#222222")
    b2 = ax.bar(x + w / 2, res, w, yerr=res_e, capsize=4, label="Residual STR f5 (κ=351.6)", color="#63b3ed", edgecolor="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(["First-5 Acc (%)", "Mean Acc (%)", "Last-5 Acc (%)", "Dead ReLU (%)"])
    ax.set_ylim(0, 110)
    ax.legend(frameon=True, loc="upper right")
    for bars, errs in [(b1, proj_e), (b2, res_e)]:
        for bar, err in zip(bars, errs):
            v = bar.get_height()
            txt = f"{v:.1f}%" if err == 0 else f"{v:.2f}±{err:.2f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, v + err + 1.8, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT_DIR / "03_str.png", bbox_inches="tight")
    plt.close(fig)

    # 4) STR fixed (cos)
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    fig.suptitle("4) STR Fixed (Frozen Basis + Cosine)", fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.90, "Sources: round7_summary.txt (Cosine schedule) & round8_recos_summary.txt (Cosine grad gate)", ha="center", fontsize=9.2, color="#444444")
    x = np.arange(4)
    w = 0.34
    cos_sched = [92.66, 70.15, 58.05, 2.4]
    cos_sched_e = [0, 6.27, 9.59, 0]
    cos_gate = [90.91, 69.61, 49.36, 8.5]
    cos_gate_e = [0, 4.06, 6.31, 0]
    b1 = ax.bar(x - w / 2, cos_sched, w, yerr=cos_sched_e, capsize=4, label="Frozen Residual STR + Cosine schedule (avg γ=0.500, κ=1512.6)", color="#6f42c1", edgecolor="#222222")
    b2 = ax.bar(x + w / 2, cos_gate, w, yerr=cos_gate_e, capsize=4, label="Frozen Residual STR + Cosine grad gate (avg γ=0.881)", color="#b794f4", edgecolor="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(["First-5 Acc (%)", "Mean Acc (%)", "Last-5 Acc (%)", "Dead ReLU (%)"])
    ax.set_ylim(0, 110)
    ax.legend(frameon=True, loc="upper right", fontsize=8.5)
    for bars, errs in [(b1, cos_sched_e), (b2, cos_gate_e)]:
        for bar, err in zip(bars, errs):
            v = bar.get_height()
            txt = f"{v:.1f}%" if err == 0 else f"{v:.2f}±{err:.2f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, v + err + 1.8, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT_DIR / "04_str_fixed_cos.png", bbox_inches="tight")
    plt.close(fig)

    # 5) AdamO + STR fixed (cos) — NOT RUN (reference closest Hybrids)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    fig.suptitle("5) AdamO + STR Fixed (cos): NOT RUN (No New Training)", fontsize=13, fontweight="bold", color="#b91c1c", y=0.98)
    fig.text(0.5, 0.89, "Hybrid_frozen_cos_sched / Hybrid_cos_grad_gate were not run. Showing closest measured Hybrid baselines:", ha="center", fontsize=9.2, color="#333333")
    methods = [
        "Projected STR f5\n+ AdamO (R5)",
        "Frozen Exp5 STR\n+ AdamO (R7)",
        "Frozen Recos-Gate\n+ AdamO (R8)",
        "AdamO + STR fixed (cos)\n(NOT RUN)",
    ]
    last5 = [91.85, 89.51, 96.27, 0.0]
    errs = [0.32, 0.60, 0.27, 0.0]
    colors = ["#2f855a", "#68d391", "#1d4ed8", "#e5e7eb"]
    bars = ax.bar(methods, last5, yerr=errs, capsize=5, color=colors, edgecolor="#222222", width=0.52)
    bars[3].set_hatch("//")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Last-5 Accuracy (%)")
    for i, (b, v, e) in enumerate(zip(bars, last5, errs)):
        if i < 3:
            ax.text(b.get_x() + b.get_width() / 2, v + e + 2.0, f"{v:.2f}±{e:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, 12, "N/A\n(не запускалось)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#b91c1c")
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(OUT_DIR / "05_adamo_plus_str_fixed_cos_NOT_RUN.png", bbox_inches="tight")
    plt.close(fig)

    # 0) Overview comparison
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    fig.suptitle("Overview: 30-Task Random-Label MNIST (Measured Methods)", fontsize=13, fontweight="bold", y=0.98)
    names = [
        "1) Adam",
        "2) AdamO\n(all)",
        "3a) Projected\nSTR f5",
        "3b) Residual\nSTR f5",
        "4) Frozen Res. STR\n(Cosine sched)",
        "Ref: Projected\nSTR f5 + AdamO",
        "Ref: Frozen Recos\nGate + AdamO",
    ]
    means = [21.15, 87.47, 78.87, 59.23, 70.15, 93.22, 95.61]
    lasts = [10.86, 87.05, 65.60, 46.06, 58.05, 91.85, 96.27]
    l_err = [0.08, 2.52, 2.33, 6.21, 9.59, 0.32, 0.27]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, means, w, label="Mean Acc (%)", color="#93c5fd", edgecolor="#222222")
    b2 = ax.bar(x + w / 2, lasts, w, yerr=l_err, capsize=3, label="Last-5 Acc (%)", color="#1d4ed8", edgecolor="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper left", frameon=True)
    for b, v in zip(b1, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    for b, v, e in zip(b2, lasts, l_err):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.text(0.5, 0.01, "Note: 5) AdamO + STR fixed (cos) was not run in Rounds 1–8; closest measured Hybrids are shown on the right.", ha="center", fontsize=8.5, color="#b91c1c")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(OUT_DIR / "00_overview_comparison.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
    print("Generated all plots in", OUT_DIR)
