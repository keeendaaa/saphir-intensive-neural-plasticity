"""Generate all 4 clean, overlap-free publication figures for the rewritten A* paper."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/Users/kenda/dev/saphit_a*/SAPFIR_Paper_Overleaf"
plt.rcParams.update({
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

def save_fig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"SAVED {name}.pdf/.png")

# ==============================================================================
# FIG 1: Causal Disentanglement (Round 4 + Control A Head-Reset + Online vs Final)
# ==============================================================================
def make_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # (a) Shallow RL: Same Spectrum, Different Plasticity (Round 4)
    ax = axes[0]
    labels = ["Clip-NM\n(κ=4)", "White\n(κ=1)", "Rot-Both\n(κ=34.7)", "Rot-White\n(κ=1)"]
    vals = [17.7, 45.7, 64.9, 62.1]
    cols = ["#f59e0b", "#8b5cf6", "#2563eb", "#0ea5e9"]
    bars = ax.bar(labels, vals, color=cols, width=0.58, edgecolor="#1e293b", lw=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 2.2, f"+{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 82)
    ax.set_ylabel("Online Recovery $R$ (%) ↑")
    ax.set_title("(a) Shallow RL: Fixed Spectrum vs. Clipping", fontweight="bold", fontsize=10)
    ax.annotate("Interaction $I = -5.35$ pp\n(no gain over Rot-Both)", xy=(3, 62.1), xytext=(1.35, 73),
                fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#3b82f6", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.9))

    # (b) Head-Reset Control (Control A, Shallow RL, 5 paired seeds, 95% CI)
    ax = axes[1]
    b_lbl = ["Aged\n+HR", "Clip-NM\n+HR", "White\n+HR", "Rot-Both\n+HR", "Fresh\n(ref)"]
    b_val = [55.28, 58.25, 61.79, 66.30, 67.17]
    b_ci  = [0.42, 0.63, 0.67, 0.69, 1.23]
    b_col = ["#64748b", "#f59e0b", "#8b5cf6", "#2563eb", "#16a34a"]
    x = np.arange(len(b_lbl))
    bars = ax.bar(x, b_val, yerr=b_ci, capsize=3.5, color=b_col, width=0.58, edgecolor="#1e293b", lw=0.7, error_kw=dict(lw=1.1))
    for i, (v, c) in enumerate(zip(b_val, b_ci)):
        ax.text(i, v + c + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(b_lbl, fontsize=8.5)
    ax.set_ylim(45, 73)
    ax.set_ylabel("Online Accuracy (%) ↑ (95% CI)")
    ax.set_title("(b) Shallow RL with Identical Head-Reset", fontweight="bold", fontsize=10)

    # (c) Deep PMNIST: Online vs. Final Test Recovery Divergence
    ax = axes[2]
    m_lbl = ["Aged-\nKeepOpt", "Rot-Both", "White", "Scale-Down\n($\\Delta f=0$)"]
    on_r  = [61.1, 70.4, 103.6, 75.4]
    fn_r  = [40.0, -52.6, -17.8, 71.3]
    x = np.arange(len(m_lbl)); w = 0.35
    b1 = ax.bar(x - w/2, on_r, width=w, color="#3b82f6", label="Online recovery $R_{\\mathrm{on}}$", edgecolor="#1e293b", lw=0.6)
    b2 = ax.bar(x + w/2, fn_r, width=w, color="#10b981", label="Final test recovery $R_{\\mathrm{fin}}$", edgecolor="#1e293b", lw=0.6)
    ax.axhline(0, color="#111827", lw=0.9)
    for bar, v in list(zip(b1, on_r)) + list(zip(b2, fn_r)):
        va = "bottom" if v >= 0 else "top"
        off = 2.5 if v >= 0 else -3.0
        ax.text(bar.get_x() + bar.get_width()/2, v + off, f"{v:+.0f}%", ha="center", va=va, fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(m_lbl, fontsize=8.5)
    ax.set_ylim(-70, 128)
    ax.set_ylabel("Normalized Recovery $R$ (%) ↑")
    ax.set_title("(c) Deep PMNIST: Online vs. Final Divergence", fontweight="bold", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    plt.tight_layout()
    save_fig(fig, "fig1_factorial_disentanglement")

# ==============================================================================
# FIG 2: 2x2 Accuracy & Log-Scale CE Curves (Control A, 5 paired seeds)
# ==============================================================================
def make_fig2():
    curves = json.load(open("/Users/kenda/dev/saphit_a*/experiments/round6_controlA_curves.json"))
    ep = np.arange(36)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), sharex=True)
    styles = {
        "Fresh":       ("#16a34a", "-",  2.2, "Fresh init ($t=0$)"),
        "Aged":        ("#dc2626", "-",  2.1, "Aged ($t=30$, retained head)"),
        "Aged+HR":     ("#dc2626", "--", 1.8, "Aged + Head-Reset"),
        "Clip-NM+HR":  ("#f59e0b", "--", 1.8, "Clip-NM + Head-Reset"),
        "Rot-Both":    ("#2563eb", ":",  1.8, "Rot-Both (retained head)"),
        "Rot-Both+HR": ("#2563eb", "-",  2.2, "Rot-Both + Head-Reset"),
    }
    for col_i, (arch, atitle) in enumerate([("shallow", "Shallow LN→ReLU (784–256–10)"), ("deep", "Deep Plain ReLU (784–256–256–10)")]):
        # Row 0: Accuracy
        ax = axes[0, col_i]
        for k, (col, ls, lw, lbl) in styles.items():
            mu = np.array(curves[arch][k]["acc_m"]); sd = np.array(curves[arch][k]["acc_s"])
            ax.plot(ep, mu, color=col, ls=ls, lw=lw, label=lbl)
            ax.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.10)
        ax.axhline(10.0, color="#6b7280", ls=":", lw=1.0)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Training Accuracy (%) ↑")
        ax.set_title(f"{'(a)' if col_i==0 else '(b)'} {atitle} — Accuracy", fontweight="bold", fontsize=10)
        if col_i == 0:
            ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

        # Row 1: Log-scale CE Loss (unclipped!)
        ax = axes[1, col_i]
        for k, (col, ls, lw, lbl) in styles.items():
            mu = np.array(curves[arch][k]["loss_m"])
            ax.plot(ep, mu, color=col, ls=ls, lw=lw, label=lbl)
        ax.axhline(np.log(10), color="#6b7280", ls=":", lw=1.0, label="$\\ln 10 \\approx 2.30$ (chance)")
        ax.set_yscale("log")
        ax.set_ylim(0.06, 20.0)
        ax.set_xlabel("Epoch on probe task $T+1$ (Epoch 0 = before any update)")
        ax.set_ylabel("Cross-Entropy Loss (log scale) ↓")
        ax.set_title(f"{'(c)' if col_i==0 else '(d)'} {atitle} — Unclipped Log-CE", fontweight="bold", fontsize=10)
        if col_i == 1:
            ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")

    plt.tight_layout()
    save_fig(fig, "fig2_pavlenko_2x2_acc_ce")

# ==============================================================================
# FIG 3: Round 5 Timing + Control B Causal Knockout + Control C Frozen-Basis STR
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # (a) Round 5: Checkpoint Age vs Online Accuracy (5 paired seeds, 95% CI)
    ax = axes[0]
    ages = np.arange(4)
    series = [
        ("Adam",          [69.68, 17.22, 12.01, 12.01], [1.04, 5.24, 1.74, 1.64], "#64748b", "o--"),
        ("STR (ours)",    [68.76, 61.64, 43.59, 42.28], [0.26, 2.92, 23.34, 21.79], "#2563eb", "s-"),
        ("AdamO",         [69.65, 67.09, 67.66, 67.02], [0.84, 0.74, 1.63, 0.93], "#f59e0b", "^--"),
        ("Hybrid (ours)", [68.86, 71.51, 69.95, 68.16], [0.69, 0.86, 1.35, 1.77], "#16a34a", "D-"),
    ]
    for lbl, y, ci, col, fmt in series:
        ax.errorbar(ages, y, yerr=ci, fmt=fmt, color=col, lw=2.0, capsize=3.5, markersize=5.5, label=lbl)
    ax.set_xticks(ages); ax.set_xticklabels(["$t=0$\n(0% dead)", "$t=5$\n(76% dead)", "$t=15$\n(99.5%)", "$t=30$\n(99.6%)"])
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Probe Online Accuracy (%) ↑")
    ax.set_title("(a) State-Dependent Recovery vs. Age", fontweight="bold", fontsize=10)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")

    # (b) Control B: Causal Knockout of Cross-Neuron Mixing (t=5, 5 seeds)
    ax = axes[1]
    lbls = ["Adam", "Proj-Only\n($GVV^\\top$)", "MaskDead\nKnockout", "Proj-STR\n(ours)", "Res-STR\n(ours)"]
    vals = [17.22, 17.17, 18.19, 61.64, 62.94]
    cis  = [5.24, 4.68, 5.09, 2.92, 3.06]
    revs = ["0%", "0%", "0%", "75%", "75%"]
    cols = ["#94a3b8", "#cbd5e1", "#ef4444", "#60a5fa", "#2563eb"]
    x = np.arange(len(lbls))
    bars = ax.bar(x, vals, yerr=cis, capsize=3.5, color=cols, width=0.60, edgecolor="#1e293b", lw=0.7)
    for i, (v, c, rv) in enumerate(zip(vals, cis, revs)):
        ax.text(i, v + c + 1.5, f"{v:.1f}%\n(rev {rv})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Online Accuracy (%) ↑ (95% CI)")
    ax.set_title("(b) Causal Knockout of Mixing ($t=5$)", fontweight="bold", fontsize=10)

    # (c) Control C: Frozen-Basis STR vs Epoch-Cached STR (5 paired seeds)
    ax = axes[2]
    age_l = ["$t=5$", "$t=15$", "$t=30$"]
    x = np.arange(3); w = 0.20
    s_ep = [62.94, 42.69, 44.37]; s_fr = [62.76, 42.95, 43.82]
    h_ep = [72.39, 70.77, 69.17]; h_fr = [72.66, 71.08, 69.81]
    ax.bar(x - 1.5*w, s_ep, w, color="#93c5fd", edgecolor="#1e293b", lw=0.6, label="STR epoch (5 SVDs)")
    ax.bar(x - 0.5*w, s_fr, w, color="#2563eb", edgecolor="#1e293b", lw=0.6, label="STR frozen (1 SVD, ours)")
    ax.bar(x + 0.5*w, h_ep, w, color="#86efac", edgecolor="#1e293b", lw=0.6, label="Hybrid epoch (5 SVDs)")
    ax.bar(x + 1.5*w, h_fr, w, color="#16a34a", edgecolor="#1e293b", lw=0.6, label="Hybrid frozen (1 SVD, ours)")
    ax.set_xticks(x); ax.set_xticklabels(age_l)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Online Accuracy (%) ↑")
    ax.set_title("(c) Frozen-Basis STR (80% Fewer SVDs)", fontweight="bold", fontsize=10)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", ncol=1)

    plt.tight_layout()
    save_fig(fig, "fig3_revival_mechanism_timing")

# ==============================================================================
# FIG 4: Continual Learning — Controls, Unified Part E, & CIFAR-10 Boundary
# ==============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # (a) Norm-Matched & Shuffled Controls (Round 3, 3 seeds ± SD)
    ax = axes[0]
    lbls = ["Adam", "STR\n($\\alpha=1$)", "STR-NM\n(ours)", "Shuf-NM\n($\\alpha=1$)", "STR\n($\\alpha=2$)", "STR-NM\n($\\alpha=2$)", "Shuf-NM\n($\\alpha=2$)"]
    vals = [10.8, 47.9, 48.6, 13.3, 67.6, 67.7, 15.5]
    sds  = [0.1,  2.1,  0.8,  2.2,  1.2,  5.4,  2.8]
    cols = ["#64748b", "#60a5fa", "#2563eb", "#ef4444", "#34d399", "#059669", "#dc2626"]
    x = np.arange(len(lbls))
    ax.bar(x, vals, yerr=sds, capsize=3, color=cols, width=0.62, edgecolor="#1e293b", lw=0.6)
    for i, (v, s) in enumerate(zip(vals, sds)):
        ax.text(i, v + s + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.4)
    ax.set_ylim(0, 84)
    ax.set_ylabel("Last-5 Accuracy (%) ↑ (± SD)")
    ax.set_title("(a) Norm-Matched & Shuffled Controls", fontweight="bold", fontsize=10)

    # (b) Unified Epoch-Cached SVD Continual Comparison (Part E, 3 seeds ± SD)
    ax = axes[1]
    lbls = ["Adam", "STR\nall", "STR f5\n(ours)", "AdamO\nf5", "AdamO\nall", "Hybrid f5\n(ours)"]
    vals = [10.86, 55.59, 65.60, 37.07, 87.05, 91.85]
    sds  = [0.08,  1.63,  2.33,  5.27,  2.52,  0.32]
    cols = ["#64748b", "#93c5fd", "#2563eb", "#fde68a", "#f59e0b", "#16a34a"]
    x = np.arange(len(lbls))
    ax.bar(x, vals, yerr=sds, capsize=3.5, color=cols, width=0.60, edgecolor="#1e293b", lw=0.7)
    for i, (v, s) in enumerate(zip(vals, sds)):
        ax.text(i, v + s + 1.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Last-5 Accuracy (%) ↑ (± SD)")
    ax.set_title("(b) Unified Cached-SVD Temporal Contrast", fontweight="bold", fontsize=10)

    # (c) CIFAR-10 Small CNN External Validity (no misimplemented Muon!)
    ax = axes[2]
    mlbl = ["Adam", "STR\n(ours)", "AdamO", "Hybrid\n(ours)", "Hybrid-NM\n(ours)"]
    ls_v = [72.6, 72.1, 74.3, 74.1, 73.8]
    rl_v = [10.7, 10.7, 35.7, 47.2, 37.5]
    rl_s = [0.2,  0.2,  1.6,  30.1, 21.1]
    x = np.arange(len(mlbl)); w = 0.36
    b1 = ax.bar(x - w/2, ls_v, w, color="#3b82f6", edgecolor="#1e293b", lw=0.6, label="Label-Shuffled (test)")
    b2 = ax.bar(x + w/2, rl_v, w, yerr=rl_s, capsize=3, color="#f97316", edgecolor="#1e293b", lw=0.6, label="Random-Label (mem.)")
    for bar, v in zip(b1, ls_v):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for bar, v, s in zip(b2, rl_v, rl_s):
        ax.text(bar.get_x() + bar.get_width()/2, v + s + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(mlbl, fontsize=7.8)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Last-3 Accuracy (%) ↑")
    ax.set_title("(c) CIFAR-10 CNN Boundary (Inconclusive)", fontweight="bold", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")

    plt.tight_layout()
    save_fig(fig, "fig4_continual_controls")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
