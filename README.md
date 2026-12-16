# saphir-intensive-neural-plasticity

**Recruiting Weak Singular Modes at Task Transitions Preserves Neural Plasticity**

Research repository for investigating **Spectral Transition Recruiting (STR)** — boosting weak singular gradient modes ($s_k \propto (\sigma_k + \varepsilon)^{-\alpha}$) during the early transition shock window after task shifts to prevent plasticity loss, dead neurons, and singular-value collapse in continual learning.

## Directory Structure

- `experiments/` — Experiment scripts (`run_experiments.py`, `run_experiments_round2.py`, `run_experiments_round3.py`), empirical summaries (`all_results_summary.txt`, `round2_results_summary.txt`), and project brief (`codex_brief.md`).
- `SAPFIR_Paper_Overleaf/` — LaTeX manuscript template (`main.tex`, `references.bib`) and generated figures (`fig1_causality_controls.*`, `fig2_temporal_complementarity.*`).

## Status

- **Rounds 1–2 + P0:** Complete (MNIST Random-Label, Permuted, and Cyclic Permuted benchmarks; causality controls, transition-window timing, layer synergy, depth scaling, and task-agnostic auto-trigger).
- **Round 3:** CIFAR-10 CNN experiments in progress.
