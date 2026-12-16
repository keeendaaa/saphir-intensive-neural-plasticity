You are reviewing a continual-learning plasticity research project targeting an A* ML conference (ICLR / ICML / NeurIPS) and an AI research intensive ("SAPFIR: How to write A*"). Be brutally honest, concrete, and concise.

## What we already ran (363 full runs, 3 seeds each, MLP 784-256-256-10 on MNIST)

We tested 11 hypotheses (H1–H11) on Random-Label MNIST (30 tasks × 35 epochs, hard plasticity stress test), Permuted MNIST (50 tasks × 8 epochs), and Cyclic Permuted MNIST (10 tasks × 5 cycles).

Key empirical findings:
1. **H1 (Coordinate weight-inverse gradient scaling) REFUTED:** Scaling gradients by $(|w_{ij}|+\varepsilon)^{-\alpha}$ or $(\|w_i\|_2+\varepsilon)^{-\alpha}$ (mean-normalized to 1) in early epochs of a new task gives NO gain over Adam (Random-Label ReLU mean acc: 0.211–0.228 vs Adam 0.209; GELU: 0.303–0.313 vs Adam 0.311).
2. **H3 (Spectral Transition Recruiting, STR) STRONGLY CONFIRMED:** Applying the *exact same idea* in the singular basis of each weight matrix $W = U\Sigma V^\top$ — projecting gradient $G_{\text{svd}} = U^\top G V$, scaling singular modes by $s_k = (\sigma_k+\varepsilon)^{-\alpha}$ (mean-normalized to 1), and adding back $U((s-1)\odot G_{\text{svd}})V^\top$ (with SVD cached once per epoch):
   - Random-Label ReLU (first 5 epochs only, $\alpha=1.0$): mean acc **0.594** (vs Adam 0.209, ReDo/ReGraMa 0.210), last5 **0.513** (vs 0.108), dead ReLU **18.0%** (vs 54.7%), condition number $\kappa(W) = \mathbf{297}$ (vs AdamO 2588).
3. **H9 (Monotonic Causality Curve across $\alpha \in [-1, +2]$, pure STR without AdamO, first 5 epochs):**
   - $\alpha=-1.0$: mean 0.227 / last5 0.109
   - $\alpha=-0.5$: mean 0.224 / last5 0.109
   - $\alpha=0.0$ (Adam): mean 0.213 / last5 0.108
   - $\alpha=+0.5$: mean 0.382 / last5 0.197
   - $\alpha=+1.0$: mean 0.577 / last5 0.464
   - $\alpha=+1.5$: mean 0.742 / last5 0.633
   - $\alpha=+2.0$: mean **0.783** / last5 **0.682 ± 0.005**, dead 10.4%.
4. **H2 (Transition Shock Window) CONFIRMED for STR, OPPOSITE for AdamO:**
   - STR ($\alpha=1.0$) active ONLY in first 5 epochs beats always-on (`all`) by **+17.1 pp** on last5 (`0.513` vs `0.341`) and **+7.6 pp** on mean (`0.594` vs `0.518`).
   - AdamO (Rosseau et al., ICML 2026) is the opposite: `all` (`0.791`) beats `first_5` (`0.308`) and `last_5` (`0.294`).
5. **H7 (Hybrid: STR in first K epochs + AdamO) DOMINATES AdamO everywhere on Random-Label:**
   - ReLU $\lambda=0.002$: AdamO 0.457 / last5 0.379 → **Hybrid 0.786 / last5 0.734 (+35.5 pp)**
   - ReLU $\lambda=0.005$: AdamO 0.635 / last5 0.626 → **Hybrid 0.854 / last5 0.797 (+17.1 pp)**
   - ReLU $\lambda=0.01$: AdamO 0.846 / last5 0.845 ($\kappa=4764$) → **Hybrid 0.910 / last5 0.885 ($\kappa=203$, 23× better!)**
   - GELU $\lambda=0.01$: AdamO 0.865 / last5 0.854 ($\kappa=9331$) → **Hybrid 0.927 / last5 0.906 ($\kappa=166$, 56× better!)**
   - Hybrid + AdamW (`wd=1e-2`) only gets 0.583 → synergy is specifically with dynamical isometry (AdamO), not weight decay.
6. **H8 (Layer synergy):** On Random-Label, `L0_only` (0.342), `L1_only` (0.219), `Head_only` (0.213) all collapse to 0.108 by the end, whereas `L0 + L1` together jumps to 0.592 / last5 0.471.
7. **H10 (Depth scaling):** On Depth-4 MLP: Adam 0.165, AdamO 0.545 ± 0.257, **Hybrid 0.928 ± 0.016 (+38.4 pp, 16× lower std)**. On Depth-6 ReLU (no skip/norm), all degrade (Adam 0.194, AdamO 0.527, Hybrid 0.452, though Hybrid has better first5 0.874 vs 0.713 and fewer dead ReLUs 24.6% vs 34.2%).
8. **H11 (Task-agnostic auto-trigger):** Triggering STR for 5 epochs whenever `probe_loss > EMA + 2σ` fires 29.0/29.0 times (100% precision/recall) and achieves **0.899 / last5 0.863** (matching oracle 0.910 / 0.885 without knowing task boundaries).

## Constraints for our next step
- Remaining GPU budget on Runpod: **$1.00 max** (we have RTX 4090 / RTX PRO 4000 Blackwell at ~$0.34–$0.57/hr, so ~1.5–2.5 GPU-hours).
- We need to write a clean English paper in Overleaf (`SAPFIR_Paper_Overleaf`) + run the highest-impact Round 3 experiments within $1.00.

## Questions for you (answer concisely in Russian, structured in 4 bullets)
1. **Critical review / red flags:** What are the top 2–3 methodological holes or reviewer objections we MUST address right now (e.g., effective step size / gradient norm confound in STR? Why did STR alone not beat AdamO on Permuted MNIST? Depth-6 failure? SVD cost vs Newton-Schulz/Muon)?
2. **Optimal $1.00 Round 3 experiment design:** Given ~$1.00 (~2 GPU-hours), what exact benchmark(s) + baselines (e.g., CIFAR-10 / CIFAR-100 on CNN/ResNet-18, Muon, NaP, CBP, wall-clock overhead, effective-norm-matched control for STR) give the biggest A* credibility boost?
3. **Theory sketch:** Give a tight, honest sketch of 1–2 provable propositions/theorems (e.g., on linear networks or local quadratic/NTK model) explaining (a) why $\sigma_k^{-\alpha}$ compresses $\kappa(W)$ faster during transition shock, and (b) why turning it off after $K$ epochs beats always-on.
4. **Paper positioning & title:** Suggest the sharpest A*-style title and 3-sentence main contribution framing.
