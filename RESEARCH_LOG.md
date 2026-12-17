# Research Log — Neural Plasticity & Spectral Interventions (`saphir-intensive-neural-plasticity`)

**Working Title:** *Beyond the Spectrum: When Identical Spectra and Identical Functions Yield Different Neural Plasticity*  
**Repository:** `https://github.com/keeendaaa/saphir-intensive-neural-plasticity`  
**Total GPU Spend (All 6 Rounds, ~1,080+ runs):** `$0.884` on Runpod (all Pods terminated, `$0` active billing; balance `$3.285`).

---

## 1. Chronology of Actions & Decisions

1. **Literature Grounding:**
   - Analyzed **GraMa / ReGraMa** (Liu et al., NeurIPS 2025) — pre-activation gradient magnitudes vs activation-based ReDo for detecting inactive neurons.
   - Analyzed **AdamO** (Rosseau et al., 2026, `arXiv:2606.09762`) — empirical NTK isotropy, layer-wise dynamical isometry ($\|W^\top W - I\|_F^2$), decoupled orthogonalization.
   - Aligned with **Topic 1** of the SAPFIR AI Intensive: *Does loss of plasticity stem from an ill-conditioned weight spectrum (SingularClip) or singular-vector orientations at a fixed spectrum?*

2. **Round 1 — Initial 6 Hypotheses (75 configs × 3 seeds = 225 runs, RTX 4000 Ada, `$0.235`):**
   - Tested **H1** (coordinate/neuron inverse weight-magnitude gradient scaling), **H2** (transition shock window vs continuous), **H3** (Spectral Transition Recruiting, STR: scaling gradients by $(\sigma_k+\varepsilon)^{-\alpha}$ in the singular basis), **H4** (Adam $v_t$ inertia: reset vs sign-flip decay), **H5** (layer-wise H1), **H6** (Cyclic Permuted MNIST Pareto front).
   - **Key discoveries:**
     - **H1 REFUTED:** Coordinate/neuron scaling gives zero gain over Adam (`0.214` vs `0.209` on Random-Label MNIST ReLU; `0.313` vs `0.311` on GELU).
     - **H3 STRONGLY CONFIRMED:** Same idea in the singular basis jumps to `mean 0.594 / last5 0.513` (vs Adam `0.209 / 0.108`) with $\kappa(W) = 297$ (9× lower than AdamO `2588`).
     - **H2 CONFIRMED FOR STR, OPPOSITE FOR ADAMO:** STR restricted to first 5 epochs beats continuous STR by **+17.1 pp** (`0.513` vs `0.341`), whereas AdamO requires continuous application (`0.791` vs `0.308`).
     - **H4:** Boundary $v_t$ reset helps early tasks (`0.667 → 0.759`) but fails long-term; sign-flip $v_t$ decay catastrophically kills 99.9% of ReLUs.
     - **H6:** Mild `AdamO (λ=5e-3)` Pareto-dominates Adam on Cyclic Permuted MNIST (`0.9522 / ret 0.9306` vs `0.9465 / ret 0.9300`).

3. **Round 2 — Deepening STR + Hybrid (46 configs × 3 seeds = 138 runs, RTX PRO 4000 Blackwell, `$0.160`):**
   - **H7 (Hybrid STR first-K + AdamO) CONFIRMED:** Dominates AdamO across all $\lambda \in \{0.002, 0.005, 0.01\}$ on Random-Label ReLU (`+35.5 / +17.1 / +6.4 pp`) and GELU (`0.865 → 0.927`, $\kappa$ improved **56×**). Synergy is specific to isometry (`Hybrid + AdamW` only gets `0.583`).
   - **H8 (Layer synergy for STR):** Neither `L0_only` nor `L1_only` nor `Head_only` prevents collapse alone (`last5 = 0.108`), but `L0 + L1` together jumps to `0.471` (matching all-layer STR without touching the classifier head).
   - **H9 (Monotonic causality curve across $\alpha \in [-1, +2]$):** Flatline at $\alpha \le 0$ (`0.213–0.227`), strictly monotonic climb for $\alpha > 0$ up to **`0.783 / last5 0.682 ± 0.005`** at $\alpha = +2.0$ (pure STR without AdamO!).
   - **H10 (Depth scaling):** On **Depth-4 MLP**, Hybrid beats AdamO by **+38.4 pp** (`0.928 ± 0.016` vs `0.545 ± 0.257`, 16× lower std). On **Depth-6 plain ReLU** (no skip/norm), all methods degrade (`Hybrid 0.452` vs `AdamO 0.527`, though Hybrid has higher early accuracy `0.874` vs `0.713`).
   - **H11 (Task-agnostic Auto-Trigger):** Simple EMA loss-spike detector (`probe_loss > EMA + 2σ`) fires **29.0 / 29.0** task switches (100% precision/recall) and achieves `0.899 / last5 0.863` (98.8% of oracle without knowing task boundaries).

4. **Codex (`gpt-6.3-astra`, `medium`) Review #1 & Round 3 — Mechanistic Controls + CIFAR-10 CNN (20 configs × 3 seeds = 60 runs, RTX 2000 Ada, `$0.190`):**
   - **P0 Mechanistic Controls (Random-Label MNIST, ReLU):**
     - `STR_NormMatched` (exact layer-wise Adam update norm $\|\Delta W\|_F$ matched to Adam): **99–100% of gain survives** ($\alpha=1$: `0.486 ± 0.008` vs raw `0.479`; $\alpha=2$: `0.677 ± 0.054` vs raw `0.676`). Kills the "hidden lr warmup" confound!
     - `STR_Shuffled_NM` (same multipliers $s_k$, norm-matched, randomly permuted across singular modes): **collapses by -35.3 pp ($\alpha=1$) and -52.2 pp ($\alpha=2$)**!
     - **Proposition 1 empirical verification:** $(s_r - 1)|g_r|/\sigma_r > (1 - s_1)g_1/\sigma_1$ holds on **92.7%** of early transition steps (`LHS median = 0.192` vs `RHS = 0.0039`, ~49× margin).
   - **P1 External Validity (CIFAR-10 Small CNN 32–64–128, 15 tasks):**
     - *Label-Shuffled (test acc):* `Adam` does not lose plasticity (`0.726`), **`Muon` loses -6.1 pp** (`0.733 → 0.672`), `AdamO` (`0.743`) and `Hybrid` (`0.741`) improve generalization.
     - *Random-Label (hard CNN stress test):* `Adam`, `Muon`, and standalone `STR` collapse to `0.107`; `AdamO` retains `0.357 ± 0.016`; `Hybrid` reaches higher mean `0.472 ± 0.301` with high seed variance. Boundary insight: unfolded 3×3 conv layers naturally have low $\kappa \approx 20$ vs MLP $\kappa > 2500$.

5. **Codex (`gpt-6.3-astra`, `medium`) Review #2 & Round 4 — Topic 1 Single-Probe 2×2 Factorial Disentanglement (COMPLETED: 360 runs = 20 aging + 340 probe runs, 5 seeds, RTX A4000, `$0.067`):**
   - Exact single-probe design on frozen aged checkpoints (5 seeds × 19 branches × 4 combos: `Shallow 784-256-10 LN→ReLU` [SingularClip setup] & `Deep 784-256-256-10 plain ReLU` × `Permuted MNIST` & `Random-Label MNIST`), with Adam state reset at the probe boundary (`Aged-KeepOpt` included as control).
   - **Shallow Random-Label (`784-256-10 LN→ReLU`, gap 11.02 pp online / 24.01 pp final):**
     - `Rot-Both` (exact same bad spectrum $\kappa = 34.7$) recovers **+64.9% online / +64.3% final** (`+7.16 ± 1.16 pp`). Asymmetric: `Rot-Right` ($V$) = +37.1%, `Rot-Left` ($U$) = -9.8%.
     - `Clip-NM` (SingularClip, $\kappa = 4.0$) recovers only **+17.7% online / +11.6% final**; `White` ($\kappa = 1.0$) recovers +45.7%.
     - `Rot-Clip` (+62.8%) and `Rot-White` (+62.1%) add **zero** over `Rot-Both` (+64.9%) $\Rightarrow$ **orientations dominate over spectrum** on the SingularClip setup.
   - **Shallow Permuted MNIST (gap 8.81 pp online / 3.51 pp final):**
     - Same direction: `Rot-Both` (+22.3% online / +31.3% final) $\gg$ `Clip-NM` (+1.8% / +3.4%), while `Rot-White` (+21.3% / +30.8%) adds nothing over `Rot-Both`. `Aged-KeepOpt` (+52.9%) confirms Adam-state reset is essential to avoid state confounds.
   - **Deep Random-Label (`784-256-256-10 plain ReLU`, gap 55.99 pp online / 87.86 pp final, dead-ReLU collapse):**
     - Exact function-preserving rescaling (`Scale-Down/Up`, `Random-D`, `Balance-D`, $\max|\Delta f| \le 1.2\times 10^{-7}$): **0.0% recovery** (dead ReLUs stay dead).
     - Both `Rot-Both` (+116.8% online / +101.3% final, same $\kappa = 1780$) and `White` (+126.5% / +101.5%) escape the dead-ReLU trap.
     - **Dead-checkpoint recovery:** `STR` alone = 0.0%, `AdamO` = +39.7% online / +64.2% final, **`STR+AdamO` = +57.7% online / +81.7% final** (+18.0 pp online / +17.5 pp final over `AdamO`). `White+STR` (+124.1%) $\approx$ `White` (+126.5%) confirms STR requires spectral anisotropy.
   - **Deep Permuted MNIST (gap 5.20 pp online / 2.30 pp final):**
     - **Major Surprise — Exact function-preserving `Scale-Down` ($c = 0.25$, $\max|\Delta f| = 0.0$, identical $\kappa = 5073.2$) recovers +75.4% online (`+3.92 ± 0.80 pp`) and +71.3% final test accuracy (`0.9261` vs `Aged 0.9097`)!**
     - Opposite direction `Scale-Up` ($c = 4.0$) **hurts** (-21.8% / -44.3%). Even `Random-D` (which *blows up* $\kappa$ from `5,073` to `394,670`!) recovers **+45.3% online / +34.3% final**, decoupling plasticity recovery from $\kappa(W)$ entirely via effective step-size / weight-norm geometry.

---

## 2. Current Artifacts & Synced Files

- **Paper (Overleaf-ready):** `SAPFIR_Paper_Overleaf/main.tex`, `references.bib`, `fig1_causality_controls.pdf`, `fig2_temporal_complementarity.pdf`, `fig3_cifar10_cnn.pdf`, `fig4_topic1_factorial.pdf` (plus `.png` versions and `SAPFIR_Paper_Overleaf.zip` locally).
- **Experiments & Raw Summaries:** `experiments/run_experiments.py`, `run_experiments_round2.py`, `run_experiments_round3.py`, `run_topic1_factorial.py`, `all_results_summary.txt`, `round2_results_summary.txt`, `round3_results_summary.txt`, `round4_topic1_factorial_summary.txt`.
- **ToughAIPaperReviewer Audit & Astra 6.3 Debate (`Audit_Results/20261216-2255/`):**
  - 8 independent domain subagents audited `02b48dd` (157 objects: 155 `checked`, 2 `partial` in Editorial). Found **30 unique issues** (**10 🔴 Critical**, **20 🟡 Noncritical**).
  - Full deliverables: `01_Summary_Critical.pdf`, `02_Noncritical.pdf`, `03_Full_Report.md`, `ASTRA_DEBATE.md`, `ASTRA_DEBATE_ROUND2.md`, `issues.json`, `objects.json`, `01_Theory.md`–`08_Editorial.md`.
- **Round 5 (`experiments/run_round5_timing.py`, `round5_timing_summary.txt`, RTX A4000, `$0.098`):**
  - Matched Intervention Timing ($t \in \{0, 5, 15, 30\}$, 5 paired seeds): at $t=5$ (75.9% L1 dead), `Adam` revives 0% (`17.22%` online), **`STR` alone revives 75% of dead L1 units** (`61.64 ± 2.92%` online / `96.57 ± 1.33%` final, `+44.42 ± 4.37 pp`), and **`Hybrid` revives 100%** (`71.51 ± 0.86%`, `+4.42 ± 1.05 pp` over `AdamO`).
  - `Part E` (unified epoch-cached SVD, 3 seeds): `STR_f5` (`65.60 ± 2.33%`) > `STR_all` (`55.59 ± 1.63%`, `+10.01 pp`); `AdamO_all` (`87.05 ± 2.52%`) > `AdamO_f5` (`37.07 ± 5.27%`, `+49.98 pp`); **`Hybrid_f5` = `91.85 ± 0.32%`** (`0.0%` dead, $\kappa=144.2$, `+4.80 pp` over `AdamO_all` with 7.9× lower SD).
  - Teammate `Part G` (`origin/test_prove:OnePage_v05.ipynb`): sign-free Prop. 1 condition `(s_1-1)g_1/sigma_1 > (s_r-1)g_r/sigma_r` verified with **`98.3%` (177/180)** sign agreement on pure-SGD MNIST MLP.
- **Round 6 (`experiments/run_round6_final_controls.py`, `round6_controls_summary.txt`, RTX A4000, `$0.133`):**
  - **Control A (Head-Reset Ablation, 5 paired seeds):** Resetting classifier head equalizes `ep0_CE` to `2.43–2.49` (10% chance acc); **`Rot-Both+HR` reaches `66.30 ± 0.69%` online (`98.69%` final)** — 97% of `Fresh` (`67.17%`) and **`+8.05 pp` above `Clip-NM+HR`** (`58.25 ± 0.63%`). On `deep_rl`, head reset alone yields 0% (`11.23%` vs `11.14%`).
  - **Control B (5-Branch Causal Knockout of Cross-Neuron Mixing, 5 paired seeds):** `Adam` (`17.22%`, 0% rev) $\approx$ `Proj-Only` (`17.17%`, 0% rev) $\approx$ **`Proj-STR-MaskDead` knockout (`18.19%`, 0% rev at $t=5$; `11.94%` at $t=30$)** vs **`Residual-STR` (`62.94 ± 3.06%`, 75% rev)** & `Projected-STR` (`61.64%`, 75% rev) — direct causal proof of off-diagonal cross-neuron mixing!
  - **Control C (Frozen-Basis STR — Teammate #3, 5 paired seeds):** Reusing 1 SVD from end of task $t-1$ for all $K=5$ epochs (`80%` fewer SVDs) matches or slightly improves over epoch-cached STR across all ages (`STR`: `-0.18`, `+0.25`, `-0.55 pp`; `Hybrid`: `+0.27`, `+0.31`, `+0.64 pp`).
- **Round 7 (`experiments/run_round7_relaxed_frozen_str.py`, `round7_summary.txt`, RTX A4000, 444s, ~`$0.04`):**
  - Tested **Frozen-Basis STR** (freezing $(U_0, s_k, V_0^\top)$ once at task entry, 1 SVD/task) across all 35 epochs with relaxation schedules $\gamma_e \in [0, 1]$ on 30-task Random-Label MNIST (3 seeds, `bs=256`, Residual STR):
    - `Adam`: `mean 0.2115 / last5 0.1086±0.0008`, `dead 56.4%`
    - `STR_f5_epoch` (hard cutoff $K=5$, epoch-cached): `mean 0.5923 / last5 0.4606±0.0621`, `dead 5.0%`
    - `STR_frozen_const` (frozen $s_k$, $\gamma_e=1$ all 35 ep): **`mean 0.7635±0.0432 / last5 0.5997±0.0785`**, `dead 2.3%`, $\kappa=335.4$ (**+13.9 pp** Last-5 over `STR_f5_epoch`, reversing the non-frozen `STR_all` penalty!)
    - `STR_frozen_cos` (frozen $s_k$, cosine relaxation $1 \to 0$ over 35 ep): **`first5 0.9266 / mean 0.7015±0.0627 / last5 0.5805±0.0959`**, `dead 2.4%`, $\kappa=1512.6$ (**+12.0 pp** Last-5 over `STR_f5_epoch`, best early-task accuracy!)
    - `STR_frozen_exp5` ($\gamma_e = e^{-e/5}$, too fast decay): `mean 0.4737 / last5 0.3040±0.0665`, `dead 11.8%`
    - `Hybrid_frozen_exp5` (`STR_frozen_exp5 + AdamO`): `mean 0.9208±0.0098 / last5 0.8951±0.0060`, `dead 0.7%`, $\kappa=473.4$
- **Round 8 (`experiments/run_round8_recos.py`, `round8_recos_summary.txt`, RTX A4000, ~12 min, ~`$0.05`):**
  - Evaluated `recos` (`arXiv:2602.05266`, Xinbo Ai 2026) as a diagnostic metric and adaptive relaxation gate ($\gamma_e = 1 - \max(0, \mathrm{recos}(G_e, G_{e-1}))$):
    - **Diagnostic (5 seeds, `deep_rl`):** `Frozen vs Live STR` operator concordance is `recos = 0.9777–0.9788` vs `cos = 0.9769–0.9780` (`+0.0007–0.0010`); `Scale-Down` output invariance gives `1.0000` on both.
    - **Adaptive Gate (3 seeds, 30 tasks × 35 ep, `bs=256`, frozen SVD):**
      - `STR_frozen_cos_sched`: `mean 0.7015±0.0627 / last5 0.5805±0.0959` (`avg_gamma=0.500`, `dead 2.4%`)
      - `STR_recos_grad_gate`: `mean 0.6707±0.0317 / last5 0.4385±0.0290` (`avg_gamma=0.875`, `dead 8.7%`)
      - `STR_cos_grad_gate`: `mean 0.6961±0.0406 / last5 0.4936±0.0631` (`avg_gamma=0.881`, `dead 8.5%`)
      - **`Hybrid_recos_gate` (`STR_recos_grad_gate + AdamO`):** **`mean 0.9561±0.0018 / last5 0.9627±0.0027`**, `dead 0.1%`, `avg_gamma=0.933` (**+4.42 pp** above `Hybrid_f5` `0.9185` and **+9.22 pp** above `AdamO_all` `0.8705`!).
- **Final Anonymous A* Manuscript & Day 1 One-Pager:**
  - `SAPFIR_Paper_Overleaf/main.tex` & `main_ru.tex` → compiled cleanly via `tectonic` to `main.pdf` / `main_ru.pdf` (0 errors, authors included, all 10 🔴 Critical Audit Issues closed, Appendix A proofs, Appendix B exploratory schedules, clean `fig1`–`fig4`), packaged in `SAPFIR_Paper_Overleaf.zip`.
  - `SAPFIR_OnePager_Day1.tex` → `SAPFIR_OnePager_Day1.pdf` (exact 2-page LaTeX format matching `Команда_4.pdf`).
- **Astra 6.3 AC Grooming of Round 7 & Round 8 (`Audit_Results/20261216-2255/ASTRA_DEBATE_ROUND78.md`):**
  - Identified critical operator distinction: Part E used **Projected STR** ($\mathcal{P}_{\mathrm{proj}}(G) = U\operatorname{diag}(s)U^\top G VV^\top$), while Round 7/8 used **Residual STR** ($\mathcal{P}_{\mathrm{res}}(G) = G + U\operatorname{diag}(s-1)U^\top G VV^\top$), differing by $G(I - VV^\top)$ on wide layers (`+19.54 pp` contrast at $K=5$).
  - Tightened `Abstract`, `Intro`, `Control C` (`-0.55` to `+0.64 pp`, no formal non-inferiority claim), `Table 2` / `Fig 4b` labels (`Projected STR`), `Conclusion`, and added `Section 4.3` ("Operator and schedule sensitivity") + `Appendix B` (`Table tab:frozen_schedules`, honest attribution limits for `96.27±0.27%` `Hybrid_recos_gate`).
  - Added `ai2026beyond` (`arXiv:2602.05266`) to `references.bib` and updated `CLAIMS.md` (`C4`–`C10`).
