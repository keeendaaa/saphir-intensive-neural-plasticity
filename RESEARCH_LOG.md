# Research Log — Neural Plasticity & Spectral Interventions (`saphir-intensive-neural-plasticity`)

**Working Title:** *Spectrum or Orientation? Disentangling Plasticity Loss via Singular-Basis Interventions and Weak-Mode Recruiting*  
**Repository:** `https://github.com/keeendaaa/saphir-intensive-neural-plasticity`  
**Total GPU Spend (All 4 Rounds, 783 runs):** `$0.653` on Runpod (all Pods terminated, `$0` active billing).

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
  - 8 independent domain subagents audited `02b48dd` (157 objects: 155 `checked`, 2 `partial` in Editorial). Found **30 unique issues** (**10 🔴 Critical**, **20 🟡 Noncritical**): invalid Prop. 1 empirical check (`abs(gr)` bug + missing sign filter), missing proofs, misimplemented `Muon` (= `NS-Adam`), `Clip-NM` vs periodic `SingularClip` framing, metric mixing (`Mean` vs `Last-5`, `R%` vs raw `pp`), cross-round R1/R2 & SVD-caching mixing, selective `deep_pmnist` final-acc reporting, anonymity leak (`keeendaaa` / `SAPFIR`), and fatal LaTeX `&` compile error on line 35.
  - Full deliverables: `01_Summary_Critical.pdf`, `02_Noncritical.pdf`, `03_Full_Report.md`, `ASTRA_DEBATE.md`, `issues.json`, `objects.json`, `01_Theory.md`–`08_Editorial.md`.
  - **Codex Astra 6.3 (`gpt-6.3-astra`, `medium`) AC Debate Conclusion:** Flip contribution hierarchy to a **mechanistic causal study** (*"Beyond the Spectrum: When Identical Spectra and Identical Functions Yield Different Plasticity"*); all 10 Critical Issues are fixable at `$0` GPU spend by tightening claims, writing Appendix proofs, dropping `92.7%` and `Muon`, showing full online/final matrices & factorial interaction contrasts ($I = -5.35\text{ pp}$), anonymizing, and fixing LaTeX/plots. Optional single surgical GPU experiment (`≤$0.30`): Matched Intervention Timing Experiment ($t \in \{0, 5, 15, 30\}$, 4 branches `Adam / STR / AdamO / Hybrid`, logging dead-unit revival and interaction $I(t)$) to directly bridge Round 4 and Rounds 1–3.
