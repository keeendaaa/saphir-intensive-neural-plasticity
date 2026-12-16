# Acceptance & Positive-Finding Recheck Log (`20261216-2255`)

All 8 domain roles were executed by separate subagents (`invoke_subagent`, TypeName `self`, real distinct conversation IDs logged in `manifest.md`).
- **Accepted complete (`accepted_complete`):** Theory, Algorithms, Practice, Reproducibility, Literature, Narrative, Notation.
- **Accepted partial (`accepted_partial`):** Editorial (2 partial items due to unmodified compile error at `main.tex:35` and unspecified target venue).
- **Orchestrator rechecks of key positive findings:**
  1. `shallow_rl` orientation dominance (`Rot-Both` +64.9% vs `Clip-NM` +17.7%) — verified against `experiments/round4_topic1_factorial_summary.txt` and `run_topic1_factorial.py`.
  2. `deep_pmnist` exact function-preserving `Scale-Down` (`max|Δf|=0.0`, κ=5073.2, +75.4% online / +71.3% final) — verified against `run_topic1_factorial.py` and `round4_topic1_factorial_summary.txt`.
  3. P0 controls (`STR_NormMatched` 0.486/0.677 vs `STR_Shuffled_NM` collapse) — verified against `round3_results_summary.txt`.
  4. Total run count (783 = 225 + 138 + 60 + 360) and zero train/test data leakage — verified across all 4 scripts.
