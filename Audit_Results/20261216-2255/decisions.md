# Deduplication & Severity Decisions (`20261216-2255`)

- Merged `TH-F-0001`, `ALG-F-0001`, `EXP-F-0002`, `REP-F-0002` into **`ISSUE-0001` (Theory, critical)** — single root cause (invalid Prop. 1 empirical check in `run_experiments_round3.py:142-150,239`).
- Merged `ALG-F-0002`, `REP-F-0003`, and Muon portion of `EXP-F-0005` into **`ISSUE-0003` (Algorithms, critical)** — single root cause (NS on raw grad fed into Adam != Muon).
- Merged `EXP-F-0003`, `REP-F-0001`, `ALG-F-0003` into **`ISSUE-0005` (Practice, critical)** — single root cause (cross-round R1/R2 mixing + uncached vs cached SVD).
- Merged `NAR-F-0001` and `EXP-F-0004` into **`ISSUE-0008` (Narrative, critical)** — single root cause (metric/unit mixing in Abstract/Conclusion).
- Merged `ED-F-0001` with anonymity handoffs from Reproducibility/Narrative/Literature/Notation into **`ISSUE-0009` (Editorial, critical)** per `rules/Common.md` §10.1.
- Merged `LIT-F-0002` with Clip-NM framing portion of `ALG-F-0005` into **`ISSUE-0007` (Literature, critical)**.
- Overall audit status set to `partial` due to `ED-OBJ-0001` and `ED-OBJ-0016` (unmodified `main.tex:35` fails to compile).
