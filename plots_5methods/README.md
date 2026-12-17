# Графики по 5 запрошенным методам (без новых обучений)

Все графики построены строго по уже имеющимся результатам в `experiments/`:
- [round5_timing_summary.txt](file:///Users/kenda/dev/saphit_a*/experiments/round5_timing_summary.txt) (`Part E`: `Adam`, `AdamO_all`, `STR_f5`, `Hybrid_f5`)
- [round7_summary.txt](file:///Users/kenda/dev/saphit_a*/experiments/round7_summary.txt) (`STR_f5_epoch`, `STR_frozen_cos`, `Hybrid_frozen_exp5`)
- [round8_recos_summary.txt](file:///Users/kenda/dev/saphit_a*/experiments/round8_recos_summary.txt) (`STR_cos_grad_gate`, `Hybrid_recos_gate`)

## Файлы
1. `01_adam.png` — `Adam` (`Mean 21.15%`, `Last-5 10.86%`, `Dead 56.4%`)
2. `02_adamo.png` — `AdamO` (`Mean 87.47%`, `Last-5 87.05%`, `Dead 0.4%`)
3. `03_str.png` — `STR` (`Projected STR f5`: `65.60%` vs `Residual STR f5`: `46.06%`)
4. `04_str_fixed_cos.png` — `STR fixed (cos)` (`Frozen Residual STR + Cosine schedule`: `58.05%` и `Cosine grad gate`: `49.36%`)
5. `05_adamo_plus_str_fixed_cos_NOT_RUN.png` — **не запускался** (`Hybrid_frozen_cos_sched` / `Hybrid_cos_grad_gate` отсутствуют в прогонах; для ориентира показаны ближайшие измеренные `Hybrid`-ветви: `Projected STR f5 + AdamO` `91.85%`, `Frozen Exp5 + AdamO` `89.51%`, `Frozen Recos-Gate + AdamO` `96.27%`)
6. `00_overview_comparison.png` — сводное сравнение всех измеренных методов.

## Подробные CSV-файлы
- `01_adam.csv` — `Adam` (30 задач continual + возрастные зонды `t=0,5,15,30`)
- `02_adamo.csv` — `AdamO` (`AdamO_all`, `AdamO_f5` + возрастные зонды)
- `03_str.csv` — `STR` (`Projected`/`Residual`, `epoch`/`frozen`, continual + возрастные зонды + `Control B/C`)
- `04_str_fixed_cos.csv` — `STR fixed (cos)` (`STR_frozen_cos`, `STR_cos_grad_gate`)
- `05_adamo_plus_str_fixed_cos.csv` — честная фиксация `NOT_RUN` для `AdamO + STR fixed (cos)` + ближайшие измеренные `Hybrid`-референсы
- `all_5methods_summary.csv` — единая сводная таблица по 30-задачному протоколу.
