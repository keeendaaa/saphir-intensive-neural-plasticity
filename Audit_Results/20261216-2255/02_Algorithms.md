# Доменный отчёт: Algorithms (Метод и алгоритмы)

## 1. Паспорт проверки
- **Домен:** `Algorithms` (Метод и алгоритмы)
- **Проверяемая статья:** *Beyond the Spectrum: Disentangling Singular Orientations, Rescaling, and Spectral Transition Recruiting in Neural Plasticity* (`SAPFIR_Paper_Overleaf/main.tex`, Git commit `02b48dd679dbe7d27a6a7633334e4137e34f1668`)
- **Источник инструкций:** `/Users/kenda/Library/Application Support/orca/agy-sessions/3d6df73933e9b6b2e875cda9a438af79/brain/b628fb99-2272-46ad-ab0e-b0d75dc75434/scratch/ToughAIPaperReviewer` (`agents/Algorithms.md`, `rules/Common.md`, `rules/ReportFormat.md`)
- **ID субагента-исполнителя:** `2c168a67-bf50-4092-a312-5645ae7e519e`
- **Режим материалов и проверки кода:** `static` (полный текст `main.tex` и все 4 скрипта `experiments/run_experiments.py`, `run_experiments_round2.py`, `run_experiments_round3.py`, `run_topic1_factorial.py` + 4 сводки логов; без запусков на GPU)
- **Режим аудита:** `initial` (`is_new_this_run: false`)
- **Границы задачи:** Проверены все формулы, протоколы интервенций, алгоритмы предобуславливания, триггеры, контроли, метрики и соответствие между `main.tex` и кодом в `experiments/*.py`. Доказательства утверждений (Propositions 1–2) принадлежат домену `Theory`, сила эмпирических выводов — `Practice`, воспроизводимость и анонимность кода — `Reproducibility`/`Editorial`.

---

## 2. Краткое заключение
Проинвентаризированы и полностью проверены **12 алгоритмических объектов** (`ALG-OBJ-0001`–`ALG-OBJ-0012`), охватывающих весь текст `main.tex` (202 строки) и все 4 экспериментальных скрипта (`1637` строк кода).

**Выявлены 2 критических (`confirmed`) и 3 некритических (`confirmed`) замечания:**
1. **`ALG-F-0001` (🔴 КРИТИЧЕСКОЕ):** Эмпирическая верификация Proposition 1 («92.7% шагов») в `run_experiments_round3.py` (L142–150, L239) **не проверяет знаковое условие $g_1 \ge 0, g_r < 0$** и использует `abs(gr)`, из-за чего шаги с $g_r > 0$ (где STR **ухудшает** $\log\kappa$ быстрее SGD) и шаги с $g_1 < 0$ (где RHS $< 0$) ложно засчитываются как подтверждение; кроме того, эксперимент использует Adam (а не SGD) и логирует лишь 1 минибатч на задачу (`ep == 0 and i == 0`).
2. **`ALG-F-0002` (🔴 КРИТИЧЕСКОЕ):** Бейзлайн `Muon` на CIFAR-10 CNN не определён и не процитирован в `main.tex`, а в коде (`run_experiments_round3.py` L308–317) реализован не как Muon (ортогонализация SGD-моментума), а как ортогонализация сырого градиента `W.grad` (включая выходную голову `fc2` и 4D-свёртки) с последующей передачей в **Adam**, который покомпонентным делением на $\sqrt{\hat{v}_t}$ разрушает ортогональность.
3. **`ALG-F-0003` (🟡 НЕКРИТИЧЕСКОЕ):** Несоответствие кэширования SVD в STR: `main.tex` (L79) утверждает «cached once per epoch», но числа standalone STR в Table 2 (`0.513` vs `0.341`) взяты из Round 1 (`run_experiments.py` L158–164), где SVD пересчитывается на **каждом минибатче** (при кэшировании раз в эпоху в Rounds 2–3 результат на 3.4–4.9 п.п. ниже: `0.464` / `0.479`).
4. **`ALG-F-0004` (🟡 НЕКРИТИЧЕСКОЕ):** В Section 4 (Methodology) отсутствуют алгоритмические контракты и гиперпараметры для ряда ключевых методов и контролей (`STR_NormMatched`, `STR_Shuffled_NM`, `Auto-Trigger`, `Random-D` с жёстким seed 777, `Balance-D`, $\varepsilon=10^{-3}$ и сворачивание Conv2d в STR, случай широких матриц в `AdamO`, `H1 Coordinate`, расписание `ReDo`/`ReGraMa`).
5. **`ALG-F-0005` (🟡 НЕКРИТИЧЕСКОЕ):** Одношаговая пост-хок интервенция `Clip-NM` в Abstract/Table 1/Discussion отождествляется с `SingularClip`; не зафиксировано различие области применения слоёв (только скрытые слои в Round 4 vs все слои включая голову в Rounds 1–3); формула $A_{\text{online}}$ в L71 записана как невзвешенное среднее по батчам, тогда как код считает взвешенное по примерам среднее (расхождение на `deep_pmnist` и `deep_rl`).

**Установленные положительные выводы (в пределах статической проверки):**
- Протокол $2\times 2$ Single-Probe (`ALG-OBJ-0001`) чисто изолирует состаренный чекпоинт, состояние Adam и порядок минибатчей между ветвями.
- Сэмплирование случайных ортогональных матриц Хаара (`ALG-OBJ-0002`) корректно реализует алгоритм Меццадри (QR с коррекцией знака диагонали $R$), точно сохраняет $\Sigma$ и переиспользует $(Q_L, Q_R)$ в `Rot-Clip`/`Rot-White`.
- Алгебраическая формула STR Eq. (1) совпадает с кодом во всех 4 скриптах; рескейлинги `Scale-Down`/`Scale-Up`/`Random-D`/`Balance-D` математически точно сохраняют функцию $f_\theta(x)$ для ReLU-MLP (при $c, D_i > 0$); градиент `AdamO` для $\|W^\top W - I\|_F^2$ / $\|W W^\top - I\|_F^2$ вычислен с правильным знаком и коэффициентом 4.

---

## 3. Полный реестр объектов домена Algorithms

Метод инвентаризации: построчное чтение `SAPFIR_Paper_Overleaf/main.tex` (L1–202) и всех 4 файлов `experiments/*.py` с сопоставлением каждой упомянутой процедуры, интервенции, формулы, метрики и контрольного бейзлайна. JSON-реестр сохранён в [`work/Algorithms/objects.json`](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Algorithms/objects.json).

### Сводка покрытия по типам объектов
| Тип объекта | Всего ($N$) | `checked` | `partial` | `not_checked` | `not_applicable` | Незавершённых |
|---|---:|---:|---:|---:|---:|---:|
| `protocol` | 1 | 1 | 0 | 0 | 0 | 0 |
| `intervention` | 3 | 3 | 0 | 0 | 0 | 0 |
| `metric_procedure` | 1 | 1 | 0 | 0 | 0 | 0 |
| `algorithm` | 3 | 3 | 0 | 0 | 0 | 0 |
| `control_procedure` | 1 | 1 | 0 | 0 | 0 | 0 |
| `verification_procedure` | 1 | 1 | 0 | 0 | 0 | 0 |
| `theoretical_model` | 1 | 1 | 0 | 0 | 0 | 0 |
| `baseline_procedures` | 1 | 1 | 0 | 0 | 0 | 0 |
| **Итого** | **12** | **12** | **0** | **0** | **0** | **0** |

### Таблица объектов
| `object_id` | Тип | Название | Локация (`main.tex` / код) | Статус | Вердикт | Замечания |
|---|---|---|---|---|---|---|
| `ALG-OBJ-0001` | `protocol` | Single-Probe $2\times 2$ Factorial Protocol | `main.tex` L63–71; `run_topic1_factorial.py` L123–149, L229–374 | `checked` | `no_issue_found` | — |
| `ALG-OBJ-0002` | `intervention` | Haar Rotations (`Rot-Both/Left/Right`) | `main.tex` L66; `run_topic1_factorial.py` L61–67, L166–189, L284–293 | `checked` | `no_issue_found` | — |
| `ALG-OBJ-0003` | `intervention` | Spectrum Interventions (`Clip-NM`, `White`, `Rot-Clip`, `Rot-White`, `White+STR`) | `main.tex` L23, L67–68, L113–116, L126, L184; `run_topic1_factorial.py` L166–189 | `checked` | `issue_found` | `ALG-F-0005` |
| `ALG-OBJ-0004` | `intervention` | Exact Function-Preserving Rescaling (`Scale-Down/Up`, `Random-D`, `Balance-D`) | `main.tex` L69, L118–121; `run_topic1_factorial.py` L191–225 | `checked` | `issue_found` | `ALG-F-0004` |
| `ALG-OBJ-0005` | `metric_procedure` | Online Accuracy & Paired Recovery | `main.tex` L71; `run_topic1_factorial.py` L125–149, L335–374 | `checked` | `issue_found` | `ALG-F-0005` |
| `ALG-OBJ-0006` | `algorithm` | Spectral Transition Recruiting (STR) & Caching | `main.tex` L73–79; `run_experiments*.py`, `run_topic1_factorial.py` | `checked` | `issue_found` | `ALG-F-0003`, `ALG-F-0004` |
| `ALG-OBJ-0007` | `algorithm` | Decoupled `AdamO` & Hybrid (`STR + AdamO`) | `main.tex` L50, L79, L124–125, L153–157; все 4 скрипта | `checked` | `issue_found` | `ALG-F-0004`, `ALG-F-0005` |
| `ALG-OBJ-0008` | `algorithm` | Task-Agnostic Auto-Trigger | `main.tex` L23, L74, L155; `run_experiments_round2.py` L186–190, L213–228 | `checked` | `issue_found` | `ALG-F-0004` |
| `ALG-OBJ-0009` | `control_procedure` | STR Controls (`STR_NormMatched`, `STR_Shuffled_NM`, `H1 Elem/Neuron`) | `main.tex` L23, L148, L150–151, L165; `run_experiments.py` L149–157, `run_experiments_round3.py` L134–136, L156–198 | `checked` | `issue_found` | `ALG-F-0004` |
| `ALG-OBJ-0010` | `verification_procedure` | Proposition 1 & Empirical Verification | `main.tex` L35, L81–84; `run_experiments_round3.py` L142–150, L239, L257–260 | `checked` | `issue_found` | `ALG-F-0001` |
| `ALG-OBJ-0011` | `theoretical_model` | Proposition 2 (Finite-Horizon Switching) | `main.tex` L86–88 | `checked` | `no_issue_found` | — |
| `ALG-OBJ-0012` | `baseline_procedures` | Baselines (`Muon`, `ReDo`, `ReGraMa`, `Bias-Zero`) | `main.tex` L35, L45–46, L147, L178; `run_experiments.py` L98–123, `run_experiments_round3.py` L101–117, L308–317, `run_topic1_factorial.py` L160–164 | `checked` | `issue_found` | `ALG-F-0002`, `ALG-F-0004` |

---

## 4. Соответствие обязательным пунктам инструкции `agents/Algorithms.md`
| Пункт `Algorithms.md` | Покрытые объекты | Локация анализа в отчёте | Примечание |
|---|---|---|---|
| §2 Карта метода | `ALG-OBJ-0001`–`ALG-OBJ-0012` | Раздел 5.1 (Таблица 5.1) | Полная карта всех процедур и вариантов |
| §3 Постановка задачи и вывод | `ALG-OBJ-0001`, `0004`, `0005`, `0006`, `0007`, `0010`, `0011` | Разделы 5.2–5.3 | Проверены целевые функции, направления шагов, знаки |
| §3.1 Утверждения о `tractable`/`intractable` | — | Раздел 5.4 | **Неприменимо:** в `main.tex` отсутствуют заявления о `tractable`/`intractable` или асимптотической сложности |
| §4 Псевдокод и порядок операций | `ALG-OBJ-0001`–`ALG-OBJ-0010`, `0012` | Раздел 5.2 (Таблица 5.2) | Псевдокода-блока нет; проверены формулы и код Python построчно |
| §5 Теория, сложность и практические варианты | `ALG-OBJ-0003`, `0006`, `0007`, `0010`, `0011`, `0012` | Разделы 5.3–5.4, 9 | Переданы кросс-доменные вопросы в Theory, Practice, Reproducibility |
| §7 Обязательные 4 таблицы | Все 12 объектов | Разделы 5.1–5.4 | Все 4 таблицы присутствуют с предметными обоснованиями |

---

## 5. Обязательные детальные таблицы и анализ объектов

### 5.1. Карта процедур (Procedure Map)
| `object_id` | Входы и доступная информация | Выход | Последовательность ключевых операций | Локация описания / кода |
|---|---|---|---|---|
| `ALG-OBJ-0001` | Архитектура (`ShallowLNMLP`/`DeepPlainMLP`), $T$ задач старения, проба $T+1$, Adam ($\eta=10^{-3}$) | $A_{\text{online}}, A_{\text{final}}, R_j, \text{CI}_{95}, \kappa_{\text{pre}}$ | 1) Старение $T$ задач с сохранением состояния Adam; 2) `deepcopy` весов и `opt.state_dict()`; 3) Предрасчёт SVD и $(Q_L, Q_R)$; 4) Фиксированный `batch_orders` на $T+1$; 5) Прогон 15–19 ветвей со свежим Adam (кроме `Aged-KeepOpt`). | `main.tex` L63–71; `run_topic1_factorial.py` L229–374 |
| `ALG-OBJ-0002` | Матрица $W \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$ скрытого слоя, генератор `seed=9000+s` | $W_{\text{new}}$ с точным aged $\Sigma$ | 1) $M \sim \mathcal{N}(0, I)$, QR: $M=QR$; 2) $Q \leftarrow Q \cdot \mathrm{diag}(\mathrm{sign}(\mathrm{diag}(R)))$; 3) `Rot-Both`: $Q_L W Q_R^\top$; `Rot-Left`: $Q_L W$; `Rot-Right`: $W Q_R^\top$. | `main.tex` L66; `run_topic1_factorial.py` L61–67, L182–188 |
| `ALG-OBJ-0003` | $(U, S, V^\top, \|W\|_F)$ скрытых слоёв, опционально $(Q_L, Q_R)$ | $W_{\text{new}}$ с $\kappa=4$ или $\kappa=1$ | 1) $s_{\text{rms}} = \sqrt{\|W\|_F^2/r}$; 2) `Clip-NM`: $S'=\mathrm{clip}(S, 0.5 s_{\text{rms}}, 2 s_{\text{rms}})$, нормировка к $\|W\|_F$; `White`: $S' \equiv s_{\text{rms}}$; 3) $W'=U\mathrm{diag}(S')V^\top$; 4) В `Rot-*`: домножение на $Q_L, Q_R^\top$. | `main.tex` L67–68; `run_topic1_factorial.py` L166–189 |
| `ALG-OBJ-0004` | `DeepPlainMLP` (`fc1, fc2, fc3`), проба $X_{\text{check}}$ (256 примеров) | $W', b'$ с $\max|\Delta f| \le 5\cdot 10^{-6}$ | `Scale-Down/Up`: $(W_1, b_1)\cdot c$, $W_2/c$ ($c \in \{0.25, 4.0\}$). `Random-D`: log-uniform $d_1, d_2 \in [1/8, 8]$ (seed 777), диагональный рескейлинг пар `(fc1,fc2)` и `(fc2,fc3)`. `Balance-D`: последовательное выравнивание норм строк/столбцов (clip $[1/8,8]$). | `main.tex` L69; `run_topic1_factorial.py` L191–225 |
| `ALG-OBJ-0005` | Поток батчей $(x_b, y_b)$ на задаче $T+1$, результаты по 5 сидам | $A_{\text{online}}, R_j, \text{CI}_{95}$ | До `opt.step()` накапливаются `online_correct` и `online_total`; $R_j = \overline{A_j - A_{\text{Aged}}} / \overline{A_{\text{Fresh}} - A_{\text{Aged}}}$; $\text{CI}_{95} = 2.776 \cdot s_{d}/\sqrt{5}$. | `main.tex` L71; `run_topic1_factorial.py` L125–149, L335–374 |
| `ALG-OBJ-0006` | Вес $W$ (2D или Conv2d$\to$2D), градиент $G$, $\alpha, \varepsilon=10^{-3}$, окно $K$ | Модифицированный $G_{\text{STR}}$ | 1) Thin SVD $W=U\Sigma V^\top$ (в R1 — каждый шаг; в R2–R4 — кэш раз в эпоху); 2) $s_k = (\sigma_k+\varepsilon)^{-\alpha} / \text{mean}$; 3) $G_{\text{proj}} = U^\top G V$; 4) $G \leftarrow G + U ((\mathrm{diag}(s)-I)G_{\text{proj}}) V^\top$. | `main.tex` L73–79; все 4 скрипта |
| `ALG-OBJ-0007` | Параметры $W$, $\eta, \lambda$, опционально STR | Обновлённый $W$ | 1) `backward()`; 2) Если окно STR активно: `scale_spectral_grad`; 3) `opt.step()` (Adam); 4) Декапленный шаг AdamO: $W \leftarrow W - 4\eta\lambda W(W^\top W-I)$ (при $d_{\text{out}}\ge d_{\text{in}}$) или $-4\eta\lambda(WW^\top-I)W$ (при $d_{\text{out}}<d_{\text{in}}$). | `main.tex` L50, L79; все 4 скрипта |
| `ALG-OBJ-0008` | Первый батч эпохи `X_tr[:256], y_tr[:256]`, состояние `ema_loss, ema_var, trigger_left` | Флаг `spec_on` на текущую эпоху | 1) `probe_loss` без градиентов; 2) Инициализация `ema_loss = probe_loss` на ep=0, t=0; 3) Проверка `probe_loss > ema_loss + 2*sqrt(ema_var+1e-4)` при `trigger_left==0` $\Rightarrow$ `trigger_left=5`; 4) Обновление EMA ($\beta=0.9$). | `main.tex` L74; `run_experiments_round2.py` L186–190, L213–228 |
| `ALG-OBJ-0009` | Модель, Adam `opt`, градиенты, $\alpha$, `shuffle` | Обновлённые веса с $\|\Delta W\|_F = \|\Delta W_{\text{Adam}}\|_F$ | `STR_NormMatched`: 1) Dry-run расчёт $\|\Delta W_{\text{Adam}}\|_F$ из текущих $(m_{t-1}, v_{t-1}, g_t)$; 2) STR (или с перемешанным раз в эпоху $s_k$); 3) `opt.step()`; 4) Рескейлинг $W_t - W_{t-1}$ к `target_norm`. `H1 Elem/Neuron`: домножение `W.grad` на $(|W|+\varepsilon)^{-\alpha}$ или $(\|W_{i,:}\|_2+\varepsilon)^{-\alpha}$. | `main.tex` L23, L148–151; `run_experiments.py` L149–157; `run_experiments_round3.py` L134–136, L156–198 |
| `ALG-OBJ-0010` | $U, S, s_{\text{mult}}, G_{\text{proj}}$ в `run_p0_mnist` (`STR_raw_a1.0`) | `prop1_hold_rate`, медианы LHS и RHS | При `t >= 1 and ep == 0 and i == 0`: вычисление `lhs = (sr-1)*abs(gr)/sigr`, `rhs = (1-s1)*g1/sig1`, запись `lhs > rhs`. | `main.tex` L81–84; `run_experiments_round3.py` L142–150, L239 |
| `ALG-OBJ-0011` | Локальная квадратичная модель $\{h_k\}, \{s_k\}, \eta, K, T$ | Условие превосходства выключения STR после $K$ шагов | Сравнение $L^{\text{switch}}_T = \frac{1}{2}\sum_k h_k e_{k,K}^2 (1-\eta h_k)^{2(T-K)}$ и $L^{\text{cont}}_T = \frac{1}{2}\sum_k h_k e_{k,K}^2 (1-\eta s_k h_k)^{2(T-K)}$. | `main.tex` L86–88 |
| `ALG-OBJ-0012` | `SmallCNN` (`Muon`) / `MLP` (`ReDo`/`ReGraMa`) / `aged_model` (`Bias-Zero`) | Обновлённые веса / сброшенные нейроны | `Muon`: `newton_schulz_5(W.grad)` $\to$ рескейлинг к $\|G\|_F$ $\to$ `Adam.step()`. `ReDo`/`ReGraMa`: раз в задачу на `X_tr[:512]` сброс нейронов с нормированной активностью/градиентом $\le 0.01$. `Bias-Zero`: обнуление `bias` скрытых слоёв. | `main.tex` L45–46, L147, L178; `run_experiments.py` L98–123; `run_experiments_round3.py` L101–117, L308–317; `run_topic1_factorial.py` L160–164 |

---

### 5.2. Пошаговая сверка операций (Step Reconciliation)
| Объект / Операция | Формула и смысл | Типы / индексы / нормировка / обновляемые параметры | Конкретное свидетельство согласованности или расхождения |
|---|---|---|---|
| `ALG-OBJ-0002`: `random_haar_orthogonal` | $Q' = Q \mathrm{diag}(\mathrm{sign}(\mathrm{diag}(R)))$ | `Q: (n,n)`, `d: (n,)`, `Q * d.unsqueeze(0)` умножает $j$-й столбец $Q$ на $d_j \in \{-1, +1\}$ | **Согласовано.** Точный алгоритм Меццадри (2007). В `round4_topic1_factorial_summary.txt` у всех `Rot-*` $\kappa_{\text{pre}}$ совпадает с `Aged` до 0.1 (`34.7`, `7.7`, `1779.9`, `5073.1`). |
| `ALG-OBJ-0003`: `Clip-NM` / `White` | $S' = \mathrm{clip}(S, 0.5 s_{\text{rms}}, 2 s_{\text{rms}}) \cdot \frac{\|W\|_F}{\|S'\|_2}$ | `S: (r,)`, $s_{\text{rms}} = \sqrt{\|W\|_F^2 / r}$, обновляются только `hidden_linears().weight` | **Алгебра согласована** ($\kappa=4.0$ и $1.0$ в логах). **Семантическое расхождение (`ALG-F-0005`):** одношаговый `Clip-NM` назван `SingularClip` в Abstract/Table 1/Discussion. |
| `ALG-OBJ-0004`: `Scale-Down/Up`, `Random-D`, `Balance-D` | $W_1 \leftarrow D_1 W_1, b_1 \leftarrow D_1 b_1, W_2 \leftarrow D_2 W_2 D_1^{-1}, b_2 \leftarrow D_2 b_2, W_3 \leftarrow W_3 D_2^{-1}$ | $c>0$, $d_1, d_2 \in [1/8, 8]$; положительная однородность $\mathrm{ReLU}(D z) = D \mathrm{ReLU}(z)$ | **Точность сохранения функции подтверждена** ($\max|\Delta f| = 0.0$ для `Scale-*` и $\le 4.9\cdot 10^{-6}$ для `Random-D`/`Balance-D`). **Пробел спецификации (`ALG-F-0004`):** в `main.tex` не указаны log-uniform + фикс. seed 777 (`Random-D`) и последовательная формула `Balance-D`. |
| `ALG-OBJ-0005`: $A_{\text{online}}$ | Текст: $\frac{1}{N}\sum_{t=1}^N \mathrm{Acc}(\theta_{t-1}, B_t)$; Код: $\frac{\sum_t |B_t|\mathrm{Acc}(\theta_{t-1}, B_t)}{\sum_t |B_t|}$ | Оценка до `opt.step()`; батчи равны в `shallow_*`, но последний батч короче в `deep_pmnist` (16 vs 256) и `deep_rl` (208 vs 256) | **Частичное расхождение (`ALG-F-0005`):** формула в L71 не учитывает неравный размер последнего батча в `deep_*` (код вычисляет корректное взвешенное по примерам среднее). |
| `ALG-OBJ-0006`: STR Eq. (1) | $G_{\text{STR}} = G + U((\mathrm{diag}(s)-I)U^\top G V)V^\top$ | `s_mult.unsqueeze(1)` масштабирует $i$-ю строку $G_{\text{proj}}$ на $s_i$; дополнение $G - P_U G P_V$ не меняется; `eps=1e-3` | **Формула и код совпадают** (причём масштабирование недиагональных элементов $(i,j)$ левостороннее по $s_i$, несимметричное при транспонировании). **Расхождение кэширования (`ALG-F-0003`):** R1 (`run_experiments.py` L158–164) не кэширует SVD, в отличие от L79 и R2–R4. |
| `ALG-OBJ-0007`: `apply_adamo_step` | $W \leftarrow W - 4\eta\lambda W(W^\top W - I)$ ($d_{\text{out}}\ge d_{\text{in}}$) или $-4\eta\lambda(WW^\top-I)W$ ($d_{\text{out}}<d_{\text{in}}$) | Применяется после `opt.step()`; R1–R3: все слои включая голову; R4: только `hidden_linears()` | **Градиент и знак верны.** **Расхождение области (`ALG-F-0004`, `ALG-F-0005`):** не описаны случай $d_{\text{out}}<d_{\text{in}}$, коэффициент 4 и отличие охвата слоёв между R1–R3 и R4. |
| `ALG-OBJ-0008`: Auto-Trigger | `probe_loss > ema_loss + 2*sqrt(ema_var+1e-4)` и `trigger_left == 0` | $\beta=0.9$, `ema_var_0=0.01`, `trigger_epochs=5`, фикс. срез `X_tr[:256]`, без срабатывания на задаче 0 | **Реализация корректна и не использует границы задач.** **Пробел спецификации (`ALG-F-0004`):** все константы, блокировка и срез отсутствуют в `main.tex`. |
| `ALG-OBJ-0009`: `adam_step_norm_matched` | Dry-run $\Delta W_{\text{Adam}}$ из $(m_{t-1}, v_{t-1}, g_t)$; после STR+`opt.step()` масштаб $W_t - W_{t-1}$ к $\|\Delta W_{\text{Adam}}\|_F$ | Применяется к `p.ndim >= 2`; не изменяет `opt.state` при dry-run; `m, v` накапливают историю STR-градиентов | **Точный пошаговый контроль нормы смещения.** **Пробел спецификации (`ALG-F-0004`):** процедура и `STR_Shuffled_NM` не описаны в Section 4. |
| `ALG-OBJ-0010`: Проверка Prop. 1 | Prop. 1: при $g_1\ge 0, g_r < 0$, $(s_r-1)|g_r|/\sigma_r > (1-s_1)g_1/\sigma_1$. Код: `lhs=(sr-1)*abs(gr)/sigr`, `rhs=(1-s1)*g1/sig1`, `lhs > rhs` | Логируется только при `t>=1, ep==0, i==0` в `run_p0_mnist` (Adam!) | **КРИТИЧЕСКИЙ БАГ (`ALG-F-0001`):** отсутствует проверка `gr < 0` и `g1 >= 0`; `abs(gr)` переворачивает знак при $g_r > 0$; Adam вместо SGD; 1 минибатч вместо всех шагов окна. |
| `ALG-OBJ-0012`: `Muon` в `run_p1_cifar` | `O = newton_schulz_5(W.grad)`, `G.copy_(O * gn / ||O||)`, затем `Adam.step()` | Применяется ко всем `matrix_params()` включая `fc2` и 4D-свёртки; не использует SGD-моментум | **КРИТИЧЕСКОЕ РАСХОЖДЕНИЕ (`ALG-F-0002`):** это не Muon, а недокументированная эвристика «NS5 по сырому градиенту + Adam». |

---

### 5.3. Переходы между представлениями (Transitions Between Representations)
| Объект | Популяционный / теоретический объект | Эмпирическая оценка / конечный шаг | Параметризованная процедура | Экспериментальный вариант | Допущения и границы эквивалентности |
|---|---|---|---|---|---|
| `ALG-OBJ-0006` + `0010` (STR и Prop. 1) | Изменение $\Delta\log\kappa(W)$ при малом шаге SGD $W' = W - \eta G_{\text{STR}}$ с точным SVD | Первый порядок по $\eta$ на одном минибатче при $g_1\ge 0, g_r < 0$ | STR Eq. (1) + Adam с кэшем SVD раз в эпоху | R1 (без кэша, все слои), R2–R3 (с кэшем, все слои), R4 (с кэшем, скрытые слои) | Разрыв 1: Adam $\neq$ SGD. Разрыв 2: кэш SVD устаревает внутри эпохи (сдвиг 3.4–4.9 п.п. между R1 и R2–R3). Разрыв 3: код проверки Prop. 1 не проверяет знаки $g_1, g_r$. |
| `ALG-OBJ-0011` (Prop. 2) | Квадратичная модель $L(w)=\frac{1}{2}\sum_k h_k e_k^2$ с общим собственным базисом $\{h_k\}$ и фикс. $\{s_k\}$ | $e_{k,t+1} = (1-\eta s_k h_k)e_{k,t}$ | Выключение STR после $K$ эпох в нелинейной MLP/CNN с Adam | `first_5` vs `all` на RL-MNIST (Table 2, Fig. 2) | Идеализация: базис SVD весов $W$ не обязан совпадать с собственным базисом гессиана; $s_k$ меняется каждую эпоху; Adam меняет эффективный шаг; не указано условие устойчивости $\eta s_k h_k < 2$. |
| `ALG-OBJ-0003` (`Clip-NM`) | Регуляризация спектра весов в непрерывном обучении (`SingularClip`, Kastner et al., 2026) | Одношаговое обрезание $\sigma_k \in [0.5 s_{\text{rms}}, 2 s_{\text{rms}}]$ с сохранением $\|W\|_F$ | `apply_intervention("Clip-NM")` на замороженном чекпоинте перед пробой $T+1$ | Ветвь `Clip-NM` в Table 1 (Round 4) | Эквивалентно только как одношаговый прокси спектрального ремонта; не воспроизводит кумулятивный эффект SingularClip в ходе старения. |
| `ALG-OBJ-0012` (`Muon`) | Оптимизатор Muon (ортогонализация моментума SGD через NS-5 на скрытых 2D-матрицах + AdamW на остальных параметрах) | — | `newton_schulz_5(W.grad)` + рескейлинг нормы + `Adam.step()` на всех матрицах включая `fc2` | Ветвь `muon` на CIFAR-10 CNN (Fig. 3) | **Не эквивалентно Muon:** отсутствие моментума до NS-5, последующее деление на $\sqrt{\hat{v}_t}$ в Adam и применение к выходной голове `fc2` радикально меняют динамику. |

---

### 5.4. Заявления о ресурсах, вычислимости (`tractable`) и граничные случаи
- **Заявления о `tractable`/`intractable` и асимптотической сложности:** В `main.tex` отсутствуют явные заявления о `tractable`/`intractable` или асимптотических оценках $O(\cdot)$. Единственные ресурсные утверждения — кэширование SVD раз в эпоху (L79), измеренная стоимость прогонов на Runpod (`$0.653` за 783 прогона, L91/L200) и честное отнесение SVD-free полиномиальной аппроксимации к будущей работе (L190, L193). Поэтому таблица `tractable` отмечена как неприменимая по содержанию статьи.

| Условие корректности / граничный случай | Проверка по коду и формулам | Ограничения |
|---|---|---|
| Деление на ноль в STR ($W = 0$ или $\sigma_r = 0$) | В Eq. (1) и коде: `(S + 1e-3).pow(-alpha)` и `/(s_mult.mean() + 1e-12)`. При $\sigma_k = 0$ и $\varepsilon = 10^{-3} > 0$ знаменатель строго положителен, при $W=0$ получаем $s_k \equiv 1, G_{\text{STR}} = G$. | Устойчиво при всех $\alpha \in [-1, 2]$. При больших $\alpha > 0$ и малых $\sigma_r \ll 10^{-3}$ верхний предел $s_r$ ограничен $r$ (из-за нормировки на среднее). |
| Деление на ноль в `adam_step_norm_matched` | L196: `if cur_norm > 1e-12 and target_norm > 0:` — защищено от деления на ноль. | Если `target_norm == 0` при `cur_norm > 0`, рескейлинг пропускается (редкий крайний случай). |
| Знак диагонали $R$ в `random_haar_orthogonal` при $R_{ii}=0$ | L66: `d[d == 0] = 1.0` — защищает от обнуления столбца $Q$ (вероятность 0 для гауссовых матриц, но численно безопасно). | Нет. |
| Проверка Prop. 1 при $\sigma_r = 0$ | L147: `sigr = S[-1].item() + 1e-8` — защита от деления на 0, но расхождение с `eps=1e-3` в $s_k$. | Не устраняет основной баг с `abs(gr)` (`ALG-F-0001`). |
| Прямоугольные матрицы в `AdamO` | L101–106 (`round2`): ветвление `d_out >= d_in` ($W^\top W - I$) vs `d_out < d_in` ($W W^\top - I$) предотвращает неосуществимую ортогонализацию строк/столбцов большей размерности. | Корректно, но не отражено в формуле текста `main.tex` L50. |
| Вычислительная цена кэширования SVD | В логах Round 1 (без кэша) `H3_Spectral_a1.0_f5` занимает `497.3s` vs `96–113s` в Rounds 2–3 (с кэшем) — ускорение $\approx 4.5\times$, но со сдвигом точности (`ALG-F-0003`). | Замеры на разных GPU Runpod (см. `Reproducibility`). |

---

## 6. Таблица замечаний, краткие карточки и полные обоснования

| Локальный ID | Категория / Серьёзность | Статус | Уверенность | Связанные объекты | Краткое название |
|---|---|---|---|---|---|
| `ALG-F-0001` | 🔴 КРИТИЧЕСКОЕ | `open` | `confirmed` | `ALG-OBJ-0010` | Ошибочная эмпирическая проверка Proposition 1 (`abs(gr)`, отсутствие проверки знаков, Adam вместо SGD, 1 батч) |
| `ALG-F-0002` | 🔴 КРИТИЧЕСКОЕ | `open` | `confirmed` | `ALG-OBJ-0012` | Бейзлайн «Muon» не описан в статье и реализован как NS5 по сырому градиенту + Adam |
| `ALG-F-0003` | 🟡 НЕКРИТИЧЕСКОЕ | `open` | `confirmed` | `ALG-OBJ-0006` | Расхождение кэширования SVD между текстом (раз в эпоху) и Round 1 (на каждом шаге, Table 2) |
| `ALG-F-0004` | 🟡 НЕКРИТИЧЕСКОЕ | `open` | `confirmed` | `ALG-OBJ-0004`, `0006`–`0009`, `0012` | Неполные алгоритмические спецификации контролей, Auto-Trigger, рескейлингов и гиперпараметров в Methodology |
| `ALG-F-0005` | 🟡 НЕКРИТИЧЕСКОЕ | `open` | `confirmed` | `ALG-OBJ-0003`, `0005`, `0007` | Отождествление `Clip-NM` с `SingularClip`, недокументированная разница охвата слоёв (R4 vs R1–R3) и формула $A_{\text{online}}$ |

---

### Карточка `ALG-F-0001` — Ошибочная эмпирическая проверка Proposition 1 | 🔴 КРИТИЧЕСКОЕ
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` (§1 L35; §4.2 L81–84); `experiments/run_experiments_round3.py` (`scale_spectral_grad` L142–150; `run_p0_mnist` L239, L257–260).
- **Проблема:** Статья заявляет, что неравенство Proposition 1 подтверждено эмпирически на **92.7%** шагов переходов. Однако код проверки вычисляет `lhs = (sr - 1.0) * abs(gr) / sigr` и проверяет `lhs > rhs` **без проверки знакового условия $g_1 \ge 0, g_r < 0$**, причём в эксперименте используется **Adam** (а не SGD из Proposition 1) и логируется только **первый минибатч** каждой задачи (`ep == 0 and i == 0`).
- **Доказательство и влияние:** Из первого порядка $\Delta\log\kappa_{\text{STR}} - \Delta\log\kappa_{\text{SGD}} = -\eta\big((s_1 - 1)g_1/\sigma_1 - (s_r - 1)g_r/\sigma_r\big) + O(\eta^2)$, STR уменьшает $\log\kappa$ быстрее SGD тогда и только тогда, когда $-(s_r - 1)g_r/\sigma_r > (1 - s_1)g_1/\sigma_1$. Замена $-g_r = |g_r|$ верна **только** при $g_r < 0$. При $g_r > 0$ истинная левая часть отрицательна (STR сжимает $\sigma_r$ сильнее и **увеличивает** $\log\kappa$ быстрее SGD), но `abs(gr)` делает `lhs > 0`, ложно засчитывая шаг как подтверждение. Более того, при $g_1 < 0$ правая часть `rhs = (1 - s1)*g1/sig1 < 0`, поэтому `lhs > rhs` выполняется тривиально вне зависимости от знака $g_r$. Это подрывает ключевое теоретико-эмпирическое обоснование механизма STR (L35, L84).
- **Предлагаемое исправление:** В коде `run_experiments_round3.py` (L142–150, L239) проверять истинное безусловное неравенство `-(sr - 1.0) * gr / sigr > (1.0 - s1) * g1 / sig1` (и отдельно сообщать долю шагов, где выполняется гипотеза $g_1 \ge 0, g_r < 0$), логировать по всем шагам окна перехода, а также явно оговорить, что Proposition 1 относится к локальному шагу SGD, тогда как обучение ведётся Adam (либо проверить фактическое изменение $\Delta\log\kappa$ после шага Adam). Пример формулировки в `main.tex` после пересчёта:
  > *Logged across all transition-window steps on Random-Label MNIST ($\alpha=1.0$), the exact first-order SGD condition $-(s_r-1)g_r/\sigma_r > (1-s_1)g_1/\sigma_1$ holds on $X\%$ of steps (and on $Y\%$ of steps where $g_1 \ge 0, g_r < 0$), noting that training uses Adam rather than SGD.*
- **Критерий закрытия:** Удаление некорректной цифры `92.7%` или замена её пересчитанной метрикой без `abs(gr)` с раздельным отчётом по знаковой гипотезе, областью выборки и оговоркой SGD vs Adam.

---

### Карточка `ALG-F-0002` — Бейзлайн «Muon» не описан в статье и реализован не как Muon | 🔴 КРИТИЧЕСКОЕ
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` (§1 L35; Fig. 3 caption L178); `experiments/run_experiments_round3.py` (`newton_schulz_5` L101–117; `run_p1_cifar` L308–317).
- **Проблема:** В эксперименте внешней валидности на CIFAR-10 CNN сообщается, что `Muon` деградирует на $-6.1$ п.п. (Label-Shuffled) и коллапсирует до случайного угадывания (Random-Label). При этом в `main.tex` нет ни определения, ни ссылки на Muon, а реализация в `run_experiments_round3.py` не является оптимизатором Muon.
- **Доказательство и влияние:** В L308–317 код применяет 5 шагов Ньютона–Шульца к **сырому градиенту** `W.grad` (без SGD-моментума), нормирует его к $\|G\|_F$, применяет ко **всем** `matrix_params()` включая выходной классификатор `fc2` и свёрточные тензоры 4D$\to$2D, и передаёт модифицированный градиент в **Adam** (`opt.step()`). Покомпонентное деление на $\sqrt{\hat{v}_t}$ в Adam разрушает ортогональность обновления, а ортогонализация выходной головы противоречит стандартному рецепту Muon (Jordan et al., 2024: NS-5 по моментуму SGD для скрытых слоёв + AdamW для головы и 1D-параметров). Выводы Fig. 3 о слабости Muon не обоснованы.
- **Предлагаемое исправление:** Либо (а) переименовать вариант в тексте и на Fig. 3 (например, `NS5-Grad+Adam`) и явно описать его формулу в Methodology, не приписывая результат Muon; либо (б) реализовать стандартный Muon (SGD+momentum $\to$ NS-5 на скрытых слоях, AdamW на `fc2`/biases) и перепрогнать CIFAR-10. Минимальная правка текста (при варианте а):
  > *We also evaluate a Newton--Schulz-5 gradient-orthogonalization heuristic (\texttt{NS5-Adam}), which applies 5-step Newton--Schulz orthogonalization to raw matrix gradients (norm-matched to $\|G\|_F$) before an Adam step; we note this differs from standard momentum-based Muon.*
- **Критерий закрытия:** Либо переименование с точным описанием фактической эвристики, либо пересчёт CIFAR-10 с корректной реализацией Muon и ссылкой на первоисточник.

---

### Карточка `ALG-F-0003` — Расхождение кэширования SVD в STR между текстом и Round 1 (Table 2) | 🟡 НЕКРИТИЧЕСКОЕ
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` (§4.2 L79; Table 2 L149–150); `experiments/run_experiments.py` (L158–164) vs `run_experiments_round2.py` (L120–127) и `run_experiments_round3.py` (L129–139).
- **Проблема:** `main.tex` (L79) утверждает, что в STR разложение $(U, s, V^\top)$ кэшируется раз в эпоху. Однако строка Table 2 `STR (alpha=1.0, all 35 ep.) vs. (first 5 ep.)` (`0.341 / 0.513`) взята из Round 1 (`all_results_summary.txt` L14, L46), где `run_experiments.py` пересчитывает SVD **на каждом минибатче** без кэширования.
- **Доказательство и влияние:** При кэшировании SVD раз в эпоху (как заявлено в L79) тот же вариант `STR (alpha=1.0, first 5 ep.)` даёт `last5 = 0.4640` в Round 2 (`round2_results_summary.txt` L6, L16) и `0.4787` в Round 3 (`round3_results_summary.txt` L4) — на **3.4–4.9 п.п. ниже**, чем `0.513` в Table 2. Из-за смешивания результатов разных версий STR в одной таблице возникает кажущееся противоречие: `STR_NormMatched` (`0.486`, с кэшем в R3) составляет 101.5% от кэшированного `STR_raw` (`0.479` в R3, откуда взято «99–100%»), но лишь 94.7% от `0.513` в соседней строке Table 2. Качественный вывод (+17.1 п.п. в пользу окна перехода vs непрерывно) сохраняется, но количественная сопоставимость строк Table 2 нарушена.
- **Предлагаемое исправление:** Явно указать в подписи к Table 2 и §4.2, что в Round 1 SVD вычислялся на каждом шаге, а в Rounds 2–4 кэшировался раз в эпоху, и добавить в Table 2 (или сноску) кэшированный `STR_raw` из Round 3 (`0.479` для $\alpha=1.0$, `0.676` для $\alpha=2.0$) рядом с `STR_NormMatched` (`0.486` / `0.677`), чтобы соотношение 99–100% проверялось напрямую по таблице.
- **Критерий закрытия:** Устранение противоречия между описанием кэширования в L79 и данными Table 2 (уточнение протокола по раундам и сопоставимая пара `STR_raw` / `STR_NormMatched`).

---

### Карточка `ALG-F-0004` — Неполные алгоритмические спецификации контролей, Auto-Trigger и рескейлингов | 🟡 НЕКРИТИЧЕСКОЕ
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` (§4.1 L69; §4.2 L74–79; Table 1 L120–121; Table 2 L147–155); `experiments/run_experiments.py` (L98–123, L149–157), `run_experiments_round2.py` (L96–107, L186–190, L213–228), `run_experiments_round3.py` (L127–136, L156–198), `run_topic1_factorial.py` (L200–225).
- **Проблема:** В разделе Methodology отсутствуют точные определения и ключевые гиперпараметры для нескольких методов и контролей, фигурирующих в Abstract, Table 1 и Table 2, что делает невозможным однозначное воспроизведение по тексту статьи.
- **Доказательство и влияние:** Конкретные пропуски по коду:
  1. `STR_NormMatched` и `STR_Shuffled_NM`: не указано, что выравнивается именно **норма смещения параметров после шага Adam** $\|\Delta W_t\|_F = \|\Delta W_{\text{Adam}, t}\|_F$ (через dry-run по текущим $(m_{t-1}, v_{t-1}, g_t)$), а не норма градиента $\|G\|_F$, и что `Shuffled` перемешивает $s_k$ раз в эпоху в кэше SVD + применяет то же нормирование смещения.
  2. `Auto-Trigger`: не указаны $\beta=0.9$, начальная `ema_var=0.01`, порог `+1e-4`, блокировка повторного запуска `trigger_left==0`, длительность 5 эпох, проверка раз в эпоху на фиксированном срезе `X_tr[:256]` и отсутствие запуска на задаче 0 (`29.0/29.0 fires`).
  3. `Random-D` и `Balance-D`: не приведены уравнения диагонального рескейлинга, распределение `Random-D` (log-uniform на $[1/8, 8]$ с **фиксированным seed 777**, общим для всех 5 сидов!) и последовательная формула `Balance-D` (`sqrt((||W_out||+1e-8)/(||W_in||+1e-8))`, clip $[1/8, 8]$, сначала `(fc1,fc2)`, затем `(fc2,fc3)`).
  4. `STR` и `AdamO`: не указаны $\varepsilon = 10^{-3}$ в Eq. (1), матрицизация 4D-свёрток `(C_out, C_in*kH*kW)`, окно $K$ по бенчмаркам (`5/2/4`) и ветка широких матриц $\|WW^\top - I\|_F^2$ с коэффициентом $4\eta\lambda$ в `AdamO`.
  5. `H1 Coordinate Elem/Neuron`, `ReDo`, `ReGraMa`: не описаны в Methodology (для `ReDo`/`ReGraMa` не указано, что сброс выполняется раз в задачу на `X_tr[:512]` при $\tau=0.01$ без сброса моментов Adam).
- **Предлагаемое исправление:** Добавить краткий подраздел или таблицу гиперпараметров/контрактов (в §4 или в приложении), фиксирующий точные формулы и константы всех перечисленных процедур, а также заменить фиксированный seed `777` в `Random-D` на зависящий от `seed` при следующем прогоне (или явно задокументировать его).
- **Критерий закрытия:** Наличие полных, однозначных определений и гиперпараметров для `STR_NormMatched`, `STR_Shuffled_NM`, `Auto-Trigger`, `Random-D`/`Balance-D`, STR ($\varepsilon$, Conv2d, $K$), `AdamO` (wide-case) и бейзлайнов в тексте/приложении.

---

### Карточка `ALG-F-0005` — Отождествление `Clip-NM` с `SingularClip`, охват слоёв (R4 vs R1–R3) и формула $A_{\text{online}}$ | 🟡 НЕКРИТИЧЕСКОЕ
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` (Abstract L23; §4.1 L67, L71; Table 1 L105, L113; Discussion L184); `experiments/run_topic1_factorial.py` (L70–101, L125–149, L166–189) vs `run_experiments*.py`.
- **Проблема:** Три локальные неточности в описании протокола: (1) одношаговая пост-хок интервенция `Clip-NM` в Abstract (L23), Table 1 (L113) и Discussion (L184) именуется `SingularClip`; (2) не оговорено, что в Round 4 STR и AdamO применяются **только к скрытым слоям** (`hidden_linears()`), тогда как в Rounds 1–3 — ко **всем матричным слоям включая выходную голову**; (3) формула $A_{\text{online}} = \frac{1}{N}\sum_{t=1}^N \mathrm{Acc}(\theta_{t-1}, B_t)$ в L71 не совпадает с кодом (`online_correct / online_total`, взвешенное по примерам среднее) при некратном размере батча (`deep_pmnist`: $10000 \bmod 256 = 16$; `deep_rl`: $2000 \bmod 256 = 208$).
- **Доказательство и влияние:** См. `run_topic1_factorial.py` L72, L86 (`hidden_linears()`) vs `run_experiments_round2.py` L98, L112 (`linear_layers()`), L173–175 (`Clip-NM`) и L138–147 (`online_correct / online_total`). Отождествление одношагового `Clip-NM` с `SingularClip` может вводить читателя в заблуждение относительно характера сравнения с Kastner et al. (2026); различие охвата слоёв важно при интерпретации того, почему `STR` на пробе в Table 1 ведёт себя иначе, чем в Table 2.
- **Предлагаемое исправление:**
  1. Называть `Clip-NM` «one-shot norm-matched SingularClip proxy (`Clip-NM`)» в Abstract, Table 1 и Discussion.
  2. Явно указать в §4.2, что в непрерывном обучении (Rounds 1–3) STR и AdamO применяются ко всем матричным слоям, а в однопробном $2\times 2$ эксперименте (Round 4) — только к скрытым слоям.
  3. Исправить формулу в L71 на взвешенное по примерам среднее:
     > $A_{\text{online}} = \frac{\sum_{t=1}^N |B_t|\,\mathrm{Acc}(\theta_{t-1}, B_t)}{\sum_{t=1}^N |B_t|}$.
- **Критерий закрытия:** Уточнение терминологии `Clip-NM`, документирование охвата слоёв по раундам и приведение формулы $A_{\text{online}}$ в соответствие с кодом.

---

## 7. Проверка ранее выявленных замечаний
Неприменимо (`review_mode: initial`, предыдущих аудитов в истории нет).

## 8. Неподтверждённые вопросы, ограничения и неприменимые пункты
- **Ограничения проверки:** Режим `static` — код не запускался на GPU, поэтому количественная величина истинной доли выполнения Proposition 1 (без `abs(gr)` и с проверкой знакового условия) и результаты корректного Muon на CIFAR-10 не измерялись.
- **Неприменимые пункты:** В статье отсутствуют заявления о `tractable`/`intractable` и асимптотической сложности (`Algorithms.md` §3.1).

## 9. Кросс-доменные вопросы и передача наблюдений
1. **В `Theory`:**
   - По `ALG-OBJ-0010` (`ALG-F-0001`): проверить строгость самой формулировки Proposition 1 (простота сингулярных значений $\sigma_1 > \dots > \sigma_r > 0$, отсутствие доказательства в тексте, область применимости локального разложения).
   - По `ALG-OBJ-0011`: проверить достаточность формулировки Proposition 2 (отсутствие доказательства, не указаны условие устойчивости $\eta s_k h_k < 2$ и совпадение базиса SVD с гессианом).
2. **В `Practice` и `Literature`:**
   - По `ALG-F-0002`: учесть, что бейзлайн `Muon` на CIFAR-10 CNN (Fig. 3) фактически не является Muon (NS5 по сырому градиенту + Adam), и отсутствие цитирования Muon.
   - По `ALG-F-0005`: оценить корректность сравнения одношагового `Clip-NM` с `SingularClip` (Kastner et al., 2026).
   - По `ALG-F-0003`: проверить сопоставимость строк Table 2, собранных из Round 1 (без кэша SVD) и Rounds 2–3 (с кэшем SVD), а также сдвиг `AdamO` между Round 1 (`0.791`) и Round 2 (`0.845`).
3. **В `Reproducibility`:**
   - По `ALG-F-0004`: проверить жёстко заданный `manual_seed(777)` в `Random-D` (`run_topic1_factorial.py` L201), общий для всех 5 сидов, и неполноту описания гиперпараметров в тексте.

## 10. Ссылки на рабочие материалы
- Реестр объектов домена: [`work/Algorithms/objects.json`](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Algorithms/objects.json)
- История доработок на этапе приёмки: первичная сдача.
