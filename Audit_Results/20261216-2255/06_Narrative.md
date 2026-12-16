# Доменный отчёт: Narrative (Аннотация, введение и логика изложения)

## 1. Метаданные и границы проверки

- **Домен:** `Narrative` (Аннотация, введение и логика изложения)
- **Статья:** *Beyond the Spectrum: Disentangling Singular Orientations, Rescaling, and Spectral Transition Recruiting in Neural Plasticity* (`SAPFIR_Paper_Overleaf/main.tex`, строки 1–202)
- **Зафиксированная версия:** Git commit `02b48dd679dbe7d27a6a7633334e4137e34f1668`
- **Источник инструкций:** `/Users/kenda/Library/Application Support/orca/agy-sessions/3d6df73933e9b6b2e875cda9a438af79/brain/b628fb99-2272-46ad-ab0e-b0d75dc75434/scratch/ToughAIPaperReviewer` (`agents/Narrative.md`, `rules/Common.md`, `rules/ReportFormat.md`, `rules/ignore.md`)
- **ID субагента:** `01a2f01a-fd72-45dc-9e55-4fefaf7af427`
- **Режим аудита:** `initial` (`is_new_this_run: false`); режим проверки материалов: `description/static` (полный текст `main.tex` и визуальная инспекция всех 4 PDF-рисунков `fig1`–`fig4`).
- **Границы задачи:** Проверяются заголовок, аннотация, введение, список вкладов, минимально достаточный фон, постановка задачи, соответствие обещаний доказательствам в тексте статьи, структура разделов и вводные обзоры, релевантность рисунков и наличие обязательной поясняющей схемы. Техническая верификация сырых логов и статистических вычислений относится к `Practice`/`Reproducibility`, доказательства предложений — к `Theory`, полнота алгоритмов — к `Algorithms`, библиография и новизна — к `Literature`, символы и `(ours)` — к `Notation`, вёрстка/ссылки/анонимность — к `Editorial`.

---

## 2. Краткое заключение и первичное понимание статьи

### 2.1. Первичное понимание (раздел 2 `Narrative.md`)

- **Какую задачу решает и для кого:** Для исследователей continual learning и динамики оптимизации глубоких сетей статья исследует причины *потери пластичности* (loss of plasticity) при последовательном обучении на нестационарных задачах и предлагает метод её смягчения во время переходов между задачами.
- **Что было известно и чего не хватало:** Недавние работы объясняли потерю пластичности плохим обусловливанием спектра сингулярных чисел $\Sigma$ матриц весов (SingularClip, AdamO) либо отмиранием нейронов (ReDo, ReGraMa). Однако клиппинг и ортогонализация одновременно меняют спектр $\Sigma$, норму, реализуемую функцию $f_\theta$ и активации, поэтому причинная роль спектра $\Sigma$, ориентаций сингулярных векторов $(U,V)$ и межслойной параметризации оставалась неразделённой.
- **Что предложено / установлено:** (1) $2\times 2$ факторный эксперимент на одной проверочной задаче (single-probe) для разделения вкладов ориентации, спектра и точно сохраняющего функцию перемасштабирования; (2) предобуславливатель градиента в сингулярном базисе *Spectral Transition Recruiting (STR)* в коротком окне перехода и его комбинация с непрерывным `AdamO` (*Hybrid*); (3) два локальных теоретических предложения без доказательств.
- **Почему это должно работать:** На ранних шагах новой задачи STR усиливает градиент вдоль слабых сингулярных направлений $(\sigma_k+\varepsilon)^{-\alpha}$, улучшая обусловленность, тогда как непрерывный AdamO предотвращает накопление мёртвых ReLU и деградацию на длинной дистанции.
- **Какие результаты поддерживают выводы:** 360 single-probe прогонов (5 сидов, Table 1, Fig. 1 в тексте) и 423 прогона continual learning на MNIST и CIFAR-10 CNN (3 сида, Table 2, Fig. 2–4 в тексте).
- **Где выводы перестают работать:** На Permuted MNIST и неглубоких CIFAR-10 CNN ($\kappa\approx 20$) Hybrid не превосходит AdamO (и имеет высокую дисперсию $\pm 0.30$ на Random-Label CNN); на 6-слойных ReLU MLP без skip-соединений методы деградируют (заявлено в тексте, но без данных); RL, ViT/ResNet-18 и постепенный дрейф не проверялись.

### 2.2. Итог по домену

Проверены все **21** объект домена (`checked: 21`, `partial: 0`, `not_checked: 0`, `not_applicable: 0`). Выявлено **6** подтверждённых замечаний: **2 критических** (`NAR-F-0001`, `NAR-F-0002`) и **4 некритических** (`NAR-F-0003`–`NAR-F-0006`).

- **Главные критические проблемы:**
  1. `NAR-F-0001`: Завышенные и смешивающие метрики/единицы измерения формулировки в Abstract и Conclusion (`+6.4` to `+38.4` pp смешивает Mean Acc и Last-5 Acc; `+18.0` pp для восстановления мёртвых чекпоинтов — это п.п. нормированного восстановления $R$, а не точности; аналогично `+71.3% final test accuracy` для `Scale-Down`; область действия auto-trigger завышена; опущены отрицательные результаты `STR+AdamO (probe only)` на 3 из 4 бенчмарков).
  2. `NAR-F-0002`: Раздел 5 (`Results`) не содержит ни одного предложения связного текста (только заголовки, 2 таблицы и 4 рисунка без ссылок в тексте), а обещанные в Abstract/Intro/Data эксперименты (6-слойные ReLU MLP, continual Permuted MNIST и Cyclic Permuted MNIST) полностью отсутствуют в результатах.
- **Подтверждённые положительные заключения:** Заголовок (`NAR-OBJ-0001`) соответствует фактическому предмету работы без неправомерного обобщения; постановка single-probe протокола в разделе 4.1 (`NAR-OBJ-0008`) ясно задаёт входы, условия, контроль состояния оптимизатора и метрики $A_{\text{online}}, R_j$.

---

## 3. Полный реестр объектов и сводка покрытия

Инвентаризация выполнена путём полного построчного чтения `SAPFIR_Paper_Overleaf/main.tex` (строки 1–202) и визуальной инспекции всех 4 PDF-рисунков (`fig1`–`fig4`), сверена со структурой разделов/таблиц/рисунков документа. Машиночитаемый реестр сохранён в [`work/Narrative/objects.json`](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Narrative/objects.json).

| Тип объекта | Метод выявления | Ожидалось ($N$) | `checked` | `partial` | `not_checked` | `not_applicable` |
|---|---|---:|---:|---:|---:|---:|
| `title` | Чтение `\title` (`main.tex:15`) | 1 | 1 | 0 | 0 | 0 |
| `abstract` | Чтение `abstract` (`main.tex:22-24`) | 1 | 1 | 0 | 0 | 0 |
| `introduction` | Чтение `\section{Introduction}` (`main.tex:26-36`) | 1 | 1 | 0 | 0 | 0 |
| `contribution` | Список `\begin{enumerate}` (`main.tex:32-36`) | 3 | 3 | 0 | 0 | 0 |
| `background_concept` | Построчный аудит терминов (`main.tex:1-202`) | 1 | 1 | 0 | 0 | 0 |
| `task_statement` | Разделы 3–4 (`main.tex:55-79`) | 2 | 2 | 0 | 0 | 0 |
| `section_structure` | Все `\section` кроме Intro/Concl/Ref (разд. 2–7) | 6 | 6 | 0 | 0 | 0 |
| `conclusion` | `\section{Conclusion and Future Work}` (`main.tex:192-193`) | 1 | 1 | 0 | 0 | 0 |
| `figure` | Все `\includegraphics` (`fig1`–`fig4`) | 4 | 4 | 0 | 0 | 0 |
| `explanatory_diagram` | Обязательная проверка по разд. 6.2 `Narrative.md` | 1 | 1 | 0 | 0 | 0 |
| **Итого** | | **21** | **21** | **0** | **0** | **0** |

| `object_id` | Тип | Объект | Локатор (`main.tex`) | Статус | Вердикт | Замечания |
|---|---|---|---|---|---|---|
| `NAR-OBJ-0001` | `title` | Заголовок статьи | стр. 15 | `checked` | `no_issue_found` | — |
| `NAR-OBJ-0002` | `abstract` | Аннотация | стр. 22–24 | `checked` | `issue_found` | `NAR-F-0001`, `NAR-F-0002` |
| `NAR-OBJ-0003` | `introduction` | Логическая цепочка введения и сквозная арка | стр. 26–36 | `checked` | `issue_found` | `NAR-F-0006` |
| `NAR-OBJ-0004` | `contribution` | Вклад 1: Causal $2\times 2$ Disentanglement | стр. 33 | `checked` | `issue_found` | `NAR-F-0004` |
| `NAR-OBJ-0005` | `contribution` | Вклад 2: STR & Temporal Complementarity | стр. 34 | `checked` | `issue_found` | `NAR-F-0004`, `NAR-F-0005` |
| `NAR-OBJ-0006` | `contribution` | Вклад 3: Theoretical & Architectural Boundaries | стр. 35 | `checked` | `issue_found` | `NAR-F-0002`, `NAR-F-0004`, `NAR-F-0005` |
| `NAR-OBJ-0007` | `background_concept` | Минимальный фон и терминология | стр. 23–179 | `checked` | `issue_found` | `NAR-F-0005` |
| `NAR-OBJ-0008` | `task_statement` | Постановка задачи: Single-Probe $2\times 2$ | стр. 58, 63–71 | `checked` | `no_issue_found` | — |
| `NAR-OBJ-0009` | `task_statement` | Постановка задачи: Continual Training | стр. 59, 73–79, 145, 178 | `checked` | `issue_found` | `NAR-F-0005` |
| `NAR-OBJ-0010` | `section_structure` | Раздел 2: Related Work | стр. 38–53 | `checked` | `issue_found` | `NAR-F-0006` |
| `NAR-OBJ-0011` | `section_structure` | Раздел 3: Data and Research Materials | стр. 55–60 | `checked` | `issue_found` | `NAR-F-0002` |
| `NAR-OBJ-0012` | `section_structure` | Раздел 4: Methodology (3 подраздела) | стр. 62–94 | `checked` | `issue_found` | `NAR-F-0004`, `NAR-F-0005` |
| `NAR-OBJ-0013` | `section_structure` | Раздел 5: Results (3 подраздела) | стр. 95–179 | `checked` | `issue_found` | `NAR-F-0002`, `NAR-F-0004` |
| `NAR-OBJ-0014` | `section_structure` | Раздел 6: Discussion | стр. 181–187 | `checked` | `issue_found` | `NAR-F-0001`, `NAR-F-0006` |
| `NAR-OBJ-0015` | `section_structure` | Раздел 7: Limitations and Ethics | стр. 189–190 | `checked` | `issue_found` | `NAR-F-0002` |
| `NAR-OBJ-0016` | `conclusion` | Раздел 8: Conclusion and Future Work | стр. 192–193 | `checked` | `issue_found` | `NAR-F-0001` |
| `NAR-OBJ-0017` | `figure` | Fig. 1 в тексте (`fig4_topic1_factorial.pdf`) | стр. 131–135 | `checked` | `issue_found` | `NAR-F-0002`, `NAR-F-0005` |
| `NAR-OBJ-0018` | `figure` | Fig. 2 в тексте (`fig1_causality_controls.pdf`) | стр. 162–166 | `checked` | `issue_found` | `NAR-F-0002`, `NAR-F-0005` |
| `NAR-OBJ-0019` | `figure` | Fig. 3 в тексте (`fig2_temporal_complementarity.pdf`) | стр. 168–172 | `checked` | `issue_found` | `NAR-F-0002`, `NAR-F-0005` |
| `NAR-OBJ-0020` | `figure` | Fig. 4 в тексте (`fig3_cifar10_cnn.pdf`) | стр. 175–179 | `checked` | `issue_found` | `NAR-F-0002`, `NAR-F-0005` |
| `NAR-OBJ-0021` | `explanatory_diagram` | Обязательная поясняющая схема | весь текст (отсутствует) | `checked` | `issue_found` | `NAR-F-0003` |

---

## 4. Соответствие обязательным пунктам `Narrative.md`

| Пункт `Narrative.md` | Связанные `object_id` | Раздел данного отчёта |
|---|---|---|
| Разд. 2: Первичное понимание | `NAR-OBJ-0001`–`0021` | Раздел 2.1 |
| Разд. 2.1–2.2: Минимальный фон и постановка задачи | `NAR-OBJ-0007`, `0008`, `0009` | Раздел 5.2 |
| Разд. 3: Заголовок и аннотация | `NAR-OBJ-0001`, `0002` | Раздел 5.1 |
| Разд. 4: Введение, вклады и скобочные ссылки на разделы | `NAR-OBJ-0003`–`0006` | Разделы 5.1, 5.3 |
| Разд. 5: Карта обещаний и доказательств | `NAR-OBJ-0001`–`0006`, `0014`–`0016` | Раздел 5.1 |
| Разд. 6: Структура и вводные обзоры разделов с подразделами | `NAR-OBJ-0010`–`0016` | Раздел 5.3 |
| Разд. 6.1: Релевантность изображений | `NAR-OBJ-0017`–`0020` | Раздел 5.4 |
| Разд. 6.2: Обязательная поясняющая схема в основном тексте | `NAR-OBJ-0021` | Раздел 5.5 |

---

## 5. Обязательные детальные таблицы и анализы

### 5.1. Карта обещаний и доказательств (Promises and Evidence)

| Локация обещания | Точная формулировка (сокращённо) | Доказательство в статье и условия | Согласие со смежным доменом | Итог |
|---|---|---|---|---|
| Title (`main.tex:15`) | *Beyond the Spectrum: Disentangling Singular Orientations, Rescaling, and Spectral Transition Recruiting in Neural Plasticity* | Покрывает обе экспериментальные части (Table 1, Table 2). Не обещает универсальности. | Требует уточнения новизны (`Literature`). | `no_issue_found` (`NAR-OBJ-0001`). |
| Abstract (`main.tex:23`) | *360 probe runs (5 seeds, 19 interventions) ... 423 additional continual-learning runs (783 total runs)* | Sec. 4.1 (`line 64`): «15--19 intervention branches» (в Table 1 приведено 17 строк; 4 ветки rescaling неприменимы к Shallow LN). | Проверка точного числа прогонов — `Practice`/`Reproducibility`. | Незначительная неточность («19 interventions» для обеих архитектур); уточнить «up to 19». |
| Abstract (`main.tex:23`), Discussion (`main.tex:184`) | *pure Haar rotation `Rot-Both` (keeping the aged spectrum $\kappa=34.7$ untouched) recovers +64.9% (RL) and +22.3% (PMNIST), outperforming SingularClip (+17.7% / +1.8%) and full whitening (+45.7% / +20.0%)* | Table 1 (`lines 107–116`): числа совпадают. Условие: $\kappa=34.7$ относится только к Shallow RL (у Shallow PM $\kappa=7.7$); вращение меняет $f_\theta(x)$ (признано в Limitations `line 190`). | Сверка чисел с логами — `Practice`. | Подтверждено по Table 1, но уточнить $\kappa=34.7$ (RL) / $7.7$ (PM). |
| Abstract (`main.tex:23`), Discussion (`main.tex:185`), Concl. (`main.tex:193`) | *exact function-preserving layer rescaling (`Scale-Down` $c=0.25$, $\max|\Delta f|=0.0$, identical $\kappa=5073$) recovers +75.4% of online plasticity (+71.3% final test accuracy)* | Table 1 (`line 118`): на Deep PM `+75.4% (fin +71.3%)`, где разрыв Fresh$-$Aged = `5.20 pp`. На Deep RL восстановление = `0.0%`. `+71.3%` — это доля восстановления разрыва $R$, а **не** прирост точности на 71.3%. | Проверка метрики `fin +71.3%` — `Practice`. | **Дефект (`NAR-F-0001`)**: смешение единиц (recovery $R$ названо «final test accuracy»). |
| Abstract (`main.tex:23`), Intro (`main.tex:34`), Fig. 3 (`main.tex:171`) | *STR performs $+17.1$\,pp better in a 5-epoch transition window than continuously* | Table 2 (`line 149`): на Random-Label MNIST ($\alpha=1.0$) Last-5 = `0.513` vs `0.341` ($+17.2$\,pp по округлённым числам). Условие: только RL-MNIST. | Проверка некруглённых логов — `Practice`. | Подтверждено с оговоркой области (RL-MNIST, $\alpha=1.0$). |
| Abstract (`main.tex:23`), Table 2 (`main.tex:150–151`), Fig. 2 (`main.tex:165`) | *survives exact layer-wise update-norm matching (99--100%) while collapsing by 35--52\,pp under mode shuffling* | Table 2: `0.486` vs `0.133` ($-35.3$\,pp) при $\alpha=1$; `0.677` vs `0.154` ($-52.3$\,pp) при $\alpha=2$. В Fig. 2b `STR raw ($\alpha=1$)` = `0.48`, а в Table 2 — `0.513`. | Расхождение `0.48` vs `0.513` передано `Practice`. | Внутренне поддержано Table 2/Fig. 2b; требуется сверка `0.48` vs `0.513` в `Practice`. |
| Abstract (`main.tex:23`), Concl. (`main.tex:193`) | *combines with AdamO to improve Random-Label MNIST accuracy by $+6.4$ to $+38.4$\,pp (and $+18.0$\,pp when recovering already-dead checkpoints) with a task-agnostic auto-trigger* | Table 2 (`lines 153–157`): $+6.4$\,pp — это **Mean Acc** (3L ReLU: `0.910-0.846`; Last-5 только `+4.0 pp`), тогда как $+38.4$\,pp — это **Last-5 Acc** (Depth-4: `0.928-0.545`; Mean `+15.9 pp`). Auto-trigger проверен только на 1 строке (`+1.8 pp` Last-5 / `+5.3 pp` Mean). В Table 1 (`lines 124–125`) `+18.0` — это п.п. **восстановления $R$** (`57.7%-39.7%`, т.е. $\approx 10.1$\,pp точности) на `deep_rl`, тогда как на 3 остальных бенчмарках `STR+AdamO (probe only)` **хуже** `AdamO`. | Сверка с сырыми логами — `Practice`. | **Критическое искажение (`NAR-F-0001`)**. |
| Abstract (`main.tex:23`), Intro (`main.tex:35`), Limitations (`main.tex:190`) | *honest boundary conditions on 6-layer unnormalized ReLU MLPs and shallow CIFAR-10 CNNs* | Для CIFAR-10 CNN есть Fig. 4 (`fig3_cifar10_cnn.pdf`). Для **6-layer ReLU MLPs** в статье нет **ни одной** цифры, таблицы, рисунка или описания постановки. | Наличие логов — `Practice`/`Reproducibility`. | **Критическая неполнота (`NAR-F-0002`)**. |
| Intro (`main.tex:35`), Sec. 4.2 (`main.tex:81–88`) | *We state two local propositions (empirically verifying Proposition 1 on 92.7% of transition steps)* | Оба предложения сформулированы без доказательств; Prop. 1 — для SGD, тогда как все эксперименты на Adam. | Математическая корректность — `Theory`. | Передано `Theory`; в тексте нет мостика SGD $\to$ Adam. |
| Related Work (`main.tex:49`) | *orientation rotation recovers $3.7\times$ more plasticity on the same architecture* | Table 1: Shallow RL `64.9 / 17.7 = 3.67x` (на Shallow PM `22.3 / 1.8 = 12.4x`). | `Practice` / `Literature`. | Точно для RL-MNIST; желательно уточнить «on Random-Label MNIST». |

### 5.2. Минимально достаточный фон и постановка задачи

| Концепт / шаг | Первое использование | Предшествующее объяснение | Достаточность для целевого читателя |
|---|---|---|---|
| Loss of plasticity | Abstract (`line 23`), Intro (`line 27`) | Дано явное определение в обоих местах. | Достаточно. |
| SVD $W = U\Sigma V^\top$, $\kappa(W)$, $s_{\text{rms}}$ | Abstract (`line 23`), Intro (`line 29`), Sec. 4.1 (`line 67`) | SVD стандартно; $\kappa(W)$ и $s_{\text{rms}}$ не определены формулой. | Недостаточно для $\kappa(W), s_{\text{rms}}$ (передано также `Notation`). |
| Haar rotations (`Rot-Both/Left/Right`) | Abstract (`line 23`), Sec. 4.1 (`line 66`) | Формулы $Q_L W Q_R^\top$ даны в Sec. 4.1. | В целом достаточно; стоит пояснить «uniformly random orthogonal». |
| Function-preserving rescaling (`Scale-Down/Up`, `Random-D`, `Balance-D`) | Abstract (`line 23`), Sec. 4.1 (`line 69`) | `Scale-Down/Up` и `Random-D` заданы формулой; **`Balance-D` не определён вообще**; не упомянута положительная однородность ReLU. | Недостаточно для `Balance-D` (`NAR-F-0005`). |
| `AdamO` и параметр $\lambda$ | Abstract (`line 23`), Sec. 2 (`line 50`), Sec. 4.2 (`line 79`), Table 2 (`line 153`) | Упомянуто «decoupled orthogonal weight step ($\|W^\top W - I\|_F^2$)», но шаг обновления и смысл $\lambda$ не приведены. | Недостаточно, т.к. `Hybrid (STR+AdamO)` — центральный метод (`NAR-F-0005`). |
| `Muon` | Intro (`line 35`), Fig. 4 (`line 178`) | **Нигде не определён и не процитирован.** | Критический пробел фона (`NAR-F-0005`, передано `Literature`). |
| `H1 Coordinate Elem/Neuron`, `STR_NormMatched`, `STR_Shuffled_NM` | Intro (`line 34`), Table 2 (`lines 148–151`), Fig. 2b (`line 165`) | **Нигде не определены в Section 4 (Methodology).** | Недостаточно (`NAR-F-0005`). |
| `Auto-Trigger` | Abstract (`line 23`), Sec. 4.2 (`line 74`), Table 2 (`line 155`) | Упомянуто `probe loss > EMA + 2\sigma`, но не указаны probe-батч, decay EMA и длительность окна активации. | Недостаточно (`NAR-F-0005`, передано `Algorithms`/`Reproducibility`). |
| Внутренние коды `Topic 1`, `P0`, `H1`, `H2`, `H7`, `H9`, `H10`, `H11`, `Round 4`, `Rounds 1--3` | Intro, Sec. 3, Table 2, Fig. 1–3 | **Нигде не расшифрованы в тексте.** | Дезориентируют читателя (`NAR-F-0005`). |
| Постановка задачи (Single-Probe) | Sec. 3 (`line 58`), Sec. 4.1 (`lines 63–71`) | Чётко заданы чекпоинт, ветки, сброс Adam, порядок батчей, $A_{\text{online}}$ и $R_j$. | **Достаточно** (`NAR-OBJ-0008`). |
| Постановка задачи (Continual Training) | Sec. 3 (`line 59`), Table 2 (`line 145`), Fig. 4 (`line 178`) | Не определены `First-5`, `Last-5`, `Last-3`, `Dead ReLU`, train vs. test, перенос состояния оптимизатора и разница `Label-Shuffled` vs. `Random-Label` CIFAR-10. | Недостаточно (`NAR-OBJ-0009`, `NAR-F-0005`). |

### 5.3. Структура и навигация (Structure and Navigation)

**Разделы с подразделами (обязательный вводный обзор по разд. 6 `Narrative.md`):**

| Раздел | Подразделы | Есть ли вводный обзор до 1-го `\subsection`? | Соответствие и итог |
|---|---|---|---|
| Sec. 4: Methodology (`main.tex:62–94`) | 4.1 Single-Probe $2\times 2$; 4.2 STR & Theory; 4.3 Use of AI | **Нет** (`\subsection` сразу на строке 63) | **Нарушение (`NAR-F-0004`)**. |
| Sec. 5: Results (`main.tex:95–179`) | 5.1 Causal $2\times 2$; 5.2 Continual Training; 5.3 CIFAR-10 CNN | **Нет** (`\subsection` сразу на строке 97) + **0 слов текста** во всех трёх подразделах | **Нарушение (`NAR-F-0004`, `NAR-F-0002`)**. |
| Sec. 9: References and Reproducibility (`main.tex:195–200`) | `\subsection*{Reproducibility Materials}` после `\bibliography` | Не требуется для списка литературы | Допустимо. |

**Вклады во введении (обязательная скобочная ссылка по разд. 4 `Narrative.md`):**

| Вклад (`main.tex:33–35`) | Скобочная ссылка на раздел | Куда должна вести и соответствует ли адресату | Итог |
|---|---|---|---|
| 1. Causal $2\times 2$ Single-Probe Disentanglement (`line 33`) | **Отсутствует** (только `(Round 4, 360 runs, 5 seeds)`) | `(Sections 4.1 and 5.1)` — Sec. 5.1 содержит Table 1 и Fig. 1, но без текста. | **Нарушение (`NAR-F-0004`)**. |
| 2. STR & Temporal Complementarity (`line 34`) | **Отсутствует** (только `(Rounds 1--3, 423 runs, 3 seeds)`) | `(Sections 4.2 and 5.2)` — контроли H1/NM/Shuf отсутствуют в Sec. 4.2. | **Нарушение (`NAR-F-0004`, `NAR-F-0005`)**. |
| 3. Theoretical & Architectural Boundaries (`line 35`) | **Отсутствует** | `(Sections 4.2, 5.3, and 7)` — данные по 6-layer MLP отсутствуют полностью. | **Нарушение (`NAR-F-0004`, `NAR-F-0002`)**. |

### 5.4. Функция изображений (Image Function)

| Рисунок в тексте (файл) | Поддерживаемая идея / результат | Связь с текстом и подписью | Ясность назначения и пределы интерпретации |
|---|---|---|---|
| Fig. 1 (`fig4_topic1_factorial.pdf`, `main.tex:131–135`) | (a) Преимущество ориентации (`Rot-Both`) над спектром (`Clip-NM`, `White`) на Shallow LN; (b) эффект `Scale-Down` и `STR+AdamO` на Deep ReLU. | **Не упоминается в основном тексте** (передано `Editorial`). Подпись информативна, но содержит неопределённый код `Topic 1`. | Назначение понятно; нет доверительных интервалов (есть в Table 1); визуальное наложение `+65%` на легенду (передано `Editorial`). |
| Fig. 2 (`fig1_causality_controls.pdf`, `main.tex:162–166`) | (a) Монотонная зависимость от знака $\alpha$; (b) сохранение эффекта STR при norm-matching и обвал при перемешивании мод. | **Не упоминается в тексте.** Подпись понятна, но заголовки панелей содержат коды `H9` и `P0`. | Хорошо подтверждает причинность STR на RL-MNIST; значение `0.48` для `STR raw (a=1)` расходится с `0.513` в Table 2 (передано `Practice`). |
| Fig. 3 (`fig2_temporal_complementarity.pdf`, `main.tex:168–172`) | (a) Противоположная временная зависимость STR и AdamO; (b) синергия Hybrid на разных $\lambda$, GELU, Depth-4 + auto-trigger ($\star$). | **Не упоминается в тексте.** Заголовки содержат коды `H2, H7, H10, H11`. | Наглядно показывает комплементарность; значение `0.79` для AdamO в (a) расходится с `0.845` в Table 2 (передано `Practice`). |
| Fig. 4 (`fig3_cifar10_cnn.pdf`, `main.tex:175–179`) | Границы внешней валидности на CIFAR-10 CNN: (a) Label-Shuffled (обобщение), (b) Random-Label (стресс-тест, высокая дисперсия). | **Не упоминается в тексте.** В подписи упомянут неопределённый `Muon` и разница `-6.1 pp` вместо `-5.4 pp` (`0.672-0.726`, передано `Practice`). | Честно показывает границы применимости и разброс сидов. |

### 5.5. Обязательная поясняющая схема (Explanatory Diagram, разд. 6.2 `Narrative.md`)

| Наличие в основном тексте | Локация | Что поясняет | Достаточность объектов и связей | Итог |
|---|---|---|---|---|
| **Отсутствует** | Не представлена в `main.tex:1–202` (приложений нет) | Все 4 рисунка — графики экспериментальных метрик. | Недостаточно: читатель не видит визуально ни таксономию $2\times 2$ вмешательств (ориентация / спектр / rescaling), ни временную схему цикла `Hybrid (STR + AdamO)`. | **Нарушение (`NAR-F-0003`)**. |

---

## 6. Таблица замечаний, краткие карточки и полные обоснования

| Локальный ID | Заголовок | Статус | Серьёзность | Уверенность | Цвет | Объекты |
|---|---|---|---|---|---|---|
| `NAR-F-0001` | Смешение метрик/единиц и выборочное цитирование выигрыша Hybrid и Scale-Down в Abstract/Conclusion | `open` | `critical` | `confirmed` | 🔴 CRITICAL | `NAR-OBJ-0002`, `0014`, `0016` |
| `NAR-F-0002` | Отсутствие связного текста в разделе Results и пропуск обещанных экспериментов (6-layer MLP, continual PMNIST/Cyclic) | `open` | `critical` | `confirmed` | 🔴 CRITICAL | `NAR-OBJ-0002`, `0006`, `0011`, `0013`, `0015`, `0017`–`0020` |
| `NAR-F-0003` | Отсутствие обязательной поясняющей схемы в основном тексте | `open` | `noncritical` | `confirmed` | 🟡 NONCRITICAL | `NAR-OBJ-0021` |
| `NAR-F-0004` | Отсутствие вводных обзоров в разделах 4–5 и скобочных ссылок на разделы у всех трёх вкладов | `open` | `noncritical` | `confirmed` | 🟡 NONCRITICAL | `NAR-OBJ-0004`–`0006`, `0012`, `0013` |
| `NAR-F-0005` | Недостаточный фон: нерасшифрованные внутренние коды (`Topic 1`, `P0`, `H1–H11`) и неопределённые методы/контроли (`Muon`, `Balance-D`, `NM/Shuf`, `AdamO`) | `open` | `noncritical` | `confirmed` | 🟡 NONCRITICAL | `NAR-OBJ-0005`–`0007`, `0009`, `0012`, `0017`–`0020` |
| `NAR-F-0006` | Нераскрытое нарративное противоречие между Round 4 (провал probe-only STR на 4/4) и Rounds 1–3, отсутствие пояснения $R>100\%$ и текста в Related Work | `open` | `noncritical` | `confirmed` | 🟡 NONCRITICAL | `NAR-OBJ-0003`, `0010`, `0014` |

---

### `NAR-F-0001` — Смешение метрик/единиц и выборочное цитирование выигрыша Hybrid и Scale-Down в Abstract/Conclusion | 🔴 CRITICAL (critical)

- **Где:** `SAPFIR_Paper_Overleaf/main.tex`, Abstract (стр. 23), Discussion (стр. 185), Conclusion (стр. 193); сверка с Table 1 (стр. 118, 124–125) и Table 2 (стр. 153–157).
- **Проблема:** Заглавные количественные утверждения в Abstract и Conclusion искажают масштаб и область применимости главных результатов:
  1. Диапазон `+6.4 to +38.4 pp` смешивает разные метрики: `+6.4 pp` — это прирост **Mean Acc** на 3-слойном ReLU (`0.910 - 0.846`, тогда как по Last-5 прирост лишь `+4.0 pp`: `0.885 - 0.845`), а `+38.4 pp` — это прирост **Last-5 Acc** на Depth-4 MLP (`0.928 - 0.545 = +38.3 pp`, тогда как по Mean Acc `+15.9 pp`). Фраза `by +6.4 to +38.4 pp ... with a task-agnostic auto-trigger` создаёт впечатление, что весь диапазон получен с auto-trigger, хотя auto-trigger показан лишь в одной строке Table 2 (`+1.8 pp` Last-5 / `+5.3 pp` Mean).
  2. Прирост `+18.0 pp when recovering already-dead checkpoints` (Abstract, Conclusion) — это разница в **нормированной доле восстановления $R$** (`+57.7%` vs `+39.7%` в Table 1 на `deep_rl`), а не в п.п. точности (при разрыве `55.99 pp` это $\approx 10.1$\,pp онлайн-точности). Аналогично `+71.3% final test accuracy` для `Scale-Down` (Abstract стр. 23, Discussion стр. 185) — это `+71.3%` восстановления разрыва (5.20 pp), а не прирост точности на 71.3%.
  3. В Table 1 (`lines 124–125`) `STR+AdamO (probe only)` **уступает** `AdamO (probe only)` на 3 из 4 single-probe бенчмарков (`-8.0%` vs `+2.6%`, `+0.4%` vs `+12.0%`, `-14.0%` vs `+19.8%`), однако Abstract и Conclusion цитируют только единственную выигрышную ячейку (`deep_rl`).
- **Доказательства и влияние:** Прямая арифметическая сверка `main.tex:23, 185, 193` с `Table 1` (`main.tex:118, 124–125`) и `Table 2` (`main.tex:153–157`). Искажаются центральные эмпирические выводы в самых читаемых разделах статьи (`critical`).
- **Предлагаемое исправление (готовая формулировка на английском):**
  - В Abstract (`main.tex:23`) заменить фрагмент по `Scale-Down`:
    > `recovers \textbf{+75.4\%} of lost online plasticity (+71.3\% recovery of the final test accuracy gap, with 0.0\% effect on dead-ReLU Random-Label MNIST)`
  - В Abstract (`main.tex:23`) и Conclusion (`main.tex:193`) заменить фрагмент по `Hybrid`:
    > `and combines with AdamO on continual Random-Label MNIST to improve Last-5 accuracy by $+4.0$\,pp (3-layer ReLU, $+6.4$\,pp mean), $+5.2$\,pp (GELU), and $+38.3$\,pp (Depth-4 MLP), while a task-agnostic auto-trigger retains $+1.8$\,pp Last-5 ($+5.3$\,pp mean) on 3-layer ReLU; on already-collapsed single-probe \texttt{deep\_rl} checkpoints, \texttt{STR+AdamO} raises online plasticity recovery $R$ by $+18.0$\,pp over \texttt{AdamO} ($+57.7\%$ vs.\ $+39.7\%$, $\approx +10.1$\,pp online accuracy), though it does not improve single-probe recovery on the other three setups.`
- **Критерий закрытия:** В Abstract, Discussion и Conclusion все диапазоны приведены по единой метрике, единицы recovery $R$ явно отделены от п.п. точности, область действия auto-trigger и отрицательные ячейки `STR+AdamO (probe only)` отражены честно.

---

### `NAR-F-0002` — Отсутствие связного текста в разделе Results и пропуск обещанных экспериментов | 🔴 CRITICAL (critical)

- **Где:** `SAPFIR_Paper_Overleaf/main.tex`, Section 5 (стр. 95–179), Abstract (стр. 23), Intro (стр. 35), Section 3 (стр. 59), Limitations (стр. 190).
- **Проблема:**
  1. Весь раздел 5 (`Results`, подразделы 5.1, 5.2, 5.3) содержит **ноль предложений основного текста**: под заголовками размещены только Table 1, Table 2 и 4 рисунка без какого-либо текстового анализа и без единой ссылки на таблицы или рисунки в теле статьи (техническое отсутствие ссылок передано также в `Editorial`).
  2. Эксперименты, заявленные как часть работы, полностью отсутствуют в результатах: (а) **6-layer unnormalized ReLU MLPs** упомянуты как «honest boundary conditions» в Abstract (стр. 23), Intro (стр. 35) и Limitations (стр. 190), но в статье нет ни описания этой архитектуры, ни единого числа/графика; (б) **Permuted MNIST (50×8)** и **Cyclic Permuted MNIST (10×5)** заявлены в Section 3 (стр. 59) как бенчмарки continual training, но в Section 5 нет их результатов (а Cyclic Permuted MNIST вообще больше не упоминается в тексте).
- **Доказательства и влияние:** Построчная проверка `main.tex:95–179` и поиск по всему файлу. Отсутствие текстового анализа результатов и исчезновение обещанных экспериментов подрывает полноту и проверяемость заявленных вкладов (`critical`).
- **Предлагаемое исправление:**
  1. Добавить в каждый подраздел 5.1–5.3 по 1–2 лаконичных абзаца анализа с явными ссылками (`Table~\ref{...}`, `Figure~\ref{...}`), описывающих ключевые сравнения, доверительные интервалы и отрицательные результаты.
  2. Либо добавить компактную таблицу/строки с результатами для 6-layer ReLU MLP, continual Permuted MNIST и Cyclic Permuted MNIST (в Section 5 или приложении), либо удалить неподтверждённые упоминания этих бенчмарков из Abstract, Intro, Section 3 и Limitations.
- **Критерий закрытия:** Каждый подраздел Section 5 содержит связный текст с явными ссылками на все таблицы и рисунки; каждый упомянутый в Abstract/Intro/Data эксперимент имеет подтверждённые результаты в тексте/приложении или удалён из обещаний.

---

### `NAR-F-0003` — Отсутствие обязательной поясняющей схемы в основном тексте | 🟡 NONCRITICAL (noncritical)

- **Где:** `SAPFIR_Paper_Overleaf/main.tex` (весь основной текст, стр. 1–202).
- **Проблема:** В основном тексте нет ни одной содержательной поясняющей схемы (обязательное требование разд. 6.2 `Narrative.md`): все четыре рисунка (`fig1`–`fig4`) являются графиками метрик. Из-за этого читателю трудно визуально сопоставить $2\times 2$ протокол вмешательств на замороженном чекпоинте с временным циклом `Hybrid (STR + AdamO)`.
- **Доказательства и влияние:** Визуальная инспекция `fig1_causality_controls.pdf`–`fig4_topic1_factorial.pdf`. Затрудняет быстрое понимание архитектуры исследования, но не опровергает сами результаты (`noncritical`).
- **Предлагаемое исправление:** Разместить в Section 4 (Methodology) двухпанельную схему: (a) **Single-Probe $2\times 2$ Disentanglement** — замороженный состаренный чекпоинт $W=U\Sigma V^\top$ $\to$ 4 ветки вмешательств (`Rot-*` при фиксированном $\Sigma$, `Clip-NM`/`White` при фиксированных $U,V$, $2\times 2$ комбинации, и `Scale-Down/D` при $\Delta f=0$) $\to$ общая проверочная задача $T+1$ со сброшенным Adam; (b) **Hybrid STR + AdamO Continual Loop** — шкала эпох задачи, где STR предобуславливает градиент в сингулярном базисе только в окне перехода ($K$ эпох или при $\text{loss}>\text{EMA}+2\sigma$), а AdamO действует непрерывно на каждом шаге.
- **Критерий закрытия:** В основном тексте присутствует поясняющая схема, связанная с текстом и покрывающая обе части методологии.

---

### `NAR-F-0004` — Отсутствие вводных обзоров в разделах 4–5 и скобочных ссылок на разделы у вкладов | 🟡 NONCRITICAL (noncritical)

- **Где:** `SAPFIR_Paper_Overleaf/main.tex`, Intro (стр. 32–36), Section 4 (стр. 62–63), Section 5 (стр. 95–97).
- **Проблема:**
  1. Ни один из трёх пунктов списка вкладов (`lines 33–35`) не имеет обязательной скобочной ссылки на раздел (`(Section ...)`), вместо этого указаны внутренние метки `Round 4` и `Rounds 1--3`.
  2. Раздел 4 (`Methodology`, 3 подраздела) и Раздел 5 (`Results`, 3 подраздела) не имеют обязательного вводного обзора до первого `\subsection`.
- **Доказательства и влияние:** Прямая проверка `main.tex:32–36, 62–63, 95–97` против требований разделов 4 и 6 `Narrative.md`. Ухудшает навигацию по плотному тексту (`noncritical`).
- **Предлагаемое исправление (готовые формулировки на английском):**
  - В списке вкладов добавить скобочные ссылки: `... (Sections~4.1 and~5.1):`, `... (Sections~4.2 and~5.2):`, `... (Sections~4.2, 5.3, and~7):`.
  - В начало Section 4 (перед `\subsection` на стр. 63) добавить:
    > `This section details our two experimental protocols and theoretical analysis: Section~4.1 defines the single-probe $2\times 2$ factorial disentanglement and function-preserving rescaling branches, Section~4.2 introduces Spectral Transition Recruiting (STR), Hybrid STR+AdamO, and two local propositions, and Section~4.3 documents compute and AI-tool usage.`
  - В начало Section 5 (перед `\subsection` на стр. 97) добавить:
    > `We present our empirical findings in three parts: Section~5.1 reports the single-probe $2\times 2$ disentanglement and rescaling results, Section~5.2 evaluates continual-training STR causality controls, temporal complementarity, and Hybrid synergy on MNIST, and Section~5.3 tests external validity on a CIFAR-10 CNN.`
- **Критерий закрытия:** Каждый вклад снабжён точной скобочной ссылкой на раздел, а разделы 4 и 5 начинаются с краткого обзора своих подразделов.

---

### `NAR-F-0005` — Недостаточный фон: нерасшифрованные внутренние коды и неопределённые методы/контроли | 🟡 NONCRITICAL (noncritical)

- **Где:** `SAPFIR_Paper_Overleaf/main.tex`, стр. 34–35, 59, 69, 74–79, 121, 134, 142–155, 165, 171, 178; рисунки `fig1`–`fig4`.
- **Проблема:** В тексте, таблицах и заголовках графиков используются:
  1. Нерасшифрованные внутренние рабочие коды: `Topic 1`, `P0`, `H1`, `H2`, `H7`, `H9`, `H10`, `H11`, `Round 4`, `Rounds 1--3`.
  2. Неопределённые перед использованием методы, контроли и метрики: `Muon` (упомянут во введении и Fig. 4 без описания и ссылки), `Balance-D` (назван в стр. 69 и Table 1 без определения), `H1 Coordinate Elem/Neuron` (Table 2), `STR_NormMatched` и `STR_Shuffled_NM` (Table 2, Fig. 2b — не определены в Section 4), правило обновления `AdamO` и смысл $\lambda$, детали `Auto-Trigger` (probe-батч, EMA decay, длительность), определение `Dead ReLU` и протокол continual evaluation (`First-5`/`Last-5`/`Last-3`, train vs. test, отличие `Label-Shuffled` от `Random-Label` CIFAR-10).
- **Доказательства и влияние:** Аудит всех понятий в таблице 5.2. Целевой читатель, не знакомый с внутренними скриптами авторов, не может однозначно понять сравниваемые контроли (`noncritical`; полнота алгоритмов и воспроизводимости также проверяется `Algorithms`/`Reproducibility`).
- **Предлагаемое исправление:** Удалить все внутренние коды (`Topic 1`, `P0`, `H1–H11`, `Round 1–4`) из заголовков, таблиц и графиков; добавить в Section 4.1–4.2 краткие определения `Balance-D`, `Coordinate`, `STR_NormMatched`, `STR_Shuffled_NM`, `AdamO` (с ролью $\lambda$), `Muon` (с цитированием) и метрик continual learning (`First-5`, `Last-5`, `Last-3`, `Dead ReLU`, train vs. test).
- **Критерий закрытия:** В тексте и на графиках отсутствуют нерасшифрованные внутренние коды, а все фигурирующие в таблицах/графиках методы, контроли и метрики кратко определены до первого использования.

---

### `NAR-F-0006` — Нераскрытое нарративное противоречие между Round 4 и Rounds 1–3, $R>100\%$ и отсутствие текста в Related Work | 🟡 NONCRITICAL (noncritical)

- **Где:** `SAPFIR_Paper_Overleaf/main.tex`, Intro (стр. 29–35), Section 2 (стр. 38–53), Table 1 (стр. 110, 114–116, 123–125), Discussion (стр. 181–187).
- **Проблема:**
  1. Главный тезис первой части (Round 4) — спектр $\Sigma$ не является главной причиной потери пластичности, а одиночный `STR (probe only)` даёт **отрицательное или нулевое** восстановление на всех 4 бенчмарках (`-9.8%`, `-12.8%`, `0.0%`, `-37.2%`), причём `STR+AdamO (probe only)` хуже `AdamO` на 3 из 4 бенчмарков. При этом вторая часть (Rounds 1–3) продвигает чисто спектральный предобуславливатель STR. Пункт 3 Discussion (`line 186`) объясняет только `0.0%` на `deep_rl` (мёртвые ReLU), но не объясняет, почему STR *ухудшает* адаптацию на `shallow_rl`, `shallow_pm` и `deep_pm`, где нейроны не мертвы, и как эти две части складываются в единую теорию.
  2. В Table 1 восстановление $R_j$ превышает 100% (`+116.8%`, `+126.5%`, `+103.6%`), т.е. модифицированные «старые» сети обгоняют свежую инициализацию `Fresh`, но это нетривиальное явление нигде не объясняется.
  3. Section 2 (`Related Work`) состоит исключительно из таблицы без вводного/обобщающего текста, связывающего литературу с двучастной постановкой статьи.
- **Доказательства и влияние:** Сопоставление Intro, Table 1 и Discussion (`main.tex:29–35, 38–53, 110–125, 181–187`). Ослабляет целостность научной истории (`noncritical`).
- **Предлагаемое исправление:** Добавить в Discussion (или Section 5.1) явное объяснение: (а) почему probe-only STR деградирует при уже умеренном $\kappa$ или без непрерывной ортогонализации (`shallow_rl/pm`, `deep_pm`) — и почему его роль ограничена окном перехода в связке с AdamO; (б) почему $R_j>100\%$ на `deep_rl`/`deep_pm` (например, масштаб весов или предобученные признаки превосходят стандартную инициализацию); (в) добавить 2–3 предложения вводного текста перед таблицей в Section 2.
- **Критерий закрытия:** Напряжение между отрицательными single-probe результатами STR и положительными continual результатами явно объяснено, феномен $R_j>100\%$ прокомментирован, Section 2 содержит вводный абзац.

---

## 7. Проверка прошлых замечаний

Неприменимо: режим аудита `initial` (предыдущих аудитов ToughAIPaperReviewer для данной статьи нет).

---

## 8. Неподтверждённые вопросы, ограничения и неприменимые пункты

- **Неподтверждённые вопросы:** Внутри домена `Narrative` все 21 объект проверены полностью (`checked: 21`). Истинность исходных чисел в сырых GPU-логах и математическая корректность предложений 1–2 зависят от смежных доменов (`Practice`, `Theory`, `Reproducibility`) и перечислены в разделе 9.
- **Ограничения проверки:** Работа велась по исходникам `main.tex` и PDF-рисункам `fig1`–`fig4` без сборки общего PDF статьи (визуальная вёрстка финального PDF — зона `Editorial`).
- **Неприменимые пункты:** Проверка приложений неприменима, поскольку у статьи отсутствуют приложения (`\appendix` отсутствует).

---

## 9. Междоменные вопросы и передачи (Cross-Domain Handoffs)

1. **`Practice` (`EXP`):**
   - Расхождение между Table 2 (`main.tex:149`: `STR (alpha=1.0, first 5 ep.)` Last-5 = `0.513`) и `fig1_causality_controls.pdf` panel (b) (`STR raw (alpha=1)` = `0.48`).
   - Расхождение между Table 2 (`main.tex:153`: `AdamO (lambda=0.01, all ep.)` Last-5 = `0.845`) и `fig2_temporal_complementarity.pdf` panel (a) (`AdamO (lambda=0.01)` All 35 ep. = `0.79`).
   - Арифметическая неточность в подписи `fig3_cifar10_cnn.pdf` (`main.tex:178`): `Muon degrades by -6.1 pp (0.672)` при Adam `0.726`, хотя `0.672 - 0.726 = -0.054` (`-5.4 pp`).
   - Подтвердить по сырым логам, что `fin +71.3%` в Table 1 (`Scale-Down`, `deep_pm`) — это нормированное восстановление $R$, а не п.п. точности, и проверить наличие/отсутствие логов для 6-layer ReLU MLP и continual Permuted/Cyclic MNIST.
2. **`Theory` (`TH`):**
   - Propositions 1–2 (`main.tex:81–88`) даны без доказательств, а Proposition 1 сформулировано для SGD при экспериментах исключительно на Adam.
3. **`Algorithms` (`ALG`) & `Reproducibility` (`REP`):**
   - В Section 4 отсутствуют спецификации `Balance-D`, `H1 Coordinate Elem/Neuron`, `STR_NormMatched`, `STR_Shuffled_NM`, гиперпараметров `Auto-Trigger`, шага `AdamO` и `Muon`.
4. **`Literature` (`LIT`):**
   - `Muon` используется в Intro (`line 35`) и Fig. 4 (`line 178`), но отсутствует в `references.bib` и не цитируется; проверить также литературу по function-preserving rescaling (Path-SGD и др.).
5. **`Notation` (`NOT`):**
   - Символы $\kappa(W)$ и $s_{\text{rms}}$ не определены формулами; отсутствуют обязательные метки `(ours)` в Tables 1–2 и Figures 1–4.
6. **`Editorial` (`ED`):**
   - **КРИТИЧЕСКАЯ УТЕЧКА АНОНИМНОСТИ:** `main.tex:16–17` (`SAPFIR Research Team`, `SAPFIR AI Intensive`) и `main.tex:200` (`https://github.com/keeendaaa/saphir-intensive-neural-plasticity`) раскрывают личность/команду авторов в черновике для double-blind рецензирования.
   - Ни одна таблица (Tables 1–2) и ни один рисунок (Figures 1–4) не имеют явной ссылки в основном тексте.
   - Неэкранированный символ `&` в `main.tex:35` (`\textbf{Theoretical & Architectural Boundaries:}`).
   - Визуальное наложение подписи `+65%` на рамку легенды в `fig4_topic1_factorial.pdf` panel (a).

---

## 10. Ссылки на рабочие материалы и история приёмки

- **Реестр объектов (JSON):** [`work/Narrative/objects.json`](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Narrative/objects.json)
- **История доработок при приёмке:** Первичная сдача (`initial`), доработок пока не запрашивалось.
