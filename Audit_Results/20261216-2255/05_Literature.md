# Доменный отчёт: Literature (Литература, новизна и значимость)

## 1. Метаданные и границы проверки

- **Домен:** `Literature` (Литература, новизна и значимость)
- **Зафиксированная версия статьи:** *Beyond the Spectrum: Disentangling Singular Orientations, Rescaling, and Spectral Transition Recruiting in Neural Plasticity* (`SAPFIR_Paper_Overleaf/main.tex`, `SAPFIR_Paper_Overleaf/references.bib`), Git commit `02b48dd679dbe7d27a6a7633334e4137e34f1668`
- **Источник инструкций:** `/Users/kenda/Library/Application Support/orca/agy-sessions/3d6df73933e9b6b2e875cda9a438af79/brain/b628fb99-2272-46ad-ab0e-b0d75dc75434/scratch/ToughAIPaperReviewer` (`agents/Literature.md`, `rules/Common.md`, `rules/ReportFormat.md`)
- **Идентификатор субагента:** `56434b96-957a-430d-b7db-80eef06a6720`
- **Режим аудита:** `initial` (`is_new_this_run: false`, зелёных карточек нет)
- **Дата отсечения литературы:** `2026-12-16`
- **Режим материалов и границы:** Исходники LaTeX (`main.tex`, `references.bib`) + внешний веб-поиск (`search_web`) по первичным источникам (arXiv, NeurIPS, ICML, ICLR, Nature, PMLR, OpenReview). Прямая скачка и постраничное чтение полных PDF внешних статей не выполнялись (ограничение явно зафиксировано в Разделе 8).

---

## 2. Краткое заключение и прямой ответ о вкладе

### Что работа добавляет по сравнению с предшественниками, зачем это нужно и где это прямо объяснено

Задача исследования — причинно разделить факторы потери пластичности в непрерывном обучении (спектр сингулярных значений $\Sigma$ vs. ориентация сингулярных векторов $(U, V)$ vs. сохраняющее функцию перемасштабирование слоёв) и определить оптимальный временной режим спектральных вмешательств — **остаётся научно актуальной на дату отсечения `2026-12-16`**. Ближайшие работы 2025–2026 гг. (Lewandowski et al., ICLR 2025; Rosseau et al., ICML 2026 / `arXiv:2606.09762`; Kastner et al., CoLLAs / `arXiv:2608.18319`) фокусируются на непрерывной или периодической регуляризации спектра/изометрии весов, но не проводят ортогонального $2\times 2$ факторного разделения спектра и ориентаций при фиксированном $\Sigma$ и не исследуют локализованное по времени предобусловливание градиентов в сингулярном базисе весов.

- **Что реально ново и полезно:**
  1. **Факторный протокол $2\times 2$ (Round 4)** разделяет чистые вращения Хаара (при фиксированном $\Sigma$), чистую коррекцию спектра (при фиксированных $U,V$) и точное сохраняющее функцию перемасштабирование ($\max|\Delta f|\le 5\times 10^{-6}$, неизменный $\kappa(W)$), показывая, что спектр $\Sigma$ сам по себе не исчерпывает причины потери пластичности.
  2. **Spectral Transition Recruiting (STR)** и обнаружение **противоположной временной зависимости** STR (окно переходов лучше непрерывного режима на $+17.1$ п.п.) и AdamO (требует непрерывного применения), с синергией Hybrid (STR + AdamO) в непрерывном обучении и восстановлении «мёртвых» чекпоинтов.
- **Где авторы прямо объясняют отличие и пользу:** Частично в Abstract (L23), Introduction (L27–36), таблице Related Work (L40–53) и Discussion (L181–187). Различие с нейронными сбросами (CBP, ReDo, ReGraMa) и непрерывными регуляризаторами весов (AdamO, Lewandowski et al., NaP) сформулировано ясно.
- **Главные выявленные проблемы (1 критическая, 3 некритические):**
  - **Критическая (`LIT-F-0002`):** В Abstract (L23), Related Work (L49), Discussion (L184) и Conclusion (L193) одношаговое norm-matched обрезание `Clip-NM` ($\sigma_k \in [0.5 s_{\text{rms}}, 2 s_{\text{rms}}]$ с сохранением раздутой нормы $\|W\|_F$, применённое один раз на пробе $T+1$) отождествляется с методом **`SingularClip`** (Kastner et al., 2026, `arXiv:2608.18319`), хотя в первоисточнике SingularClip — это *периодическая* процедура в ходе непрерывного обучения, обрезающая $\sigma_i \in [1/c, c]$ (фробениусова проекция, контролирующая также норму). Это существенно искажает ключевое сравнительное утверждение статьи («rotation beats SingularClip by $3.7\times$»).
  - **Некритические:** (1) неверный заголовок и усечённый список авторов (`Kastner, et al.`) для `kastner2026singularclip` в `references.bib` (`LIT-F-0001`); (2) отсутствие цитирования, записи в `.bib` и дифференциации для используемого бейзлайна `Muon`, а также нецитированные в тексте записи `kingma2015adam` и `loshchilov2019adamw` (`LIT-F-0003`); (3) неполное сопоставление вкладов с ближайшими предшественниками — отсутствие Dinh et al. (2017) и связи с NaP для результата `Scale-Down`, отсутствие Ash & Adams (2020) / Lyle et al. (2023) для переходного режима STR, и отсутствие объяснения новизны Propositions 1–2 относительно существующей теории (`LIT-F-0004`).
- **Положительные выводы (в пределах проверенного):** Все 11 записей в `references.bib` соответствуют реально существующим публикациям (включая препринты 2026 года `arXiv:2608.18319` и `arXiv:2606.09762`); 10 из 11 записей имеют полностью корректные метаданные; 13 из 14 содержательных вхождений `\cite` корректно передают суть первоисточников.

---

## 3. Реестр объектов и сводка покрытия

Инвентаризация выполнена автоматически регулярным выражением по `SAPFIR_Paper_Overleaf/main.tex` и `SAPFIR_Paper_Overleaf/references.bib` с последующей ручной сверкой каждого абзаца, таблицы и подписи рисунка. Расхождений между автоматическим извлечением и документом не обнаружено (`inventory_complete: true`). Машиночитаемый реестр: `work/Literature/objects.json`.

| Тип объекта | Ожидалось | Зарегистрировано ($N$) | `checked` | `partial` | `not_checked` | `not_applicable` | Осталось | Находки (`issue_found`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bib_entry` (цитируемые) | 8 | 8 | 8 | 0 | 0 | 0 | 0 | 1 (`LIT-OBJ-0001`) |
| `unused_bib_entry` (нецитируемые в `.bib`) | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 2 (`LIT-OBJ-0009`, `0010`) |
| `citation_occurrence` (пары `\cite` — источник) | 14 | 14 | 14 | 0 | 0 | 0 | 0 | 1 (`LIT-OBJ-0023`) |
| `missing_citation` (упомянутый бейзлайн без `\cite`) | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 (`LIT-OBJ-0026`) |
| `contribution_claim` (главные вклады) | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 3 (`LIT-OBJ-0027..0029`) |
| **Итого** | **29** | **29** | **29** | **0** | **0** | **0** | **0** | **8 объектов -> 4 локальные находки** |

---

## 4. Сопоставление обязательных пунктов инструкции `agents/Literature.md`

| Пункт инструкции `agents/Literature.md` | Связанные `object_id` | Раздел анализа в отчёте | Статус |
|---|---|---|---|
| §2 Инвентаризация записей, вхождений, вкладов и карты ближайших работ | `LIT-OBJ-0001..0029` | Разделы 3, 5.1–5.4 | Выполнено |
| §3 Проверка существования и метаданных **каждой** записи (включая неиспользуемые `.bib`) | `LIT-OBJ-0001..0011` | Раздел 5.1 (Таблица 1) | Выполнено |
| §4 Содержательная проверка каждой пары «вхождение — источник» в контексте | `LIT-OBJ-0012..0025` | Раздел 5.2 (Таблица 2) | Выполнено |
| §5, §5.1–5.3 Сравнение новизны и прямой ответ «что ново и полезно» для каждого вклада | `LIT-OBJ-0026..0029` | Раздел 2, Раздел 5.3 (Таблица 3) | Выполнено |
| §6 Временной контекст (отсечение `2026-12-16`) и список кандидатов-бейзлайнов для Practice | `LIT-OBJ-0026..0028` | Раздел 5.4 (Таблица 4), Раздел 9 | Выполнено |
| §7.1–7.2 Актуальность задачи и аргументированная оценка значимости вклада | `LIT-OBJ-0027..0029` | Разделы 2, 5.3, 5.4 | Выполнено |

---

## 5. Обязательные детальные таблицы и анализ

### 5.1. Таблица 1: Библиография (`references.bib`, все 11 записей)

*Дата проверки всех источников через `search_web`: `2026-12-16`.*

| `object_id` | Ключ и позиция в `references.bib` | Статус в `main.tex` | Проверенные метаданные первоисточника | Первоисточник / версия | Итог по полям |
|---|---|---|---|---|---|
| `LIT-OBJ-0001` | `kastner2026singularclip` (L1–L7) | Цитируется (L27, L49, L71) | **Название:** *SingularClip: Preventing Spectral Collapse to Maintain Plasticity in Continual and Reinforcement Learning*. **Авторы:** Tyler Kastner, Nimrod De La Vega, Amir-massoud Farahmand. **Год/площадка:** Aug 18, 2026, CoLLAs / `arXiv:2608.18319`. | `https://arxiv.org/abs/2608.18319` | **ОШИБКА (`LIT-F-0001`):** неверный заголовок (*«Preserving Plasticity in Continual Learning via Singular Value Clipping»*) и обрезанный список авторов (*«Kastner, et al.»*). ID и год верны. |
| `LIT-OBJ-0002` | `rosseau2026adamo` (L9–L15) | Цитируется (L27, L50) | *Preserving Plasticity in Continual Learning via Dynamical Isometry*; Andries Rosseau, Robert Müller, Ann Nowé; June 2026, `arXiv:2606.09762`, принято на **ICML 2026**. | `https://arxiv.org/abs/2606.09762` / OpenReview ICML 2026 | Все поля верны (опционально: обновить площадку с arXiv на ICML 2026). |
| `LIT-OBJ-0003` | `liu2025grama` (L17–L25) | Цитируется (L27, L46) | *Measure Gradients, Not Activations! Enhancing Neuronal Activity in Deep Reinforcement Learning*; Jiashun Liu, Zihao Wu, Johan Obando-Ceron, Pablo Samuel Castro, Aaron Courville, Ling Pan; NeurIPS 2025, Vol. 38, pp. 79546–79571, DOI `10.52202/085713-2659` (`arXiv:2505.24061`). | NeurIPS 2025 / OpenReview / `arXiv:2505.24061` | Все поля верны. |
| `LIT-OBJ-0004` | `dohare2024loss` (L27–L35) | Цитируется (L27, L44) | *Loss of plasticity in deep continual learning*; Shibhansh Dohare, J. Fernando Hernandez-Garcia, Qingfeng Lan, Parash Rahman, A. Rupam Mahmood, Richard S. Sutton; *Nature*, Vol. 632, No. 8026, pp. 768–774, Aug 2024. | Nature 632(8026):768–774 | Все поля верны. |
| `LIT-OBJ-0005` | `sokar2023dormant` (L37–L43) | Цитируется (L27, L45) | *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*; Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro, Utku Evci; ICML 2023 (PMLR 202), pp. 32145–32168. | PMLR 202 / ICML 2023 | Все поля верны. |
| `LIT-OBJ-0006` | `lyle2024disentangling` (L45–L50) | Цитируется (L27) | *Disentangling the Causes of Plasticity Loss in Neural Networks*; Clare Lyle, Zeyu Zheng, Khimya Khetarpal, Hado van Hasselt, Razvan Pascanu, James Martens, Will Dabney; `arXiv:2402.18762` (2024; опубликовано на CoLLAs). | `https://arxiv.org/abs/2402.18762` / CoLLAs | Все поля верны (опционально: указать CoLLAs). |
| `LIT-OBJ-0007` | `lyle2024nap` (L52–L59) | Цитируется (L47) | *Normalization and Effective Learning Rates in Reinforcement Learning*; Clare Lyle, Zeyu Zheng, Khimya Khetarpal, James Martens, Hado van Hasselt, Razvan Pascanu, Will Dabney; NeurIPS 2024, Vol. 37, pp. 106440–106473. | NeurIPS 2024 Vol. 37 | Все поля верны. |
| `LIT-OBJ-0008` | `lewandowski2025spectral` (L61–L66) | Цитируется (L48) | *Learning Continually by Spectral Regularization*; Alex Lewandowski, Michał Bortkiewicz, Saurabh Kumar, András György, Dale Schuurmans, Mateusz Ostaszewski, Marlos C. Machado; ICLR 2025. | ICLR 2025 | Все поля верны. |
| `LIT-OBJ-0009` | `loshchilov2019adamw` (L68–L73) | **Не цитируется** | *Decoupled Weight Decay Regularization*; Ilya Loshchilov, Frank Hutter; ICLR 2019. | ICLR 2019 | Метаданные верны, но AdamW используется как бейзлайн (L147) без `\cite` (`LIT-F-0003`). |
| `LIT-OBJ-0010` | `kingma2015adam` (L75–L80) | **Не цитируется** | *Adam: A Method for Stochastic Optimization*; Diederik P. Kingma, Jimmy Ba; ICLR 2015. | ICLR 2015 | Метаданные верны, но Adam используется по всей статье без `\cite` (`LIT-F-0003`). |
| `LIT-OBJ-0011` | `pennington2017isometry` (L82–L88) | **Не цитируется** | *Resurrecting the Sigmoid in Deep Learning through Dynamical Isometry: Theory and Practice*; Jeffrey Pennington, Samuel S. Schoenholz, Surya Ganguli; NeurIPS 2017, Vol. 30. | NeurIPS 2017 Vol. 30 | Метаданные верны; неиспользуемая запись в `.bib` (учтена отдельно, не дефект сама по себе). |

### 5.2. Таблица 2: Содержательная проверка всех 14 вхождений `\cite`

| `object_id` | Позиция и ключ | Утверждение статьи и роль ссылки | Подтверждение в первоисточнике | Сопоставление условий и силы вывода | Итог |
|---|---|---|---|---|---|
| `LIT-OBJ-0012` | L27: `dohare2024loss` | Непрерывное обучение при нестационарности вызывает потерю пластичности (мотивация/определение). | Nature 2024: демонстрация прогрессирующей потери способности обучаться новым задачам в глубоких сетях. | Полное соответствие. | Корректно |
| `LIT-OBJ-0013` | L27: `lyle2024disentangling` | Групповая ссылка вместе с `dohare2024loss` на потерю пластичности при нестационарности. | `arXiv:2402.18762`: исследование потери пластичности и разделение её независимых механизмов. | Полное соответствие. | Корректно |
| `LIT-OBJ-0014` | L27: `kastner2026singularclip` | Приписывание патологии спектральной анизотропии весовых матриц, мотивирующее SingularClip. | `arXiv:2608.18319`: вводит понятие *Anisotropy-Induced Plasticity Loss (AIPL)* и метод SingularClip. | Полное соответствие. | Корректно |
| `LIT-OBJ-0015` | L27: `rosseau2026adamo` | Непрерывная развязанная ортогонализация весов (AdamO). | `arXiv:2606.09762` / ICML 2026: AdamO развязывает регуляризацию изометрии от градиентного шага Adam. | Полное соответствие. | Корректно |
| `LIT-OBJ-0016` | L27: `sokar2023dormant` | Неактивные нейроны, выявляемые по активациям (ReDo). | ICML 2023: dormant neurons ($\tau$-dormant) по активациям и алгоритм сброса ReDo. | Полное соответствие. | Корректно |
| `LIT-OBJ-0017` | L27: `liu2025grama` | Неактивные нейроны, выявляемые по градиентам (ReGraMa). | NeurIPS 2025: метрика GraMa (магнитуда градиентов) и сброс ReGraMa. | Полное соответствие. | Корректно |
| `LIT-OBJ-0018` | L44: `dohare2024loss` | Related Work: CBP — реинициализация низкополезных нейронов; дискретные сбросы без разделения спектра и ориентаций. | Nature 2024: Continual Backpropagation периодически реинициализирует наименее полезные юниты; факторного разделения $(U,V)$ vs $\Sigma$ нет. | Полное соответствие. | Корректно |
| `LIT-OBJ-0019` | L45: `sokar2023dormant` | Related Work: ReDo сбрасывает $\tau$-dormant нейроны; метрики активаций теряют силу в сложных/не-ReLU архитектурах. | ICML 2023 (механизм ReDo) + NeurIPS 2025 `liu2025grama` (критика потери статистической силы активационных метрик в ResNet/диффузии). | Полное соответствие. | Корректно |
| `LIT-OBJ-0020` | L46: `liu2025grama` | Related Work: GraMa/ReGraMa заменяет активации градиентами; сбросы на уровне нейронов, а не предобусловливание в сингулярном базисе. | NeurIPS 2025: нейронно-уровневый сброс по GraMa, без SVD/сингулярного предобусловливания. | Полное соответствие. | Корректно |
| `LIT-OBJ-0021` | L47: `lyle2024nap` | Related Work: NaP — LayerNorm + проекция нормы Фробениуса стабилизируют эффективный LR; контролирует лишь средний квадрат сингулярных значений и требует нормализации. | NeurIPS 2024: NaP поддерживает $\|W\|_F = \text{const}$ вместе с LayerNorm. Поскольку $\|W\|_F^2 = \sum_k \sigma_k^2$, проекция действительно фиксирует лишь средний квадрат $\sigma_k^2$, не контролируя $\kappa(W)$. | Полное соответствие. | Корректно |
| `LIT-OBJ-0022` | L48: `lewandowski2025spectral` | Related Work: спектральная регуляризация, стягивающая $\sigma_{\max}(W_\ell) \to 1$; непрерывный штраф без контроля ориентаций. | ICLR 2025: непрерывная регуляризация спектральной нормы $\sigma_{\max}(W_\ell)$ к 1. | Полное соответствие. | Корректно |
| `LIT-OBJ-0023` | L49: `kastner2026singularclip` (+ L23, L113, L184, L193) | Related Work / Abstract / Discussion: SingularClip обрезает сингулярные значения; наш $2\times 2$ зонд показывает, что вращение восстанавливает в $3.7\times$ больше пластичности, «превосходя SingularClip (+17.7% / +1.8%)». | `arXiv:2608.18319`: SingularClip — это **периодическая** процедура в ходе всего обучения, обрезающая $\sigma_i \in [1/c, c]$ (фробениусова проекция, контролирующая норму), а не одношаговый norm-matched `Clip-NM` с интервалом $[0.5 s_{\text{rms}}, 2 s_{\text{rms}}]$ после 100 задач без регуляризации. | **Искажение атрибуции (`LIT-F-0002`, критическая):** результат одношагового `Clip-NM` выдан за результат метода `SingularClip`. | **ОШИБКА (`LIT-F-0002`)** |
| `LIT-OBJ-0024` | L50: `rosseau2026adamo` | Related Work: AdamO — непрерывный развязанный ортогональный шаг ($\|W^\top W - I\|_F^2$); мы показываем временную комплементарность переходного STR. | `arXiv:2606.09762` / ICML 2026: развязанная регуляризация изометрии/мягкой ортогональности $W^\top W \approx I$, применяемая непрерывно. | Согласуется на уровне метода (точное совпадение константы/транспонирования в формуле внутри PDF — в ограничениях Раздела 8). | Корректно (с оговоркой) |
| `LIT-OBJ-0025` | L71: `kastner2026singularclip` (+ L58) | Метрика: online training accuracy и архитектура `784-256-10 LN->ReLU` из SingularClip Appendix A. | `arXiv:2608.18319` Appendix A: подтверждена архитектура `[784, 256] -> LayerNorm -> ReLU -> [256, 10]` и метрика средней online training accuracy. | Полное соответствие. | Корректно |

### 5.3. Таблица 3: Ближайшие работы и проверка главных вкладов (§5.3 `agents/Literature.md`)

| Вклад (`object_id`) | Ближайшие работы и исходное ограничение | Точное отличие | Новая возможность / знание | Зачем полезно сейчас | Подтверждение и пределы | Где авторы объясняют прямо + статус ответа |
|---|---|---|---|---|---|---|
| **C1:** Причинное $2\times 2$ разделение (спектр vs. ориентация vs. function-preserving rescaling) (`LIT-OBJ-0027`) | SingularClip (Kastner et al., 2026) и AdamO (Rosseau et al., 2026) связывают потерю пластичности со спектром $\Sigma$ / изометрией; Lyle et al. (2024, NaP) показали падение эффективного LR при росте норм под LayerNorm; Dinh et al. (2017, **не цитируется**) показали ремасштабирование ReLU без изменения $f_\theta$. Ограничение: прямое изменение весов одновременно меняет $\Sigma$, норму, $f_\theta(x)$ и активации. | Единый одношаговый $2\times 2$ факторный зонд: чистые вращения Хаара при точном сохранении $\Sigma$, чистая коррекция спектра при точных $(U,V)$, их комбинации и точное сохраняющее функцию перемасштабирование ($\max|\Delta f|\le 5\times 10^{-6}$, фиксированный $\kappa$). | Экспериментальное доказательство, что (а) на `LN->ReLU` чистая смена ориентации восстанавливает больше пластичности, чем чистая коррекция спектра, и (б) на глубоких plain ReLU перемасштабирование слоёв само по себе даёт $+75.4\%$ при неизменных $f_\theta$ и $\kappa(W)$. | Предостерегает от монокаузальных спектральных объяснений и мотивирует комбинированные вмешательства. | 360 прогонов (5 сидов), Table 1, Fig. 4. Пределы: вращения меняют $f_\theta(x)$ и выводят мёртвые ReLU (честно указано в L190); **НО** сравнение с «SingularClip» завышено (`LIT-F-0002`), а связь с Dinh et al. (2017) и NaP не раскрыта (`LIT-F-0004`). | L23, L29–33, L49, L183–185. **Ответ есть, но частично завышен (`LIT-F-0002`) и неполно позиционирован (`LIT-F-0004`).** |
| **C2:** Spectral Transition Recruiting (STR), противоположная временная зависимость и Hybrid (STR+AdamO) (`LIT-OBJ-0028`) | Непрерывные спектральные регуляризаторы (AdamO, Lewandowski et al. 2025, SingularClip), дискретные сбросы нейронов (CBP, ReDo, ReGraMa), градиентная ортогонализация Muon (Jordan et al., 2024, **не цитируется**), переходный сброс Shrink-and-Perturb (Ash & Adams, 2020, **не цитируется**). Ограничение: неясно, когда применять спектральное вмешательство и как прекондиционировать градиент в базисе весов. | Временная локализация (окно первых $K$ эпох или авто-триггер по $\mathrm{EMA}+2\sigma$) + масштабирование градиента $G$ в сингулярном базисе **весов** $(U_W,V_W)$ множителем $(\sigma_k(W)+\varepsilon)^{-\alpha}$ (в отличие от Muon, который ортогонализует сам градиент/моментум). | Установлена противоположная временная зависимость STR (переходное окно $+17.1$ п.п. vs. непрерывное) и AdamO (непрерывное), пройдены контроли norm-matched и shuffled-spectrum, показана синергия Hybrid ($+6.4..+38.4$ п.п. и $+18.0$ п.п. на мёртвых чекпоинтах). | Даёт практический режим «профилактика + восстановление» с низкими накладными расходами (кэш SVD раз в эпоху) и задачно-независимым триггером. | 423 прогона (3 сида), Table 2, Figs. 1–3. Пределы: на Permuted MNIST и CIFAR-10 CNN Hybrid лишь сравнивается с AdamO (и имеет высокую дисперсию $\pm 0.30$ на Random-Label CNN); не работает на 6-слойных plain ReLU MLP. | L23, L34, L46–50, L73–79, L186. **Ответ в целом ясен, но нет дифференциации от Muon (`LIT-F-0003`) и Ash & Adams (2020) (`LIT-F-0004`).** |
| **C3:** Локальные Propositions 1–2 и границы применимости (`LIT-OBJ-0029`) | Теория динамической изометрии / NTK (Pennington et al., 2017; Rosseau et al., 2026) и сохранения разнообразия градиентов (Lewandowski et al., 2025). | Локальный анализ первого порядка для изменения $\log\kappa(W)$ под действием STR (Prop. 1, проверено на 92.7% шагов перехода) и конечного горизонта переключения на квадратичной модели (Prop. 2). | Формализация достаточного условия ускоренного снижения $\log\kappa(W)$ и условия превосходства выключения STR после $K$ шагов. | Объясняет, почему STR выгодно включать только в переходном окне. | L81–88 (без доказательств в тексте — вопрос к домену Theory). Пределы: локальный первый порядок SGD (не Adam) и совпадение собственного базиса. | L35, L81–88. **Прямого объяснения новизны относительно существующей теории нет (`LIT-F-0004`).** |

### 5.4. Таблица 4: Поиск литературы, актуальность и кандидаты-бейзлайны (отсечение `2026-12-16`)

| Направление поиска | Найденные релевантные работы (до `2026-12-16`) | Причина включения / исключения в сравнении |
|---|---|---|
| Спектральная регуляризация и изометрия при потере пластичности | Kastner et al. (2026, `arXiv:2608.18319`, SingularClip); Rosseau et al. (2026, `arXiv:2606.09762` / ICML 2026, AdamO); Lewandowski et al. (ICLR 2025, Spectral Regularization); *Spectral Collapse Drives Loss of Plasticity* (2026). | Первые три уже в статье; требуется исправить метаданные и атрибуцию SingularClip (`LIT-F-0001`, `LIT-F-0002`). |
| Ортогонализация обновлений / градиентов | **Muon** — Jordan et al. (Dec 2024, *Muon: An optimizer for hidden layers in neural networks*; Bernstein & Newhouse 2025; Moonshot AI 2025). | **Обязательно к включению в `.bib` и Related Work (`LIT-F-0003`)**: метод уже в Fig. 3, но не цитирован и не противопоставлен STR. |
| Сохраняющее функцию перемасштабирование ReLU и эффективный LR | **Dinh et al. (ICML 2017)** (*Sharp Minima Can Generalize For Deep Nets*); Lyle et al. (NeurIPS 2024, NaP — уже в `.bib`, но не увязан с `Scale-Down` в Discussion). | **Важно для атрибуции C1 (`LIT-F-0004`)**: позитивная масштабная инвариантность ReLU и влияние на геометрию оптимизации при $\Delta f=0$ впервые классически формализованы Dinh et al. (2017). |
| Классические переходные / warm-start вмешательства и диагностика пластичности | **Ash & Adams (NeurIPS 2020)** (*On Warm-Starting Neural Network Training*, Shrink-and-Perturb); **Lyle et al. (ICML 2023)** (*Understanding Plasticity in Neural Networks*). | **Рекомендуется для полноты Related Work и списка бейзлайнов Practice (`LIT-F-0004`)**: Shrink-and-Perturb — классический переходный бейзлайн на границах задач. |
| Прекондиционирование градиентов и сингулярные каналы в CL (2025–2026) | SynGAP (2025/2026, Fisher-based adaptive preconditioning); SVC (2026, Singular-Vector Channels для LLM CL). | Опциональный контекст (другие постановки: Fisher-маски / PEFT в LLM); отсутствие не является ошибкой. |

---

## 6. Таблица находок, краткие карточки и полные обоснования

| Local ID | Категория / цвет | Серьёзность | Уверенность | Статус | Затронутые объекты | Краткое название |
|---|---|---|---|---|---|---|
| `LIT-F-0002` | 🔴 CRITICAL | `critical` | `confirmed` | `open` | `LIT-OBJ-0023`, `LIT-OBJ-0027` | Отождествление одношагового `Clip-NM` с методом `SingularClip` (Kastner et al., 2026) |
| `LIT-F-0001` | 🟡 NONCRITICAL | `noncritical` | `confirmed` | `open` | `LIT-OBJ-0001` | Неверный заголовок и усечённый список авторов `kastner2026singularclip` в `references.bib` |
| `LIT-F-0003` | 🟡 NONCRITICAL | `noncritical` | `confirmed` | `open` | `LIT-OBJ-0009`, `0010`, `0026`, `0028` | Отсутствие цитирования и дифференциации для `Muon`, нецитированные `Adam` и `AdamW` |
| `LIT-F-0004` | 🟡 NONCRITICAL | `noncritical` | `supported` | `open` | `LIT-OBJ-0027`, `0028`, `0029` | Неполное сопоставление вкладов с Dinh et al. (2017), NaP, Ash & Adams (2020) и предшествующей теорией |

### Краткие карточки и полные записи

#### `LIT-F-0002` — Отождествление одношагового `Clip-NM` с методом `SingularClip` (Kastner et al., 2026) | 🔴 КРИТИЧЕСКАЯ (`critical`; `confirmed`; `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` L23 (Abstract), L49 (Related Work), L113 (Table 1), L184 (Discussion), L193 (Conclusion).
- **Выдержка:** L23: *«outperforming `SingularClip` (+17.7\% / +1.8\%)»*; L49: *«our $2\times 2$ probe shows orientation rotation recovers $3.7\times$ more plasticity on the same architecture»*; L113: *«`Clip-NM` (SingularClip, $\kappa=4$)»*; L184: *«beating `SingularClip` (+17.7\% / +1.8\%)»*.
- **Проблема:** Главный сравнительный тезис статьи приписывает результат одношаговой norm-matched интервенции `Clip-NM` (обрезание $\sigma_k \in [0.5 s_{\text{rms}}, 2 s_{\text{rms}}]$ с принудительным сохранением раздутой нормы $\|W\|_F$, применённое один раз на пробе $T+1$ после 100 задач без регуляризации) методу `SingularClip` из работы Kastner et al. (2026, `arXiv:2608.18319`).
- **Доказательство:** Согласно первоисточнику `arXiv:2608.18319` (проверено `2026-12-16`), алгоритм SingularClip — это **периодическая** регуляризационная процедура в ходе всего непрерывного обучения, применяющая фробениусову проекцию $\tilde{\sigma}_i = \mathrm{clip}(\sigma_i, 1/c, c)$ (что одновременно ограничивает и спектр, и норму весов, а не сохраняет старую $\|W\|_F$). Таким образом, `Clip-NM` в Round 4 тестирует *одношаговую norm-matched спектральную коррекцию*, а не оригинальный метод SingularClip.
- **Влияние и обоснование критичности:** Затрагивает одно из центральных заявлений о вкладе в Abstract, Related Work, Discussion и Conclusion; читатель получает искажённое представление о том, что оригинальный метод Kastner et al. (2026) проигрывает вращению в $3.7\times$.
- **Рекомендуемое исправление (готовый текст на английском):** Заменить во всех указанных местах «SingularClip» на «single-shot norm-matched singular-value clipping (`Clip-NM`)» и явно разграничить зонд и оригинальный периодический метод:
  - Abstract (L23): `outperforming single-shot norm-matched singular-value clipping (\texttt{Clip-NM}, +17.7\% / +1.8\%)`
  - Related Work (L49): `Attributes loss primarily to spectrum via periodic clipping to $[1/c, c]$; in a controlled single-probe disentanglement on the same architecture, pure orientation rotation recovers $3.7\times$ more plasticity than single-shot norm-matched clipping (\texttt{Clip-NM}).`
  - Table 1 (L113): `\texttt{Clip-NM} (norm-matched clip, $\kappa$=4)`
  - Discussion (L184): `beating single-shot norm-matched clipping (\texttt{Clip-NM}, $+17.7\% / +1.8\%$)`
- **Критерий закрытия:** Во всех упоминаниях результатов Round 4 (Abstract, Table 1, Related Work, Discussion, Conclusion) `Clip-NM` чётко отделён от оригинального периодического метода SingularClip (либо добавлено прямое сравнение с периодическим SingularClip в непрерывном обучении — зона координации с Practice).

#### `LIT-F-0001` — Неверный заголовок и усечённый список авторов `kastner2026singularclip` в `references.bib` | 🟡 НЕКРИТИЧЕСКАЯ (`noncritical`; `confirmed`; `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/references.bib` L1–L7 (`kastner2026singularclip`).
- **Выдержка:** `title = {SingularClip: Preserving Plasticity in Continual Learning via Singular Value Clipping}`, `author = {Kastner, et al.}`.
- **Проблема:** Заголовок не совпадает с названием работы `arXiv:2608.18319`, а список авторов обрезан до `Kastner, et al.` (в BibTeX это некорректно и скрывает соавторов).
- **Доказательство:** Проверено по `https://arxiv.org/abs/2608.18319` (`2026-12-16`): точное название — *«SingularClip: Preventing Spectral Collapse to Maintain Plasticity in Continual and Reinforcement Learning»*; авторы — **Tyler Kastner, Nimrod De La Vega, and Amir-massoud Farahmand** (Aug 18, 2026; CoLLAs).
- **Влияние:** Библиографическая неточность в ключевой цитируемой работе; не разрушает научный аргумент, поэтому `noncritical`.
- **Рекомендуемое исправление (готовый BibTeX):**
```bibtex
@article{kastner2026singularclip,
  title   = {SingularClip: Preventing Spectral Collapse to Maintain Plasticity in Continual and Reinforcement Learning},
  author  = {Kastner, Tyler and De La Vega, Nimrod and Farahmand, Amir-massoud},
  journal = {arXiv preprint arXiv:2608.18319},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.18319}
}
```
*(Опционально также обновить площадки для `rosseau2026adamo` → ICML 2026 и `lyle2024disentangling` → CoLLAs 2024.)*
- **Критерий закрытия:** Запись `kastner2026singularclip` содержит точный заголовок и всех трёх авторов.

#### `LIT-F-0003` — Отсутствие цитирования и дифференциации для бейзлайна `Muon`, а также нецитированные в тексте записи `Adam` и `AdamW` | 🟡 НЕКРИТИЧЕСКАЯ (`noncritical`; `confirmed`; `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` L35, L64, L147, L178; `references.bib` L68–L80.
- **Выдержка:** L35: *«CIFAR-10 CNNs (including Muon)»*; L147: *«Adam / AdamW / ReDo / ReGraMa»*; L178: *«Muon degrades by $-6.1$\,pp (0.672)»*.
- **Проблема:** (1) Оптимизатор `Muon` (Jordan et al., Dec 2024) оценивается как бейзлайн на CIFAR-10 CNN, но не имеет ни одной ссылки `\cite`, отсутствует в `references.bib` и никак не противопоставлен STR в Related Work, хотя концептуально очень близок (Muon ортогонализует сам моментум/градиент через итерации Ньютона–Шульца, выравнивая спектр $\Sigma_G$, тогда как STR масштабирует градиент в сингулярном базисе *весов* $(U_W,V_W)$ на $(\sigma_k(W)+\varepsilon)^{-\alpha}$). (2) Записи `kingma2015adam` и `loshchilov2019adamw` есть в `references.bib`, но ни разу не процитированы в `main.tex`.
- **Доказательство:** Автоматическая проверка всех `\cite` в `main.tex` показала 0 ссылок на `kingma2015adam`, `loshchilov2019adamw` и отсутствие ключа для Muon.
- **Влияние:** Нарушена полнота атрибуции используемых бейзлайнов и пропущено важное концептуальное разграничение STR vs. Muon.
- **Рекомендуемое исправление (на английском):** Добавить запись для Muon (Jordan et al., 2024) в `references.bib`, процитировать `\cite{kingma2015adam}` при первом упоминании Adam (L64), `\cite{loshchilov2019adamw}` при первом упоминании AdamW (L147) и `\cite{jordan2024muon}` в L35/L178, а также добавить строку или фразу в Related Work:
  `Unlike Muon \cite{jordan2024muon}, which orthogonalizes the gradient/momentum matrix itself via Newton--Schulz iterations (flattening $\Sigma_G$), STR preconditions $G$ in the weight matrix's singular basis $(U_W, V_W)$ by $(\sigma_k(W)+\varepsilon)^{-\alpha}$ only during task transitions.`
- **Критерий закрытия:** Все три оптимизатора (Adam, AdamW, Muon) корректно процитированы в `main.tex` и присутствуют в библиографии; отличие STR от Muon кратко пояснено.

#### `LIT-F-0004` — Неполное сопоставление ключевых вкладов с ближайшими предшественниками (Dinh et al., 2017; NaP; Ash & Adams, 2020; Lyle et al., 2023) и нераскрытая новизна Propositions 1–2 | 🟡 НЕКРИТИЧЕСКАЯ (`noncritical`; `supported`; `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex` L38–L53 (Related Work), L81–L88 (Propositions 1–2), L185 (Discussion).
- **Проблема:** (1) Результат `Scale-Down` (+75.4% при $\max|\Delta f|=0$ и неизменном $\kappa$) и вывод в L185 (*«bloated input-layer weight norms shrink effective learning rates even when $f_\theta$ and $\kappa(W)$ are fixed»*) напрямую опираются на позитивную масштабную инвариантность ReLU (Dinh et al., ICML 2017) и анализ эффективного LR в NaP (Lyle et al., NeurIPS 2024), но Dinh et al. (2017) не цитируется, а связь с NaP в Discussion не указана. (2) Для переходного режима STR не упомянут классический warm-start/переходный метод *Shrink and Perturb* (Ash & Adams, NeurIPS 2020) и диагностическая работа Lyle et al. (ICML 2023). (3) Для Propositions 1–2 (L81–88) не пояснено, какое новое теоретическое знание они добавляют относительно существующего анализа динамической изометрии/спектра (Rosseau et al., 2026; Lewandowski et al., 2025; Pennington et al., 2017).
- **Доказательство:** Анализ текста `main.tex` и сопоставление с первоисточниками (Таблица 3, Таблица 4).
- **Влияние:** Затрудняет точную калибровку новизны каждого из трёх вкладов, хотя сами эмпирические результаты не обесцениваются.
- **Рекомендуемое исправление (на английском):**
  - В Discussion (L185): `This instantiates the positive scale invariance of ReLU networks \cite{dinh2017sharp} in continual learning, extending the effective-LR mechanism of NaP \cite{lyle2024nap} to unnormalized networks where cross-layer rescaling alone recovers +75.4\% plasticity at fixed $\kappa(W)$.`
  - В Related Work: кратко упомянуть Ash & Adams (2020, Shrink-and-Perturb) как переходный бейзлайн и Lyle et al. (2023).
  - После Propositions 1–2 (L88): добавить 1–2 предложения, уточняющих, что эти утверждения служат локальной мотивацией первого порядка для переходного режима STR (в отличие от глобального NTK-анализа изометрии у Rosseau et al., 2026).
- **Критерий закрытия:** В Related Work / Discussion добавлены указанные связи и кратко обозначена роль Propositions 1–2 относительно предшествующей теории.

---

## 7. Проверка прошлых находок домена

Неприменимо: текущий аудит выполняется в режиме `initial` (предыдущих отчётов ToughAIPaperReviewer нет).

---

## 8. Неподтверждённые вопросы, ограничения и оставшиеся действия

- **Ограничение глубины чтения внешних PDF:** Проверка метаданных и содержательных утверждений выполнялась через `search_web` по страницам первоисточников (arXiv, NeurIPS, ICML, ICLR, Nature, PMLR, OpenReview) без скачивания полных PDF-файлов. Для всех 11 записей и 14 цитат этого оказалось достаточно для проверки метаданных и сути методов, однако **одно точное формульное совпадение** — точный вид ортогонального штрафа в `rosseau2026adamo` ($\|W^\top W - I\|_F^2$ vs. $\|W W^\top - I\|_F^2$ для прямоугольных матриц, `LIT-OBJ-0024`, L50) — не проверялось по уравнению внутри полного PDF `arXiv:2606.09762`.
- **Неприменимые пункты:** Проверка на собственный неанонимный препринт в библиографии не выявила ссылок на препринт самой статьи в `references.bib` (при этом в тексте L16–17 и L200 присутствуют признаки деанонимизации — передано в Editorial, см. Раздел 9).

---

## 9. Междоменные вопросы и список внешних источников

### Передача смежным доменам (без дублирования карточек)
1. **Practice:** (а) Связано с `LIT-F-0002` — проверить экспериментальную корректность сравнения одношагового norm-matched `Clip-NM` с оригинальным периодическим `SingularClip` (Kastner et al., 2026) и оценить, достаточно ли текущего набора бейзлайнов с учётом отсутствия Shrink-and-Perturb (Ash & Adams, 2020), NaP (Lyle et al., 2024) и Lewandowski et al. (2025) в экспериментах; (б) передан список актуальных кандидатов-бейзлайнов (Таблица 4).
2. **Theory:** Проверить математическую корректность и наличие доказательств для Propositions 1–2 (L81–88), а также обоснованность применения локального SGD-анализа к экспериментам с Adam.
3. **Narrative:** Учесть `LIT-F-0002` и `LIT-F-0004` при оценке ясности формулировки вкладов в Abstract/Intro/Discussion (одна карточка остаётся за Literature).
4. **Editorial (анонимность и библиография):** В `main.tex` L16–17 указано `SAPFIR Research Team`, а в L200 приведена прямая неанонимная ссылка `https://github.com/keeendaaa/saphir-intensive-neural-plasticity` (критическая проблема анонимности — в зоне ответственности Editorial). Также в `references.bib` имеется неиспользуемая запись `pennington2017isometry` (L82–88).

### Внешние первоисточники, использованные при проверке (дата доступа `2026-12-16`)
1. Kastner, T., De La Vega, N., & Farahmand, A.-m. (2026). *SingularClip: Preventing Spectral Collapse to Maintain Plasticity in Continual and Reinforcement Learning*. `arXiv:2608.18319` (Aug 18, 2026; CoLLAs).
2. Rosseau, A., Müller, R., & Nowé, A. (2026). *Preserving Plasticity in Continual Learning via Dynamical Isometry*. `arXiv:2606.09762` (June 2026; ICML 2026).
3. Liu, J., Wu, Z., Obando-Ceron, J., Castro, P. S., Courville, A., & Pan, L. (2025). *Measure Gradients, Not Activations! Enhancing Neuronal Activity in Deep Reinforcement Learning*. NeurIPS 2025, Vol. 38, pp. 79546–79571, DOI `10.52202/085713-2659`, `arXiv:2505.24061`.
4. Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). *Loss of plasticity in deep continual learning*. Nature 632(8026), 768–774.
5. Sokar, G., Agarwal, R., Castro, P. S., & Evci, U. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*. ICML 2023, PMLR 202, pp. 32145–32168.
6. Lyle, C., Zheng, Z., Khetarpal, K., van Hasselt, H., Pascanu, R., Martens, J., & Dabney, W. (2024). *Disentangling the Causes of Plasticity Loss in Neural Networks*. `arXiv:2402.18762` (CoLLAs).
7. Lyle, C., Zheng, Z., Khetarpal, K., Martens, J., van Hasselt, H., Pascanu, R., & Dabney, W. (2024). *Normalization and Effective Learning Rates in Reinforcement Learning*. NeurIPS 2024, Vol. 37, pp. 106440–106473.
8. Lewandowski, A., Bortkiewicz, M., Kumar, S., György, A., Schuurmans, D., Ostaszewski, M., & Machado, M. C. (2025). *Learning Continually by Spectral Regularization*. ICLR 2025.
9. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR 2019.
10. Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. ICLR 2015.
11. Pennington, J., Schoenholz, S. S., & Ganguli, S. (2017). *Resurrecting the Sigmoid in Deep Learning through Dynamical Isometry: Theory and Practice*. NeurIPS 2017, Vol. 30.
12. Jordan, K., et al. (2024). *Muon: An optimizer for hidden layers in neural networks* (Dec 2024).
13. Dinh, L., Pascanu, R., Bengio, S., & Bengio, Y. (2017). *Sharp Minima Can Generalize For Deep Nets*. ICML 2017.
14. Ash, J. T., & Adams, R. P. (2020). *On Warm-Starting Neural Network Training*. NeurIPS 2020.
15. Lyle, C., et al. (2023). *Understanding Plasticity in Neural Networks*. ICML 2023.

---

## 10. Рабочие материалы и история приёмки

- **Реестр объектов (JSON):** `Audit_Results/20261216-2255/work/Literature/objects.json`
- **История правок при приёмке:** Первичная сдача (`2026-12-16`).
