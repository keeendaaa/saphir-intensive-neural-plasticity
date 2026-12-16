# Доменный отчёт: Editorial (Язык, оформление и требования подачи)

## 1. Паспорт проверки и границы задачи

- **Домен:** `Editorial` (Язык, оформление, визуальная вёрстка, анонимность и требования подачи)
- **Идентификатор версии статьи:** Git commit `02b48dd679dbe7d27a6a7633334e4137e34f1668` (`SAPFIR_Paper_Overleaf/` и `experiments/`)
- **Заголовок в `main.tex:15`:** *Beyond the Spectrum: Disentangling Singular Orientations, Rescaling, and Spectral Transition Recruiting in Neural Plasticity* *(примечание: в `manifest.md` указан более ранний рабочий заголовок «Spectrum or Orientation? ...»)*
- **Источник инструкций:** `/Users/kenda/Library/Application Support/orca/agy-sessions/3d6df73933e9b6b2e875cda9a438af79/brain/b628fb99-2272-46ad-ab0e-b0d75dc75434/scratch/ToughAIPaperReviewer` (`rules/Common.md`, `rules/ReportFormat.md`, `agents/Editorial.md`)
- **ID субагента-исполнителя:** `1a60ddbd-2aa0-477d-92cb-b45dc44b3ab2`
- **Режим материалов:** исходники LaTeX (`main.tex`, `references.bib`), 4 векторных рисунка (`fig1`–`fig4.pdf`) и их растровые копии (`fig1`–`fig4.png`), рабочие файлы (`README_RU.txt`, `.vscode/settings.json`), каталог `experiments/` (статический анализ). Готовый скомпилированный PDF подачи отсутствует; выполнена изолированная попытка компиляции через `tectonic 0.17.0_1`.
- **Режим аудита:** `initial` (`is_new_this_run: false`, зелёных и оранжевых карточек нет).
- **Целевая площадка и анонимность:** конкретная конференция/год/трек не зафиксированы (общий аудит уровня A* ML-конференции); **обязательна проверка анонимности для double-blind подачи**.

---

## 2. Краткое заключение

Проверены все 202 строки `SAPFIR_Paper_Overleaf/main.tex`, 88 строк `SAPFIR_Paper_Overleaf/references.bib`, 4 рисунка (`fig1`–`fig4` в форматах PNG и PDF, включая метаданные и аннотации), сопутствующие файлы `SAPFIR_Paper_Overleaf/README_RU.txt`, `.vscode/settings.json` и весь каталог `experiments/` (4 скрипта `.py`, 4 файла `*_summary.txt`, `codex_brief.md`).

- **Подтверждённые критические проблемы (2 — 🔴 CRITICAL):**
  1. **`ED-F-0001` (Анонимность подачи):** прямая деанонимизация в `main.tex:16,17,200` (`SAPFIR Research Team`, `SAPFIR AI Intensive`, личный GitHub-аккаунт `https://github.com/keeendaaa/saphir-intensive-neural-plasticity`, совпадающий с `git remote origin`), а также файлы `SAPFIR_Paper_Overleaf/README_RU.txt` и `experiments/codex_brief.md` с упоминаниями «САПФИР | AI-интенсив „Как писать A*“».
  2. **`ED-F-0002` (Сбой компиляции LaTeX):** неэкранированный символ `&` в `main.tex:35` (`\textbf{Theoretical & Architectural Boundaries:}`) полностью блокирует сборку PDF (`error: main.tex:35: Misplaced alignment tab character &`, `No pages of output`).
- **Подтверждённые некритические проблемы (7 — 🟡 NONCRITICAL):**
  - **`ED-F-0003`:** ни одна из 3 таблиц и ни один из 4 рисунков не имеют `\label` и явной ссылки в основном тексте (нарушение п. 4.3 `Editorial.md`), а подразделы `5.1`–`5.3` вообще не содержат основного текста (заголовки слипаются на стр. 3, а рисунки 3–4 уплывают в середину списка литературы на стр. 6).
  - **`ED-F-0004`:** физический выход за правое поле и обрезка данных в Таблице 2 (`Overfull \hbox 76.9 pt`, колонка $\kappa(W)$ обрезана на краю стр. 5) и в блоке `Reproducibility Materials` (`Overfull \hbox 64.5 pt`, `run_topic1_factorial.py),` обрезано на краю стр. 7).
  - **`ED-F-0005`:** визуальные наложения легенд и подписей значений на столбцы и усы доверительных интервалов во **всех четырёх** рисунках (`fig1`–`fig4`).
  - **`ED-F-0006`:** дефекты библиографии — `author = {Kastner, et al.}` рендерится как `et al. Kastner.`, теряется регистр (`Singularclip:`, `! enhancing`), возникает двойной заголовок (`9 References and Reproducibility` + `References`), 3 записи в `references.bib` не цитируются.
  - **`ED-F-0007`:** черновые маркеры (`Research Paper Draft`), неопределённые внутренние коды экспериментов (`Topic 1`, `Round 1–4`, `P0`, `H1`–`H11`, `f5`) в тексте, таблицах и заголовках графиков, а также рабочие файлы (`README_RU.txt`, `.vscode/settings.json`, `codex_brief.md`).
  - **`ED-F-0008`:** локальные ошибки LaTeX-разметки (обратные кавычки Markdown `` `(architecture, benchmark, seed)` `` в `main.tex:64`, смешанный режим в `2$\times$2`, не-математические `=value` в Таблице 1, `{0..2}` в `main.tex:200`) и 3 мелких языковых огреха (`main.tex:34,91,182`).
  - **`ED-F-0009`:** 13 абзацев/подписей с короткой последней строкой (< 50% ширины) в диагностическом PDF (с явной оговоркой о производном характере PDF).
- **Положительные выводы (в пределах проверенного объёма):**
  - Все 4 Python-скрипта (`run_experiments*.py`, `run_topic1_factorial.py`) и все 4 файла сводок (`*_summary.txt`) в `experiments/` не содержат личных путей (`/Users/...`, `/home/...`), имён пользователей, e-mail, URL и упоминаний `SAPFIR`/`kenda`.
  - PDF/PNG-метаданные всех 4 рисунков (`fig1`–`fig4`) чисты (содержат только технические строки `Matplotlib v3.11.2` и пустые массивы `/Annots`).
  - Все 8 активных ключей `\cite{...}` разрешаются в `references.bib` без `??`; внутренних приложений в рукописи нет (0 недостижимых приложений); формула (1) и Предложения 1–2 грамматически корректно интегрированы в текст.

---

## 3. Полный реестр объектов и сводка покрытия

Реестр машинно сохранён в [objects.json](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/objects.json) (`inventory_complete: true`). Инвентаризация сверена напрямую с файловой системой репозитория (`SAPFIR_Paper_Overleaf/`, `experiments/`), построчным разбором `main.tex` и `references.bib`, а также визуальным просмотром `fig1`–`fig4.png` и 7 страниц диагностического PDF.

### Сводка покрытия по типам объектов

| Тип объекта (`type`) | Ожидалось (`N`) | `checked` | `partial` | `not_checked` | `not_applicable` | Осталось (`partial + not_checked`) |
|---|---:|---:|---:|---:|---:|---:|
| `venue_profile` | 1 | 0 | 1 | 0 | 0 | 1 (`ED-OBJ-0001`: не задана площадка и не компилируется оригинал) |
| `latex_build` | 1 | 1 | 0 | 0 | 0 | 0 |
| `anonymity_manuscript` | 1 | 1 | 0 | 0 | 0 | 0 |
| `anonymity_code_and_package` | 1 | 1 | 0 | 0 | 0 | 0 |
| `table_and_ref` | 3 | 3 | 0 | 0 | 0 | 0 |
| `figure_and_ref` | 4 | 4 | 0 | 0 | 0 | 0 |
| `appendices_and_links` | 1 | 1 | 0 | 0 | 0 | 0 |
| `bibliography_formatting` | 1 | 1 | 0 | 0 | 0 | 0 |
| `working_residue` | 1 | 1 | 0 | 0 | 0 | 0 |
| `language_and_markup` | 1 | 1 | 0 | 0 | 0 | 0 |
| `visual_layout_and_short_lines` | 1 | 0 | 1 | 0 | 0 | 1 (`ED-OBJ-0016`: проверен диагностический PDF, нужен финальный PDF) |
| **Итого** | **16** | **14** | **2** | **0** | **0** | **2** |

### Таблица объектов реестра

| `object_id` | Тип | Объект и локация | Статус | Вердикт | Связанные находки |
|---|---|---|---|---|---|
| `ED-OBJ-0001` | `venue_profile` | Профиль площадки (`main.tex:1–20`, `manifest.md`) | `partial` | `unresolved` | `ED-F-0002` |
| `ED-OBJ-0002` | `latex_build` | Компиляция `main.tex:1–202` (`tectonic`) | `checked` | `issue_found` | `ED-F-0002`, `ED-F-0004`, `ED-F-0008` |
| `ED-OBJ-0003` | `anonymity_manuscript` | Анонимность `main.tex`, `references.bib`, `fig1`–`fig4` | `checked` | `issue_found` | `ED-F-0001` |
| `ED-OBJ-0004` | `anonymity_code_and_package` | Анонимность `experiments/` и `SAPFIR_Paper_Overleaf/` | `checked` | `issue_found` | `ED-F-0001`, `ED-F-0007` |
| `ED-OBJ-0005` | `table_and_ref` | Ненумерованная таблица Related Work (`main.tex:39–53`) | `checked` | `issue_found` | `ED-F-0003` |
| `ED-OBJ-0006` | `table_and_ref` | Таблица 1 (`main.tex:99–129`) | `checked` | `issue_found` | `ED-F-0003`, `ED-F-0008` |
| `ED-OBJ-0007` | `table_and_ref` | Таблица 2 (`main.tex:139–160`) | `checked` | `issue_found` | `ED-F-0003`, `ED-F-0004`, `ED-F-0007` |
| `ED-OBJ-0008` | `figure_and_ref` | Рисунок 1 (`fig4_topic1_factorial`, `main.tex:131–135`) | `checked` | `issue_found` | `ED-F-0003`, `ED-F-0005`, `ED-F-0007` |
| `ED-OBJ-0009` | `figure_and_ref` | Рисунок 2 (`fig1_causality_controls`, `main.tex:162–166`) | `checked` | `issue_found` | `ED-F-0003`, `ED-F-0005`, `ED-F-0007` |
| `ED-OBJ-0010` | `figure_and_ref` | Рисунок 3 (`fig2_temporal_complementarity`, `main.tex:168–172`) | `checked` | `issue_found` | `ED-F-0003`, `ED-F-0005`, `ED-F-0007` |
| `ED-OBJ-0011` | `figure_and_ref` | Рисунок 4 (`fig3_cifar10_cnn`, `main.tex:175–179`) | `checked` | `issue_found` | `ED-F-0003`, `ED-F-0005` |
| `ED-OBJ-0012` | `appendices_and_links` | Приложения и внутренние ссылки (`main.tex:1–202`) | `checked` | `no_issue_found` | — |
| `ED-OBJ-0013` | `bibliography_formatting` | Библиография (`references.bib:1–88`, `main.tex:195–201`) | `checked` | `issue_found` | `ED-F-0006` |
| `ED-OBJ-0014` | `working_residue` | Рабочие комментарии, коды и файлы (`main.tex`, `README_RU.txt`, `codex_brief.md`) | `checked` | `issue_found` | `ED-F-0001`, `ED-F-0007` |
| `ED-OBJ-0015` | `language_and_markup` | Язык, ясность и локальная разметка (`main.tex:22–201`) | `checked` | `issue_found` | `ED-F-0008` |
| `ED-OBJ-0016` | `visual_layout_and_short_lines` | Визуальная вёрстка и правило 50% (диагностический PDF, стр. 1–7) | `partial` | `issue_found` | `ED-F-0004`, `ED-F-0009` |

---

## 4. Соответствие обязательным пунктам инструкции `Editorial.md`

| Обязательный пункт `Editorial.md` | Объекты (`object_id`) | Раздел анализа в этом отчёте | Статус |
|---|---|---|---|
| П. 2 — Профиль конференции, лимит страниц, чек-лист | `ED-OBJ-0001`, `ED-OBJ-0002` | Раздел 5.1 (Таблица 1) | Частично (площадка не задана, оригинал не компилируется) |
| П. 2.1–2.3 — Анонимность подачи, метаданных, ссылок и кода | `ED-OBJ-0003`, `ED-OBJ-0004` | Раздел 5.5 (Таблица 5), `ED-F-0001` | Завершено (найдена критическая утечка) |
| П. 3 — Язык и локальная ясность | `ED-OBJ-0015` | Раздел 5.3 (Таблица 3), `ED-F-0008` | Завершено |
| П. 4 — Уравнения, ссылки, библиография | `ED-OBJ-0002`, `ED-OBJ-0012`, `ED-OBJ-0013` | Разделы 5.4, 5.3, `ED-F-0002`, `ED-F-0006` | Завершено |
| П. 4.1 — Ссылки на все приложения | `ED-OBJ-0012` | Раздел 5.4 (Таблица 4) | Завершено (0 внутренних приложений) |
| П. 4.2 — Остаточные рабочие комментарии и следы правки | `ED-OBJ-0014` | Раздел 5.6 (Таблица 6), `ED-F-0001`, `ED-F-0007` | Завершено (с оговоркой по аннотациям финального PDF) |
| П. 4.3 — Явные ссылки в основном тексте на каждый рисунок и таблицу | `ED-OBJ-0005`–`ED-OBJ-0011` | Раздел 5.7 (Таблица 7), `ED-F-0003` | Завершено (0 из 7 объектов процитированы) |
| П. 5 и 5.1 — Визуальная проверка PDF и правило ≥50% последней строки | `ED-OBJ-0008`–`ED-OBJ-0011`, `ED-OBJ-0016` | Раздел 5.2 (Таблица 2), `ED-F-0004`, `ED-F-0005`, `ED-F-0009` | Частично (рисунки PNG проверены полностью; PDF-вёрстка проверена по диагностической сборке) |

---

## 5. Обязательные доменные таблицы и детальный анализ

### 5.1. Таблица 1: Требования площадки (Venue requirements)

| Требование | Источник / пункт / дата проверки | Применимость | Проверяемый объект | Проверенный факт | Результат |
|---|---|---|---|---|---|
| Официальный стиль/шаблон конференции (поля, колонки, шрифты) | Не указан (`manifest.md`: общая калибровка под A* ML, конкретная конференция/год не заданы; 2026-12-16) | Не определено (venue unknown) | `main.tex:1–14` | Используется стандартный `\documentclass[10pt,a4paper]{article}` с `margin=20mm`, одноколоночная вёрстка | Не проверено на соответствие конкретной площадке (`partial`); перед подачей требуется переход на стиль целевой конференции |
| Лимит страниц и фактический объём PDF | Не указан (venue unknown); проверка сборки 2026-12-16 | Не определено для лимита; сборка обязательна | `main.tex:1–202`, изолированные сборки `build_test/` и `build_test_patched/` | **Оригинальный `main.tex` не компилируется** (`main.tex:35`, 0 страниц). Диагностическая сборка (с исправленным `\&` в строке 35) даёт **7 страниц** (стр. 1–5 основной текст/таблицы/рисунки + начало литературы, стр. 6–7 рисунки 3–4, литература и `Reproducibility Materials`) | **Сбой сборки (`ED-F-0002`)**; соответствие лимиту страниц не проверялось |
| Обязательный чек-лист (NeurIPS Paper Checklist и т.п.) | Не указан (venue unknown; 2026-12-16) | Не применимо / не определено без площадки | `main.tex:1–202` | Чек-лист отсутствует (имеется только краткий раздел `7 Limitations and Ethics` и `4.3 Use of AI`) | Не проверено (`not_applicable` до выбора конференции) |
| Анонимность double-blind подачи | Обязательное правило `Editorial.md` п. 2.1 и `manifest.md` (stage: double-blind preparation; 2026-12-16) | **Применимо (обязательно)** | `main.tex`, `references.bib`, `fig1`–`fig4`, `README_RU.txt`, `experiments/` | Обнаружены прямые раскрытия авторства/команды и личный GitHub `keeendaaa` | **Нарушение — 🔴 CRITICAL (`ED-F-0001`)** |

---

### 5.2. Таблица 2: Визуальная проверка рисунков и страниц диагностического PDF (включая п. 5.1)

> **Важная оговорка:** поданный PDF отсутствует, а немодифицированный `main.tex` (коммит `02b48dd`) не компилируется из-за ошибки на строке 35. Ниже приведены: (а) прямая визуальная проверка оригинальных `fig1`–`fig4.png` (2026-12-16) и (б) визуальная проверка всех 7 страниц **диагностического производного PDF** ([work/Editorial/build_test_patched/main.pdf](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test_patched/main.pdf)), собранного `tectonic` с единственной правкой `&` → `\&` на строке 35.

| Объект / страница | Проверенные элементы | Наблюдаемый результат / дефекты | Короткие последние строки (< 50%, п. 5.1) |
|---|---|---|---|
| `fig4_topic1_factorial.png` (Рис. 1) | Панели (a), (b), легенды, подписи столбцов, оси | **Дефект (`ED-F-0005`):** рамка легенды в панели (a) перекрывает подпись `+65%` над `Rot-Both (U & V)`; рамка легенды в панели (b) перекрывает `+117%` над `Rot-Both (same κ)`. Подпись `+104%` почти касается соседнего зелёного столбца. | Н/П (рисунок) |
| `fig1_causality_controls.png` (Рис. 2) | Панели (a), (b), усы ошибок, заголовки | **Дефект (`ED-F-0005`):** в панели (b) числовые подписи `0.48`, `0.68`, `0.68` лежат прямо поверх чёрных усов доверительных интервалов. В заголовках внутренние коды `(H9)` и `(P0)` (`ED-F-0007`). | Н/П (рисунок) |
| `fig2_temporal_complementarity.png` (Рис. 3) | Панели (a), (b), легенда, заголовки | **Дефект (`ED-F-0005`):** легенда в правом нижнем углу панели (b) перекрывает нижнюю часть столбцов `GELU λ=.01` и `Depth-4 λ=.01`. В заголовках внутренние коды `(H2)` и `(H7, H10, H11)` (`ED-F-0007`). *(Кросс-доменный вопрос Practice: панель (a) показывает AdamO continuous = `0.79` против `0.845` в Таблице 2.)* | Н/П (рисунок) |
| `fig3_cifar10_cnn.png` (Рис. 4) | Панели (a), (b), усы ошибок, оси | **Дефект (`ED-F-0005`):** в панели (b) вертикальные чёрные линии усов ошибок проходят прямо сквозь цифры `0.47` (`Hybrid`) и `0.38` (`Hybrid (NM)`). | Н/П (рисунок) |
| Диагностический PDF, **стр. 1** | Заголовок, автор, аннотация, Раздел 1 (п. 1–2) | Неанонимный блок автора/даты (`ED-F-0001`). Верстка чистая, без выходов за поля. | П. 1 списка (`main.tex:33`): `rescaling (max \|Δf\| ≤ 5 × 10^-6).` — **~30%** ширины |
| Диагностический PDF, **стр. 2** | Раздел 1 (п. 3), Раздел 2 (таблица Related Work), Раздел 3, Раздел 4.1 | В `4.1` (`main.tex:64`) отображается `‘(architecture, benchmark, seed)‘` с двумя открывающими кавычками (`ED-F-0008`). В таблице Related Work 4 предупреждения `Underfull \hbox` (badness до 10000). | Раздел 3, буллит 1 (`main.tex:58`): `epochs/task, batch 256).` — **~24%**; Раздел 4.1, абз. 1 (`main.tex:64`): `retaining aged Adam state as an explicit control):` — **~45%**; Раздел 4.1, буллит 2 (`main.tex:67`): `White (σ_k = s_rms for all k, κ = 1).` — **~35%** |
| Диагностический PDF, **стр. 3** | Раздел 4.1 (окончание), 4.2, 4.3, **Разделы 5, 5.1, 5.2, 5.3**, Раздел 6 (начало) | **Дефект компоновки (`ED-F-0003`):** заголовки `5 Results`, `5.1`, `5.2`, `5.3` и `6 Discussion` идут подряд без единой строки текста между ними, т.к. все результаты помещены только во float-блоки. | Предложение 1 (`main.tex:82`): `(1 − s_1)g_1/σ_1.` — **~12%**; Раздел 4.3, абз. 1 (`main.tex:91`): `total cost $0.653 across 783 runs).` — **~32%**; Раздел 6, вводный абз. (`main.tex:182`): `cature:` — **~7%** (висячий перенос слова!) |
| Диагностический PDF, **стр. 4** | Таблица 1, Рисунок 1, Раздел 6 (п. 2–3), Раздел 7 (начало) | Таблица 1 помещается в поля (`\scriptsize`). Рисунок 1 содержит наложения легенд (`ED-F-0005`). | Подпись Таблицы 1 (`main.tex:102`): `8.81 pp, deep_rl 55.99 pp, deep_pm 5.20 pp.` — **~42%**; Подпись Рис. 1 (`main.tex:134`): `AdamO +39.7% / +64.2%) succeed.` — **~32%**; Раздел 6, п. 3 (`main.tex:186`): `tinual training.` — **~16%** |
| Диагностический PDF, **стр. 5** | **Таблица 2**, Рисунок 2, Раздел 7 (конец), Раздел 8, Раздел 9 + References (`[1]`) | **Крупный дефект (`ED-F-0004`):** Таблица 2 шире поля на **76.9 pt** — правая колонка `κ(W)` физически обрезана краем листа (`κ(W`, `1242–`, `20`, `64`). **Дефект (`ED-F-0006`):** двойной заголовок `9 References and Reproducibility` сразу перед `References`. | Все абзацы/подписи на стр. 5 ≥ 50% (ОК) |
| Диагностический PDF, **стр. 6** | **Рисунок 3**, **Рисунок 4**, References (`[2]`–`[7]`) | **Дефекты:** Рисунки 3 и 4 вклиниваются в середину списка литературы между `[1]` и `[2]` (`ED-F-0003`); в `[2]` отображается `et al. Kastner. Singularclip:` (`ED-F-0006`); в Рис. 3 и 4 наложения легенды/усов (`ED-F-0005`). | Подпись Рис. 3 (`main.tex:171`): `oracle boundaries.` — **~17%**; Подпись Рис. 4 (`main.tex:178`): `plasticity.` — **~9%** (одно слово!) |
| Диагностический PDF, **стр. 7** | References (`[8]`), `Reproducibility Materials` | **Крупный дефект (`ED-F-0004`):** первая строка `Reproducibility Materials` шире поля на **64.5 pt** — `run_topic1_factorial.py),` выходит к краю листа и обрезается. Неанонимный GitHub URL (`ED-F-0001`). | `Reproducibility Materials` (`main.tex:200`): `total Runpod compute $0.653.` — **~27%** |

---

### 5.3. Таблица 3: Языковая и локальная редактура (`main.tex`)

| Раздел / строки | Проверяемые аспекты | Результат и конкретные правки (English) |
|---|---|---|
| Title & Abstract (`main.tex:15–24`) | Грамматика, артикли, пунктуация, согласование | Английский текст грамматически корректен и чёток. Замечаний по грамматике нет. (Неанонимные строки 16–17 вынесены в `ED-F-0001`.) |
| Sec. 1 Introduction (`main.tex:26–36`) | Грамматика, синтаксис LaTeX, локальная ясность | **Строка 35 (`ED-F-0002`):** `\textbf{Theoretical & Architectural Boundaries:}` → `\textbf{Theoretical \& Architectural Boundaries:}`. **Строка 34 (`ED-F-0008`):** `over continuous` (эллиптично) → `over continuous STR`. |
| Sec. 2–3 Related Work & Data (`main.tex:38–60`) | Язык, терминология, разметка | Язык чистый; отсутствие вводного абзаца и ссылки на таблицу Related Work вынесено в `ED-F-0003`. Внутренние термины `Round 4`, `Rounds 1--3` — в `ED-F-0007`. |
| Sec. 4 Methodology (`main.tex:62–93`) | Язык, интеграция формул, разметка LaTeX | Формула (1) и Предложения 1–2 грамматически интегрированы в текст. **Строка 64 (`ED-F-0008`):** `` `(architecture, benchmark, seed)` `` → `\texttt{(architecture, benchmark, seed)}`. **Строка 68 (`ED-F-0008`):** `\textbf{2$\times$2 Interaction:}` → `\textbf{$2\times 2$ Interaction:}`. **Строка 91 (`ED-F-0008`):** `all runs executed on NVIDIA GPUs` → `all runs were executed on NVIDIA GPUs`. |
| Sec. 5 Results (`main.tex:95–179`) | Подписи таблиц/рисунков, форматирование чисел | Основной текст отсутствует (`ED-F-0003`). В Таблице 1 (`main.tex:107–125`, `ED-F-0008`) `=` вне мат. режима (`$\kappa$=34.7` → `$\kappa=34.7$`, `$c$=0.25` → `$c=0.25$`, `$\pm$0.36pp` → `$\pm 0.36$\,pp`). Неопределённые коды `Topic 1`, `P0`, `H1`–`H11`, `f5` — в `ED-F-0007`. |
| Sec. 6–8 Discussion, Limitations, Conclusion (`main.tex:181–193`) | Язык, пунктуация, ясность | В целом чистый и идиоматичный текст. **Строка 182 (`ED-F-0008`):** `Spectrum-vs.-Orientation debate` → `Spectrum vs.\ Orientation debate`. |
| Sec. 9 References & Reproducibility (`main.tex:195–201`) | Язык, разметка, библиография | **Строка 200 (`ED-F-0008`):** `\{0..2\}` и `\{0..4\}` → `\{0, 1, 2\}` и `\{0, \dots, 4\}`. Двойной заголовок и ошибки `.bib` — в `ED-F-0006`; переполнение строки — в `ED-F-0004`; утечка GitHub — в `ED-F-0001`. |

---

### 5.4. Таблица 4: Приложения и технические внутренние ссылки

| Объект / ссылка | Источник в `main.tex` | Целевой объект / маршрут навигации | Достижимость и корректность | Результат |
|---|---|---|---|---|
| Внутренние приложения статьи | Проверка всего `main.tex` и каталога `SAPFIR_Paper_Overleaf/` | Отсутствуют (`\appendix` не используется; отдельных файлов приложений нет) | 0 внутренних приложений → 0 недостижимых приложений | Замечаний нет (`ED-OBJ-0012`) |
| `SingularClip Appendix~A` | `main.tex:58` | Внешнее приложение цитируемой статьи Kastner et al. (2026) | Ссылка на стороннюю работу (не внутреннее приложение); для ясности лучше добавить `\cite{kastner2026singularclip}` рядом | Замечаний нет (локальное улучшение) |
| `Proposition~1`, `Propositions~1--2` | `main.tex:35, 93` | `\begin{proposition}` на строках 81–83 и 86–88 | Номера совпадают с фактической нумерацией, но захардкожены без `\label`/`\ref` | Технически корректно сейчас; рекомендуется перевести на `\label`/`\ref` |
| Уравнение `(1)` | `main.tex:75–78` | Формула `G_STR` | Не имеет `\label` и не цитируется по номеру (при допустимом синтаксическом встраивании в фразу) | Технически корректно |
| 8 ключей `\cite{...}` | `main.tex:27, 44–50, 71` | `references.bib` (`dohare2024loss`, `lyle2024disentangling`, `kastner2026singularclip`, `rosseau2026adamo`, `sokar2023dormant`, `liu2025grama`, `lyle2024nap`, `lewandowski2025spectral`) | Все 8 ключей найдены в `references.bib`, 0 маркеров `??` в диагностической сборке. 3 записи в `references.bib` не цитируются (`loshchilov2019adamw`, `kingma2015adam`, `pennington2017isometry`). | Разрешение ссылок ОК; неиспользуемые записи и дефекты оформления вынесены в `ED-F-0006` |

---

### 5.5. Таблица 5: Проверка анонимности подачи и кода

| Объект / файл | Проверенные каналы раскрытия | Наблюдаемый результат / ограничение | Статус / ISSUE |
|---|---|---|---|
| `SAPFIR_Paper_Overleaf/main.tex` (строки 16–17) | Строки автора, аффилиации, даты | **Утечка:** `\author{SAPFIR Research Team\\\small Continual Learning \& Optimization Dynamics}`, `\date{SAPFIR AI Intensive --- Research Paper Draft}` | **🔴 CRITICAL (`ED-F-0001`)** |
| `SAPFIR_Paper_Overleaf/main.tex` (строка 200) | Гиперссылки, URL репозитория воспроизводимости | **Утечка:** `\url{https://github.com/keeendaaa/saphir-intensive-neural-plasticity}` раскрывает личный GitHub-логин `keeendaaa`, название программы (`saphir-intensive`) и совпадает с `git remote origin` локального репозитория | **🔴 CRITICAL (`ED-F-0001`)** |
| `SAPFIR_Paper_Overleaf/README_RU.txt` | Текст, названия программы/команды, URL | **Утечка + лишний файл:** в папке Overleaf лежит русскоязычная инструкция «САПФИР \| AI-интенсив „Как писать A*“» (строки 1, 27) | **🔴 CRITICAL (`ED-F-0001`)**, `ED-F-0007` |
| `experiments/codex_brief.md` | Текст, названия программы/папок | **Утечка + лишний файл:** упоминает `"SAPFIR: How to write A*"` (строка 1) и `SAPFIR_Paper_Overleaf` (строка 34) | **🔴 CRITICAL (`ED-F-0001`)**, `ED-F-0007` |
| `SAPFIR_Paper_Overleaf/references.bib` | Самоцитирования, ссылки на неанонимный препринт данной статьи | Чисто: все 11 записей — сторонние работы; ссылок на препринт данной рукописи нет | Без нарушений |
| `SAPFIR_Paper_Overleaf/fig1`–`fig4.pdf` и `.png` | PDF `/Author`, `/Creator`, `/Producer`, `/Title`, `/Subject`, `/Annots`, PNG `tEXt` chunks, визуальный текст на графиках | Чисто: только технические строки `Matplotlib v3.11.2` и пустые `/Annots`; личных имён, путей и `SAPFIR` нет | Без нарушений |
| `SAPFIR_Paper_Overleaf/.vscode/settings.json` | Локальные пути, имена пользователей | Личных имён/путей нет (только системный `/opt/homebrew/bin/tectonic`), но файл редактора лишний в архиве подачи | `ED-F-0007` (некритично) |
| `experiments/run_experiments.py`, `run_experiments_round2.py`, `run_experiments_round3.py`, `run_topic1_factorial.py` | Построчный поиск `/Users/`, `/home/`, `C:\Users`, e-mail, URL, `kenda`, `keeendaaa`, `sapfir`, `saphir`, имён авторов | **Чисто:** 0 совпадений во всех 4 скриптах (1637 строк суммарно) | Без нарушений |
| `experiments/all_results_summary.txt`, `round2_results_summary.txt`, `round3_results_summary.txt`, `round4_topic1_factorial_summary.txt` | Построчный поиск путей, имён пользователей, URL, идентификаторов | **Чисто:** 0 совпадений во всех 4 файлах сводок (216 строк суммарно) | Без нарушений |
| Финальный скомпилированный `main.pdf` | PDF Author/XMP-метаданные и аннотации | **Ограничение:** готовый `main.pdf` отсутствует, оригинал не компилируется; после сборки перед подачей необходимо проверить PDF-метаданные итогового файла | Требует проверки после сборки |

---

### 5.6. Таблица 6: Рабочие комментарии и следы правки (раздел 4.2)

| Документ / слой | Проверенный тип следов | Локация и содержание | Серьёзность / ISSUE |
|---|---|---|---|
| `SAPFIR_Paper_Overleaf/main.tex` | `TODO`/`FIXME`/`TBA`/`XXX`, маркеры черновика, внутренние рабочие коды | Строка 17: `Research Paper Draft`; строки 33, 34, 58, 59, 97, 200: `Round 4`, `Rounds 1--3`; строка 134: `Topic 1`; строки 142, 148, 154: `P0`, `H1`, `H2`, `H7`, `H10`, `H11`, `f5` (ни один код не определён в тексте). Комментариев `%` с заметками авторов нет. | Некритично (`ED-F-0007`); раскрытие `SAPFIR` в строке 17 — критично (`ED-F-0001`) |
| `fig1_causality_controls.pdf` / `fig2_temporal_complementarity.pdf` | Текст на графиках, слой `/Annots` | Заголовки панелей содержат неопределённые внутренние коды `(H9)`, `(P0)`, `(H2)`, `(H7, H10, H11)`. Слой `/Annots` во всех 4 PDF пуст. | Некритично (`ED-F-0007`) |
| `SAPFIR_Paper_Overleaf/README_RU.txt` | Рабочие инструкции и упоминание `\placeholder{...}` | Строки 1–27: русскоязычный бриф интенсива САПФИР (не является частью научной статьи) | Критично по анонимности (`ED-F-0001`) + остаток рабочего шаблона (`ED-F-0007`) |
| `SAPFIR_Paper_Overleaf/.vscode/settings.json` | Конфигурация локальной IDE | Строки 1–6: настройки VS Code / TeXpresso | Некритично (`ED-F-0007`) |
| `experiments/codex_brief.md` | Внутренний промпт для LLM-ревью | Строки 1–40: бриф для Codex с вопросами на русском языке и упоминанием САПФИР | Критично по анонимности (`ED-F-0001`) + рабочий файл (`ED-F-0007`) |
| `experiments/*.py`, `experiments/*_summary.txt` | Поиск `TODO`, `FIXME`, `XXX`, `WIP`, `HACK` | 0 совпадений | Без нарушений |

---

### 5.7. Таблица 7: Полный реестр рисунков и таблиц и явных ссылок в основном тексте (раздел 4.3)

| Объект | Файл, строки (`main.tex`), страница диагностического PDF, `\label` | Явная ссылка в основном тексте | Корректность цели | Результат / ISSUE |
|---|---|---|---|---|
| Таблица Related Work (ненумерованная) | `main.tex:39–53`, диагн. стр. 2, `\label`: **нет** | **Отсутствует** (раздел 2 состоит только из таблицы без единого предложения) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |
| Таблица 1 (Single-probe $2\times 2$ factorial) | `main.tex:99–129`, диагн. стр. 4, `\label`: **нет** | **Отсутствует** (во всём `main.tex` нет упоминаний `Table 1` или `\ref`) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |
| Таблица 2 (Continual Random-Label MNIST) | `main.tex:139–160`, диагн. стр. 5, `\label`: **нет** | **Отсутствует** (во всём `main.tex` нет упоминаний `Table 2` или `\ref`) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |
| Рисунок 1 (`fig4_topic1_factorial.pdf`) | `main.tex:131–135`, диагн. стр. 4, `\label`: **нет** | **Отсутствует** (во всём `main.tex` нет упоминаний `Figure 1` / `Fig. 1` или `\ref`) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |
| Рисунок 2 (`fig1_causality_controls.pdf`) | `main.tex:162–166`, диагн. стр. 5, `\label`: **нет** | **Отсутствует** (во всём `main.tex` нет упоминаний `Figure 2` / `Fig. 2` или `\ref`) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |
| Рисунок 3 (`fig2_temporal_complementarity.pdf`) | `main.tex:168–172`, диагн. стр. 6, `\label`: **нет** | **Отсутствует** (во всём `main.tex` нет упоминаний `Figure 3` / `Fig. 3` или `\ref`) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |
| Рисунок 4 (`fig3_cifar10_cnn.pdf`) | `main.tex:175–179`, диагн. стр. 6, `\label`: **нет** | **Отсутствует** (во всём `main.tex` нет упоминаний `Figure 4` / `Fig. 4` или `\ref`) | Н/П | Нарушение п. 4.3 (`ED-F-0003`) |

**Итого непроцитированных объектов:** **7 из 7** (все 3 таблицы и все 4 рисунка).

---

## 6. Находки (сводная таблица, краткие карточки и полные обоснования)

### Сводная таблица находок

| Local ID | Категория и серьёзность | Статус | Уверенность | Объекты (`object_id`) | Краткое название |
|---|---|---|---|---|---|
| `ED-F-0001` | 🔴 CRITICAL (`critical`) | `open` | `confirmed` | `ED-OBJ-0003`, `ED-OBJ-0004`, `ED-OBJ-0014` | Нарушение анонимности подачи в `main.tex`, `README_RU.txt` и `codex_brief.md` |
| `ED-F-0002` | 🔴 CRITICAL (`critical`) | `open` | `confirmed` | `ED-OBJ-0001`, `ED-OBJ-0002` | Ошибка LaTeX в `main.tex:35` (неэкранированный `&`), блокирующая компиляцию |
| `ED-F-0003` | 🟡 NONCRITICAL (`noncritical`) | `open` | `confirmed` | `ED-OBJ-0005`–`ED-OBJ-0011` | Отсутствие ссылок в тексте на все 3 таблицы и 4 рисунка; пустые подразделы 5.1–5.3 |
| `ED-F-0004` | 🟡 NONCRITICAL (`noncritical`) | `open` | `confirmed` | `ED-OBJ-0002`, `ED-OBJ-0007`, `ED-OBJ-0016` | Выход за правое поле и обрезка в Таблице 2 (76.9 pt) и Reproducibility Materials (64.5 pt) |
| `ED-F-0005` | 🟡 NONCRITICAL (`noncritical`) | `open` | `confirmed` | `ED-OBJ-0008`–`ED-OBJ-0011` | Наложения легенд и подписей значений на столбцы и усы ошибок в `fig1`–`fig4` |
| `ED-F-0006` | 🟡 NONCRITICAL (`noncritical`) | `open` | `confirmed` | `ED-OBJ-0013` | Ошибки библиографии (`et al. Kastner`, `Singularclip`, двойной заголовок, 3 неиспользуемые записи) |
| `ED-F-0007` | 🟡 NONCRITICAL (`noncritical`) | `open` | `confirmed` | `ED-OBJ-0004`, `ED-OBJ-0007`–`ED-OBJ-0010`, `ED-OBJ-0014` | Черновые маркеры, неопределённые рабочие коды (`Topic 1`, `P0`, `H1`–`H11`, `Round 1–4`) и лишние файлы |
| `ED-F-0008` | 🟡 NONCRITICAL (`noncritical`) | `open` | `confirmed` | `ED-OBJ-0002`, `ED-OBJ-0006`, `ED-OBJ-0015` | Локальные дефекты разметки LaTeX (`backticks` в строке 64 и др.) и мелкие языковые правки |
| `ED-F-0009` | 🟡 NONCRITICAL (`noncritical`) | `open` | `supported` | `ED-OBJ-0016` | Короткие последние строки абзацев (< 50% ширины) в диагностическом PDF (13 мест) |

---

### Краткие карточки и полные обоснования

#### `ED-F-0001` — Нарушение анонимности подачи (`SAPFIR Research Team`, личный GitHub `keeendaaa`, рабочие файлы САПФИР) | 🔴 CRITICAL (`critical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex:16,17,200`; `SAPFIR_Paper_Overleaf/README_RU.txt:1,27`; `experiments/codex_brief.md:1,34` (коммит `02b48dd`).
- **Проблема:** Рукопись и сопроводительный пакет содержат прямые идентификаторы авторской команды, образовательной программы и личный GitHub-репозиторий автора, что напрямую нарушает требования double-blind рецензирования.
- **Доказательства и последствия:**
  - `main.tex:16`: `\author{SAPFIR Research Team\\\small Continual Learning \& Optimization Dynamics}`
  - `main.tex:17`: `\date{SAPFIR AI Intensive --- Research Paper Draft}`
  - `main.tex:200`: `\url{https://github.com/keeendaaa/saphir-intensive-neural-plasticity}` (личный аккаунт `keeendaaa`, подтверждено совпадение с `git remote origin`).
  - `SAPFIR_Paper_Overleaf/README_RU.txt:1,27` и `experiments/codex_brief.md:1,34` явно называют программу «САПФИР | AI-интенсив „Как писать A*“».
  - По `ReportFormat.md` п. 3.1 и `Editorial.md` п. 2.1.1 подтверждённое раскрытие авторов/личного аккаунта в пакете, доступном рецензентам, всегда имеет критическую серьёзность (угроза desk-reject).
- **Предлагаемое исправление:**
  1. Заменить `main.tex:16–17` на `\author{Anonymous Authors}` и `\date{}` (или анонимный режим официального шаблона конференции).
  2. В `main.tex:200` удалить личную ссылку GitHub и заменить на анонимный архив кода (например, Anonymous GitHub / supplementary ZIP без истории git) с формулировкой: `All scripts and multi-seed logs are provided in the anonymous supplementary material.`
  3. Удалить `SAPFIR_Paper_Overleaf/README_RU.txt` и `experiments/codex_brief.md` из архива подачи (а также `.vscode/settings.json`).
- **Критерий закрытия:** Повторная проверка обновлённого архива подачи (LaTeX, итоговый PDF + XMP-метаданные, код и ссылки) не выявляет имён авторов, `keeendaaa`, `SAPFIR`/`saphir` или ссылок на неанонимный репозиторий.

#### `ED-F-0002` — Ошибка синтаксиса LaTeX в `main.tex:35` (неэкранированный `&`), блокирующая компиляцию | 🔴 CRITICAL (`critical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex:35` (коммит `02b48dd`).
- **Проблема:** В третьем пункте введения использован неэкранированный символ `&` вне табличного окружения (`\item \textbf{Theoretical & Architectural Boundaries:}`).
- **Доказательства и последствия:** Изолированная компиляция немодифицированного `main.tex` в [work/Editorial/build_test/main.log](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test/main.log) аварийно завершается с ошибкой `error: main.tex:35: Misplaced alignment tab character &` и `No pages of output`. Из зафиксированных исходников невозможно собрать PDF для подачи.
- **Предлагаемое исправление:** В `main.tex:35` заменить `&` на `\&`:
  ```latex
  \item \textbf{Theoretical \& Architectural Boundaries:}
  ```
- **Критерий закрытия:** Чистая компиляция `main.tex` (в `pdflatex`/`tectonic`) без фатальных ошибок с генерацией валидного PDF.

#### `ED-F-0003` — Отсутствие явных ссылок в тексте на все 3 таблицы и 4 рисунка; пустые подразделы 5.1–5.3 | 🟡 NONCRITICAL (`noncritical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex:39–53` (таблица Related Work), `95–179` (Раздел 5, Таблицы 1–2, Рисунки 1–4); диагностический PDF, стр. 2–6.
- **Проблема:** Ни один из 7 визуальных/табличных объектов статьи не имеет `\label` и не упоминается в основном тексте (нарушение п. 4.3 `Editorial.md`). Кроме того, подразделы `5.1`, `5.2`, `5.3` содержат исключительно float-блоки без единой строки текста.
- **Доказательства и последствия:** Построчный анализ `main.tex` подтверждает 0 `\label`, 0 `\ref` и 0 текстовых упоминаний `Table 1/2` или `Figure 1–4`. В диагностическом PDF заголовки `5 Results`, `5.1`, `5.2`, `5.3` и `6 Discussion` слипаются подряд на стр. 3, а Рисунки 3–4 уплывают в середину списка литературы на стр. 6 (между `[1]` и `[2]`).
- **Предлагаемое исправление:**
  1. Оформить таблицу в Разделе 2 как `\begin{table}[t]...\caption{...}\label{tab:related}\end{table}` и добавить перед ней 1–2 вводных предложения со ссылкой `Table~\ref{tab:related}`.
  2. Добавить `\label{tab:factorial}`, `\label{tab:continual}`, `\label{fig:factorial}`, `\label{fig:causality}`, `\label{fig:temporal}`, `\label{fig:cifar}` ко всем объектам и написать по 1–2 кратких абзаца с явными ссылками (`Table~\ref{...}`, `Figure~\ref{...}`) в каждом подразделе `5.1`, `5.2`, `5.3` (и добавить `\clearpage` или пакет `placeins` с `\FloatBarrier` перед References, чтобы рисунки не попадали в библиографию).
- **Критерий закрытия:** Все 3 таблицы и 4 рисунка имеют уникальные `\label`, явно процитированы в основном тексте через `\ref`, а подразделы `5.1`–`5.3` содержат связный текст.

#### `ED-F-0004` — Выход за правое поле и обрезка текста в Таблице 2 (`76.9 pt`) и `Reproducibility Materials` (`64.5 pt`) | 🟡 NONCRITICAL (`noncritical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex:143–160` (Таблица 2, диагн. PDF стр. 5) и `main.tex:200–201` (`Reproducibility Materials`, диагн. PDF стр. 7).
- **Проблема:** Таблица 2 и первая строка блока `Reproducibility Materials` существенно превышают ширину полосы набора и физически обрезаются на правом краю страницы.
- **Доказательства и последствия:** Лог диагностической сборки (`work/Editorial/build_test_patched/main.log`): `Overfull \hbox (76.89539pt too wide) in paragraph at lines 143--160` и `Overfull \hbox (64.47646pt too wide) in paragraph at lines 200--201`. Визуальная проверка [page_05.png](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test_patched/pages/page_05.png) подтверждает обрезку всей колонки `κ(W)` (`κ(W`, `1242–`, `20`, `64`), а [page_07.png](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test_patched/pages/page_07.png) — обрезку `run_topic1_factorial.py),`. Дополнительно: в таблице Related Work (`main.tex:39–53`) 4 предупреждения `Underfull \hbox` (badness до 10000).
- **Предлагаемое исправление:**
  1. Для Таблицы 2 использовать `\scriptsize` (как в Таблице 1), `\setlength{\tabcolsep}{4pt}` или `\resizebox{\linewidth}{!}{...}` и сократить длинные названия в первой колонке.
  2. В `Reproducibility Materials` (`main.tex:200`) разрешить перенос имён файлов (например, использовать `\path{...}` из пакета `url`/`hyperref` или разбить перечисление на две фразы).
  3. В таблице Related Work (`main.tex:40`) заменить `XX` на `>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X`.
- **Критерий закрытия:** 0 предупреждений `Overfull \hbox` (> 1 pt) на Таблице 2 и `Reproducibility Materials`; колонка $\kappa(W)$ и весь текст полностью читаемы в пределах полей PDF.

#### `ED-F-0005` — Визуальные наложения легенд и подписей значений во всех четырёх рисунках (`fig1`–`fig4`) | 🟡 NONCRITICAL (`noncritical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/fig4_topic1_factorial.{png,pdf}` (Рис. 1), `fig1_causality_controls.{png,pdf}` (Рис. 2), `fig2_temporal_complementarity.{png,pdf}` (Рис. 3), `fig3_cifar10_cnn.{png,pdf}` (Рис. 4).
- **Проблема:** На всех четырёх графиках текстовые элементы перекрываются с легендами или усами доверительных интервалов, ухудшая читаемость численных результатов.
- **Доказательства и последствия:** Прямой визуальный осмотр PNG-файлов и диагностического PDF (стр. 4–6):
  - `fig4_topic1_factorial`: легенда в панели (a) перекрывает `+65%` (`Rot-Both`); легенда в панели (b) перекрывает `+117%` (`Rot-Both`).
  - `fig1_causality_controls`: в панели (b) подписи `0.48`, `0.68`, `0.68` лежат прямо поверх чёрных усов ошибок.
  - `fig2_temporal_complementarity`: в панели (b) легенда в правом нижнем углу закрывает нижнюю часть столбцов `GELU λ=.01` и `Depth-4 λ=.01`.
  - `fig3_cifar10_cnn`: в панели (b) вертикальные линии усов ошибок проходят сквозь цифры `0.47` и `0.38`.
- **Предлагаемое исправление:** При перегенерации графиков в Matplotlib: увеличить верхний предел `ylim` на 15–20% (или вынести легенды над панелями `bbox_to_anchor=(0.5, 1.15)`), а текстовые подписи столбцов размещать выше верхней границы уса ошибки (`y = bar_height + yerr + offset`), а не по высоте самого столбца.
- **Критерий закрытия:** Повторный визуальный осмотр обновлённых `fig1`–`fig4` подтверждает отсутствие перекрытий легенд, столбцов, усов и числовых подписей.

#### `ED-F-0006` — Ошибки оформления библиографии (`et al. Kastner`, `Singularclip`, двойной заголовок, 3 неиспользуемые записи) | 🟡 NONCRITICAL (`noncritical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/references.bib:2,3,18,68–88`; `SAPFIR_Paper_Overleaf/main.tex:195–197` (диагн. PDF, стр. 5–6).
- **Проблема:** Некорректный синтаксис BibTeX приводит к искажению имени автора и регистра в списке литературы, а структура раздела 9 создаёт дублированный заголовок «References».
- **Доказательства и последствия:** На стр. 6 диагностического PDF запись `[2]` (`kastner2026singularclip`) отображается как **`et al. Kastner. Singularclip: Preserving plasticity...`** (из-за `author = {Kastner, et al.}` и отсутствия `{SingularClip}`), а в `[4]` (`liu2025grama`) слово `Enhancing` после `!` переведено в нижний регистр (`! enhancing`). На стр. 5 `\section{References and Reproducibility}` сразу сменяется встроенным заголовком `References` от `\bibliography{references}`. Кроме того, записи `loshchilov2019adamw`, `kingma2015adam`, `pennington2017isometry` определены в `references.bib`, но ни разу не процитированы в `main.tex` (хотя Adam, AdamW и dynamical isometry упоминаются в тексте).
- **Предлагаемое исправление:**
  1. В `references.bib:2–3` указать полный список авторов Kastner et al. (в формате `Surname1, First1 and Surname2, First2 ...`, либо при явной необходимости BibTeX-ключ `and others`), и защитить регистр: `title = {{SingularClip}: Preserving Plasticity...}` и `{Enhancing}` в `liu2025grama`.
  2. Убрать `\section{References and Reproducibility}` (`main.tex:195`), оставив `\bibliographystyle{plain}\bibliography{references}`, а `Reproducibility Materials` оформить отдельным `\section*{Reproducibility Statement}` (или до References).
  3. Либо процитировать `kingma2015adam`, `loshchilov2019adamw`, `pennington2017isometry` в соответствующих местах текста, либо удалить неиспользуемые записи из `references.bib`.
- **Критерий закрытия:** В собранном PDF отсутствуют `et al. Kastner`, искажения регистра и двойной заголовок References; все записи `references.bib` согласованы с цитированиями.

#### `ED-F-0007` — Черновые маркеры, неопределённые внутренние коды (`Topic 1`, `P0`, `H1`–`H11`, `Round 1–4`) и лишние рабочие файлы | 🟡 NONCRITICAL (`noncritical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex:17,33,34,58,59,97,134,142,148,154,200`; `fig1_causality_controls.pdf`, `fig2_temporal_complementarity.pdf`; файлы `SAPFIR_Paper_Overleaf/README_RU.txt`, `.vscode/settings.json`, `experiments/codex_brief.md`.
- **Проблема:** В тексте статьи, таблицах и заголовках графиков остались рабочие обозначения внутренних спринтов и гипотез, не определённые для читателя, а в каталогах проекта — рабочие файлы процесса разработки.
- **Доказательства и последствия:** В `main.tex` встречаются `Research Paper Draft` (строка 17), `Topic 1` (строка 134), `Round 4` / `Rounds 1--3` (строки 33, 34, 58, 59, 97, 200), `P0`, `H1`, `H2`, `H7`, `H10`, `H11`, `f5` (строки 142, 148, 154); на графиках `fig1`/`fig2` — `(H9)`, `(P0)`, `(H2)`, `(H7, H10, H11)`. Читатель не имеет расшифровки этих кодов. Дополнительно в каталогах подачи лежат `README_RU.txt`, `.vscode/settings.json` и `codex_brief.md` (их деанонимизирующая часть учтена в `ED-F-0001`).
- **Предлагаемое исправление:** Удалить `Research Paper Draft`, заменить все внутренние коды (`Topic 1`, `Round 1–4`, `P0`, `H1`–`H11`, `f5`) осмысленными названиями экспериментов (например, `Single-Probe Factorial Study`, `Continual-Training Study`, `first 5 ep.`, убрать `(H9)/(P0)/(H2)/(H7, H10, H11)` из заголовков графиков и Таблицы 2), и очистить пакет подачи от `README_RU.txt`, `.vscode/`, `codex_brief.md`.
- **Критерий закрытия:** В рукописи и рисунках нет неопределённых внутренних кодов и слова `Draft`; в пакете подачи только файлы статьи и воспроизводимого кода.

#### `ED-F-0008` — Локальные дефекты разметки LaTeX и языка (`backticks` в `main.tex:64`, мат. режим в Таблице 1, мелкие огрехи) | 🟡 NONCRITICAL (`noncritical`, `confirmed`, `is_new_this_run: false`)
- **Где:** `SAPFIR_Paper_Overleaf/main.tex:34,64,68,91,107–125,182,200`.
- **Проблема:** В нескольких местах использован Markdown-синтаксис или непоследовательный математический режим LaTeX, а также 3 мелких стилистических/грамматических огреха.
- **Доказательства и последствия:**
  - `main.tex:64`: `` `(architecture, benchmark, seed)` `` рендерится как `‘(architecture, benchmark, seed)‘` (диагн. PDF стр. 2).
  - `main.tex:68`: `\textbf{2$\times$2 Interaction:}` смешивает текстовую цифру `2` и математический `\times`.
  - `main.tex:107–125`: в Таблице 1 знаки `=` и числа вынесены за пределы `$...$` (`$\kappa$=34.7`, `$c$=0.25`, `$\max|\Delta f|$=0`, `$\pm$0.36pp`).
  - `main.tex:200`: `\{0..2\}` и `\{0..4\}` вместо `\{0, 1, 2\}` / `\{0, \dots, 4\}`.
  - Языковые правки: строка 34 (`over continuous` → `over continuous STR`), строка 91 (`all runs executed` → `all runs were executed`), строка 182 (`Spectrum-vs.-Orientation` → `Spectrum vs.\ Orientation`).
- **Предлагаемое исправление:** Внести перечисленные точечные замены в `main.tex`.
- **Критерий закрытия:** Все 7 мест исправлены и проверены на пересобранном PDF.

#### `ED-F-0009` — Короткие последние строки абзацев (< 50% ширины колонки) в диагностическом PDF | 🟡 NONCRITICAL (`noncritical`, `supported`, `is_new_this_run: false`)
- **Где:** Диагностический производный PDF (`work/Editorial/build_test_patched/main.pdf`), 13 мест на стр. 1–7 (подробная разбивка в Таблице 2, раздел 5.2).
- **Проблема:** Согласно правилу п. 5.1 `Editorial.md`, последняя строка прозаического абзаца или подписи должна занимать не менее 50% доступной ширины блока. В диагностическом PDF выявлены 13 нарушений, включая экстремально короткие висячие окончания: `cature:` (~7%, стр. 3, `main.tex:182`), `plasticity.` (~9%, стр. 6, `main.tex:178`), `(1−s_1)g_1/σ_1.` (~12%, стр. 3, `main.tex:82`), `tinual training.` (~16%, стр. 4, `main.tex:186`), `oracle boundaries.` (~17%, стр. 6, `main.tex:171`), а также строки с заполнением 24–45% на стр. 1, 2, 3, 4, 7.
- **Оговорка по уверенности:** Статус `supported`, т.к. перенос строк измерен на диагностическом PDF (оригинал не компилируется) и изменится при переходе на шаблон целевой конференции.
- **Предлагаемое исправление:** После перехода на финальный шаблон конференции локально сжать формулировки в проблемных абзацах на 1–3 слова (например, в `main.tex:182` заменить `with nuance rather than a single-cause caricature:` на `with nuance rather than a single-cause view:`; в `main.tex:178` сократить `preserve nontrivial plasticity.` до `retain nontrivial plasticity.` или убрать одно лишнее слово в предыдущей строке).
- **Критерий закрытия:** Повторная проверка всех страниц финального PDF подачи подтверждает заполнение ≥ 50% последних строк прозаических абзацев и подписей.

---

## 7. Проверка прошлых находок домена

Не применимо: текущий аудит выполняется в режиме `initial` (`previous_run_ids: []`), предшествующих находок ToughAIPaperReviewer нет.

---

## 8. Неподтверждённые вопросы, ограничения и неприменимые пункты

1. **Неуказанная целевая площадка (`ED-OBJ-0001`):** конкретная конференция, год и трек не заданы в `manifest.md`, поэтому формальные правила шаблона, лимита страниц и обязательного чек-листа оставлены в статусе `partial` / `not_applicable` до выбора площадки.
2. **Отсутствие скомпилированного PDF подачи (`ED-OBJ-0002`, `ED-OBJ-0016`):** оригинальный `main.tex` не компилируется (`main.tex:35`), поэтому проверка вёрстки, переносов, правила 50% последней строки (`ED-F-0009`) и слоя аннотаций итогового `main.pdf` выполнена по диагностическому производному PDF и должна быть повторена на финальном PDF после исправления `main.tex:35` и перехода на шаблон конференции.
3. **Внешняя доступность GitHub-репозитория:** URL `https://github.com/keeendaaa/saphir-intensive-neural-plasticity` не открывался по сети (не требуется, поскольку сама ссылка в `main.tex:200` и совпадение с `git remote origin` уже однозначно подтверждают критическую утечку анонимности).

---

## 9. Кросс-доменные вопросы и наблюдения

- **Для Practice (`03_Practice.md`):**
  1. На Рисунке 3 (`fig2_temporal_complementarity.png`, панель a) столбец `AdamO (λ=0.01)` для `All 35 epochs (Continuous)` подписан **`0.79`**, тогда как в Таблице 2 (`main.tex:153`) для `AdamO (λ=0.01, all ep.)` указано Last-5 = **`0.845`** (и Mean = `0.846`). Просим проверить расхождение между графиком и таблицей по сырым логам.
  2. В подписи к Рисунку 4 (`main.tex:178`) указано: `Adam does not lose plasticity (0.726), Muon degrades by -6.1 pp (0.672)`, однако `0.672 - 0.726 = -0.054` (**`-5.4` pp**, а не `-6.1` pp). Просим проверить арифметику.
- **Для Reproducibility (`04_Reproducibility.md`):**
  - Координация по анонимности кода (п. 2.1.1 `Editorial.md`): все 4 `.py` скрипта и 4 `*_summary.txt` в `experiments/` чисты, однако `experiments/codex_brief.md` и ссылка в `main.tex:200` (`keeendaaa/saphir-intensive-neural-plasticity`) нарушают анонимность. Единая критическая карточка `ED-F-0001` заведена в домене Editorial во избежание дублирования.
- **Для Literature (`05_Literature.md`):**
  - Запись `kastner2026singularclip` (`references.bib:1–7`) содержит усечённый список авторов `Kastner, et al.` и идентификатор `arXiv:2608.18319` (а `rosseau2026adamo` — `arXiv:2606.09762`); Editorial зафиксировал дефект форматирования BibTeX (`ED-F-0006`), а проверку существования и точности метаданных публикаций передаёт в Literature.
- **Для Narrative (`06_Narrative.md`) и Notation (`07_Notation.md`):**
  - Пустые подразделы `5.1`–`5.3` (`ED-F-0003`) и неопределённые внутренние коды `Topic 1`, `P0`, `H1`–`H11`, `Round 1–4` (`ED-F-0007`) также затрагивают связность повествования и согласованность терминологии; карточки заведены в Editorial без дублирования.

---

## 10. Ссылки на рабочие материалы

- Машиночитаемый реестр объектов: [work/Editorial/objects.json](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/objects.json)
- Лог неудачной сборки оригинального `main.tex`: [work/Editorial/build_test/main.log](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test/main.log)
- Диагностическая сборка (с единственной правкой `&` → `\&` в строке 35): [work/Editorial/build_test_patched/main.pdf](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test_patched/main.pdf), [main.log](file:///Users/kenda/dev/saphit_a*/Audit_Results/20261216-2255/work/Editorial/build_test_patched/main.log) и рендеры страниц `work/Editorial/build_test_patched/pages/page_01.png`–`page_07.png`.
- История доработок при приёмке: первичный выпуск отчёта (доработки не запрашивались).
