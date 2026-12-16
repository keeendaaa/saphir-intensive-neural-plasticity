# Beyond the Spectrum: When Identical Spectra and Identical Functions Yield Different Neural Plasticity

**Авторы:** Вершинин Даниил Евгеньевич · Миронов Владимир Олегович · Щеняев Ярослав Дмитриевич  
**Трек:** SAPFIR AI Intensive · Topic 1 (*Spectrum vs. Singular-Vector Orientations in Continual Plasticity*)

> **Главный тезис:** Один лишь спектр весов ($\kappa(W) = \sigma_1/\sigma_r$) не определяет пластичность нейросети. Её совместно определяют **ориентация сингулярных векторов**, **масштаб параметризации** и **наличие остаточного градиента**. Все утверждения с точными статусами и доказательствами сведены в **[CLAIMS.md](CLAIMS.md)**.

---

## Быстрые ссылки на материалы

| Документ | Описание | Файл |
| :--- | :--- | :--- |
| **Статья (EN)** | Основная рукопись + Appendix с доказательствами | [main.pdf](SAPFIR_Paper_Overleaf/main.pdf) · [main.tex](SAPFIR_Paper_Overleaf/main.tex) |
| **Статья (RU)** | Полная русская версия в LaTeX (XeLaTeX / Tectonic) | [main_ru.pdf](SAPFIR_Paper_Overleaf/main_ru.pdf) · [main_ru.tex](SAPFIR_Paper_Overleaf/main_ru.tex) |
| **One-Pager (День 1)** | 2-страничный дизайн исследования | [SAPFIR_OnePager_Day1.pdf](SAPFIR_OnePager_Day1.pdf) · [SAPFIR_OnePager_Day1.tex](SAPFIR_OnePager_Day1.tex) |
| **Граф утверждений** | Статусы всех тезисов (✅ / 🟡 / 🔬 / ❓) и открытые узлы | [CLAIMS.md](CLAIMS.md) |
| **Лог исследования** | Хронология всех 6 раундов (~1 080+ прогонов, `$0.884`) | [RESEARCH_LOG.md](RESEARCH_LOG.md) |
| **Независимый аудит** | 8-доменный аудит ToughAIPaperReviewer + разбор Astra 6.3 | [01_Summary_Critical.pdf](Audit_Results/20261216-2255/01_Summary_Critical.pdf) · [03_Full_Report.md](Audit_Results/20261216-2255/03_Full_Report.md) |

---

## Ключевые результаты (Раунды 1–6)

1. **Одинаковый спектр — разная пластичность:** На `shallow_rl` (784–256–10 LN→ReLU) хааровские повороты `Rot-Both` с тем же плохим $\kappa = 34.7$ восстанавливают **+64.9%** (`+7.16 ± 1.16 pp`) против post-hoc клиппинга `Clip-NM` **+17.7%** (`+1.96 pp`); при одинаковом сбросе классификационной головы (`+HR`) `Rot-Both+HR` достигает **66.30%** (**97% от Fresh**, `+8.05 pp` над `Clip-NM+HR`).
2. **Одинаковая функция — разная пластичность и расхождение online vs. final:** На `deep_pmnist` точное сохраняющее функцию перемасштабирование `Scale-Down` ($\max|\Delta f| = 0.0$, неизменное $\kappa = 5{,}073$) восстанавливает **+75.4% online / +71.3% final test accuracy**, тогда как повороты и вайтнинг **ухудшают** финальный тест (`Rot-Both` −52.6%, `White` −17.8%).
3. **Механизм оживления мёртвых ReLU (STR):** При $t=5$ (75.9% мёртвых нейронов L1) один `Residual-STR` оживляет **75%** мёртвых юнитов (`62.94 ± 3.06%` online vs `Adam 17.22%`). Пятиветочный причинный нокаут (`Proj-STR-MaskDead` → `0%` оживления) доказывает, что механизм — **внедиагональное смешивание градиентов в сингулярном базисе**. Заморозка SVD с задачи $t-1$ сокращает число SVD на **80%** без потери точности.
4. **Временная комплементарность:** В едином протоколе кэширования SVD раз в эпоху `STR_f5` (`65.60%`) бьёт `STR_all` (`55.59%`, `+10.01 pp`), `AdamO_all` (`87.05%`) бьёт `AdamO_f5` (`37.07%`, `+49.98 pp`), а `Hybrid_f5` достигает **`91.85 ± 0.32%`** (`0.0%` мёртвых, $\kappa = 144.2$).

---

## Структура репозитория

```text
.
├── README.md                        # Обзор проекта и быстрые ссылки
├── CLAIMS.md                        # Граф утверждений статьи и слабые узлы
├── RESEARCH_LOG.md                  # Полная хронология экспериментов и бюджета
├── requirements.txt                 # Python-зависимости (PyTorch, NumPy, Matplotlib)
├── SAPFIR_OnePager_Day1.{tex,pdf}   # One-pager дизайна исследования (2 стр.)
├── SAPFIR_Paper_Overleaf/           # Чистая папка для Overleaf (EN + RU + fig1–fig4)
│   ├── main.tex / main.pdf
│   ├── main_ru.tex / main_ru.pdf
│   ├── references.bib
│   └── fig{1..4}_*.{pdf,png}
├── experiments/                     # Скрипты раундов 1–6, сводки и генератор графиков
│   ├── run_*.py
│   ├── *_summary.txt
│   ├── generate_all_paper_figures.py
│   └── legacy_figures/              # Архив графиков ранних раундов
├── Audit_Results/20261216-2255/     # Отчёты ToughAIPaperReviewer и дебаты Astra 6.3
└── templates/                       # Исходные шаблоны интенсива САПФИР
```

---

## Сборка LaTeX и воспроизведение графиков

```bash
# Сборка английской и русской версий статьи
cd SAPFIR_Paper_Overleaf
tectonic main.tex
tectonic main_ru.tex

# Перегенерация всех 4 графиков статьи (из корня репозитория)
pip install -r requirements.txt
python3 experiments/generate_all_paper_figures.py
```
