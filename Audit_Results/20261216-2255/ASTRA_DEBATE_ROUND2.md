# AC follow-up — Round 5

**Вердикт: Round 5 существенно усиливает статью.** У вас появился гораздо более интересный результат, чем первоначальный тезис про prevention vs. recovery. Теперь можно показать, **при каких состояниях сети spectral gradient preconditioning восстанавливает plasticity и где проходит граница его применимости.**

Моя оценка как условного AC — **7.5/10 сейчас, потенциал 8–8.5/10 после устранения двух методологических проблем**.

Я прочитал `round5_timing_summary.txt`, Round 4 summary, реализации обоих экспериментов, plotting script и текущий `main.tex`. Нашёл существенное расхождение между формулой STR и кодом Round 5. Ниже объясню. Исходный `OnePage_v05.ipynb` и per-seed JSON локально отсутствуют, Google Drive отключён, поэтому Part G и утверждение про конкретный collapsed seed рассматриваю по предоставленным вами данным.

---

## 1. Павленко — прав ли он насчёт Fresh?

**Математически старт Fresh корректен. Претензия к наглядности и идентифицируемости эксперимента обоснована.**

### Почему Fresh начинает с 2.30

Для независимых равномерных random labels на 10 классах при фиксированном predictive distribution \(p\):

\[
\mathbb E_y[\mathrm{CE}(p,y)]
=\ln 10+D_{\mathrm{KL}}(U_{10}\Vert p)
\geq \ln 10.
\]

При этом

\[
\mathbb E_y[\mathrm{Accuracy}]=10\%.
\]

Это даёт принципиально важную интерпретацию:

| Model | Initial CE | Expected accuracy | Интерпретация |
|---|---:|---:|---|
| Fresh shallow | 2.37 | 10% | Почти uniform predictions |
| Fresh deep | 2.31 | 10% | Почти uniform predictions |
| Aged shallow | 3.46 | 10% | Более концентрированные predictions |
| Clip-NM shallow | 6.53 | 10% | Сильная overconfidence |
| Rot-Both shallow | 14.05 | 10% | Экстремальная overconfidence |
| Aged deep | 2.30 | 10% | Совместимо с collapsed representation |

**Одинаковая chance accuracy допускает совершенно разный CE.** У Cross-Entropy вообще нет конечной верхней границы.

Кроме того, Fresh должен возвращаться к chance **при начале каждой новой независимой задачи**, если его заново инициализируют. Внутри одной задачи \(T+1\) на протяжении 35 epochs он должен обучаться. Повторный reset каждую эпоху разрушил бы смысл probe.

### Реальная проблема — classifier head

Проверил `run_topic1_factorial.py`. В shallow архитектуре classifier — `fc2`, в deep — `fc3`. При `Rot-Both` и `Clip-NM` вмешательство применяется к hidden weights, classifier сохраняется.

Это **легитимный дизайн** для вопроса:

> Насколько восстановится способность всей aged network обучаться после вмешательства в hidden layers?

Однако есть confound для более сильного вывода о механизме. Изменение hidden representation при сохранении старого classifier меняет совместимость features с readout, распределение logits и начальные gradients.

Поэтому CE = 14.05 правдоподобно объясняется взаимодействием rotated features и aged head. Приписывать весь эффект исключительно head пока рано.

### Что действительно настораживает AC

Обнаружил дополнительное несовпадение протоколов:

- Round 4 shallow RL использует **100 tasks × 10 epochs, bs=512, 2048 samples**.
- Plot показывает **30 tasks × 35 epochs, 3 seeds** согласно legend и массивам.
- Round 4 deep RL использует 30 tasks × 35 epochs, bs=256.
- Plotting script содержит захардкоженные loss arrays и записывает их в JSON. Воспроизвести training protocol из него нельзя.

Таким образом, эту картинку нельзя без дополнительной проверки выдавать за визуализацию именно Round 4 factorial experiment.

### Как исправить figure

Сделать **2×2 figure**:

| | Shallow LN→ReLU | Deep Plain ReLU |
|---|---|---|
| **Training accuracy** | 0–100%, chance = 10% | 0–100%, chance = 10% |
| **Cross-Entropy** | Log-scale, включая 14.05 | Log-scale, включая 3.45 |

Обязательно обозначить `Epoch 0 = before any probe update`, измерить реальную accuracy на epoch 0 и показывать одинаковые checkpoints, seeds и minibatch orders для обеих метрик. Сейчас обе панели обрезают часть initial CE.

**Head-reset ablation я бы поставил в обязательные.** Для `Aged`, `Rot-Both`, `Clip-NM`, `White` сравнить retained head и одинаковый freshly initialized head внутри каждого seed. Добавить Fresh reference, initial logit RMS, entropy и online/final accuracy.

Если преимущество rotation сохраняется после head reset, аргумент о hidden representation становится гораздо сильнее.

### Готовый ответ Степану

> Степан, здесь по оси X показаны 35 эпох одной новой задачи с random labels. Fresh инициализируется перед нулевой эпохой и дальше обучается. Для 10 классов chance accuracy составляет 10%, а Cross-Entropy при равномерных predictions — ln(10) ≈ 2.30. Поэтому Fresh стартует именно там.
>
> У aged моделей мы сохраняли classifier head и меняли hidden weights. После rotation это может давать очень уверенные ошибочные predictions и loss вплоть до 14 при той же chance accuracy. На текущем графике эти значения обрезаны, поэтому дизайн действительно читается неоднозначно.
>
> Добавим accuracy рядом с loss, покажем полный диапазон и проверим отдельный контроль с reset classifier head, чтобы отделить эффект hidden representation от несовместимости со старым readout.

---

## 2. Round 5 — насколько это меняет научный тезис?

### 2.1. Старый тезис необходимо переписать

В текущем `main.tex`, Discussion, буквально написано:

> Standalone STR cannot revive already-dead ReLUs.

**Round 5 опровергает это утверждение.**

Новый результат гораздо содержательнее.

| Age | Initial L1 dead | Adam online | STR online | AdamO online | Hybrid online |
|---|---:|---:|---:|---:|---:|
| 0 | 0% | 69.68 | 68.76 | 69.65 | 68.86 |
| 5 | 75.9% | 17.22 | **61.64** | 67.09 | **71.51** |
| 15 | 99.5% | 12.01 | 43.59 | 67.66 | **69.95** |
| 30 | 99.6% | 12.01 | 42.28 | 67.02 | **68.16** |

Round 5, 5 paired seeds. Все значения accuracy в процентах.

Особенно убедительны paired contrasts:

| Age | STR − Adam, online | Hybrid − AdamO, online |
|---|---:|---:|
| 0 | −0.92 ± 1.19 | −0.79 ± 1.37 |
| 5 | **+44.42 ± 4.37** | **+4.42 ± 1.05** |
| 15 | +31.58 ± 22.01 | **+2.29 ± 1.69** |
| 30 | +30.27 ± 21.38 | +1.14 ± 1.62 |

Единицы — pp, 95% paired t-CI.

Главный результат — **state-dependent recovery**. На Fresh убедительного выигрыша нет. На partially collapsed checkpoint эффект огромный. При near-total collapse standalone STR становится нестабильным.

### 2.2. Почему STR вообще может оживлять dead ReLUs

Пусть \(G=\nabla_W\mathcal L\). Для dead neuron \(i\) первой ReLU layer:

\[
G_{i,:}=0.
\]

При reset Adam state и отсутствии дополнительных updates обычный Adam не сдвинет эту строку.

Теперь рассмотрим STR. Для квадратной full-rank матрицы:

\[
\widetilde G=U\operatorname{diag}(s)U^\top G=MG.
\]

Тогда

\[
\widetilde G_{i,:}
=\sum_{j\ne i}M_{ij}G_{j,:}.
\]

Даже при \(G_{i,:}=0\) результат может быть ненулевым благодаря off-diagonal mixing.

**В этом и состоит потенциально наиболее интересный механизм работы STR.** Обновления активных neurons могут переноситься на входящие веса dead neurons.

Для rectangular layer присутствует дополнительная right projection, которую я разберу ниже.

Если же весь layer gradient равен нулю:

\[
G=0\quad\Longrightarrow\quad\widetilde G=0.
\]

AdamO имеет независимый от task gradient update. Например, для широкой матрицы:

\[
W\leftarrow W-4\eta\lambda(WW^\top-I)W.
\]

Он способен изменить weights даже при нулевом task gradient.

Это хорошая механистическая основа для Hybrid.

**Но как AC я бы потребовал аккуратности в трёх формулировках.**

- \(G\ne0\) — необходимое условие для ненулевой STR correction, но недостаточное для revival. Mixing может оказаться слабым, а neuron может остаться ниже ReLU threshold.
- AdamO предоставляет возможность выхода из collapsed state. Гарантии revival нет, например, orthogonality gradient тоже может быть нулевым.
- Один collapsed seed на пяти seeds пока недостаточен для утверждения о строгой phase transition. Корректнее написать *evidence of a failure boundary near complete layer death*.

Также `rev@5` в коде означает, что исходно dead neuron активен хотя бы на одном из 2000 примеров на snapshot epoch 5. Это корректная operational definition, но она ещё не доказывает устойчивое функциональное восстановление neuron.

### 2.3. Главная методологическая находка — Round 4 и Round 5 используют разные STR

**Это мой главный blocker перед submission.**

В `main.tex` и [Round 4 implementation](experiments/run_topic1_factorial.py#L85) записано:

\[
G_{\mathrm{res}}
=G+U(D-I)U^\top GVV^\top.
\]

В [Round 5 implementation](experiments/run_round5_timing.py#L105) и Part E фактически используется:

\[
G_{\mathrm{proj}}
=UDU^\top GVV^\top.
\]

Для квадратной full-rank матрицы они совпадают. Для первого слоя \(256\times784\), при reduced SVD:

\[
G_{\mathrm{res}}-G_{\mathrm{proj}}
=G(I-VV^\top).
\]

Round 5 отбрасывает компоненту gradient вне текущего row space. Более того, при \(\alpha=0\) эта реализация всё равно изменяет gradient!

Есть и дополнительные различия:

| | Round 4 deep RL | Round 5 probe |
|---|---|---|
| STR | Residual | Projected |
| \(\alpha\) | 2 | 1 |
| Batch size | 256 | 64 |
| Steps за 5 epochs | 40 | 160 |
| Intervention | Hidden layers | Hidden layers |

Поэтому расхождение результатов Round 4 и Round 5 при \(t=30\) нельзя полностью объяснить состоянием сети. Изменилось сразу несколько факторов.

**Минимальный решающий контроль** на одинаковых checkpoints \(t=5,30\):

1. Adam.
2. Projection-only, \(G VV^\top\).
3. Residual STR, \(\alpha=1\).
4. Projected STR, \(\alpha=1\).
5. Projected STR с занулением transformed gradient у исходно dead L1 rows.

Последний контроль особенно ценен. Если после блокировки cross-neuron updates revival исчезает, вы получаете гораздо более прямое свидетельство заявленного механизма.

### 2.4. Hybrid — complementarity или synergy?

Здесь есть тонкий статистический момент.

В вашей собственной сводке при \(t=5\):

\[
I=\Delta_{\mathrm{STR|AO}}-\Delta_{\mathrm{STR}}
=-40.00\pm4.46\ \mathrm{pp}.
\]

Это **отрицательный factorial interaction на additive accuracy scale**.

Поэтому я бы убрал утверждение о положительной statistical synergy. Высокая accuracy AdamO оставляет меньше пространства для дополнительного улучшения, а оба метода решают частично пересекающиеся проблемы.

Зато можно уверенно защищать **incremental benefit and temporal complementarity**:

- STR самостоятельно восстанавливает substantial plasticity.
- AdamO обеспечивает более устойчивое recovery при extreme collapse.
- Hybrid улучшает online accuracy поверх AdamO на \(t=5\) и \(t=15\) по nominal paired CI.
- На \(t=30\) дополнительный выигрыш пока статистически неубедителен.

### 2.5. Part E — лучший результат для practical contribution

| Method | Last-5 accuracy | Dead | Mean \(\kappa\) |
|---|---:|---:|---:|
| Adam | 10.86 ± 0.08 | 56.4% | 2948.2 |
| STR_all | 55.59 ± 1.63 | 8.6% | 437.5 |
| STR_f5 | **65.60 ± 2.33** | 0.7% | 758.2 |
| AdamO_f5 | 37.07 ± 5.27 | 22.1% | 12740.8 |
| AdamO_all | 87.05 ± 2.52 | 0.4% | 435.0 |
| **Hybrid_f5** | **91.85 ± 0.32** | **0.0%** | **144.2** |

Здесь ± означает sample SD по трём seeds, в отличие от Round 5 probe с 95% CI.

Три вывода:

- STR выигрывает от ограничения transition window на **10.01 pp**.
- AdamO выигрывает от continuous application на **49.98 pp**.
- Hybrid превосходит AdamO_all на **4.80 pp**, observed SD меньше примерно в 7.9 раза.

Последний результат стоит подавать как descriptive evidence при \(n=3\). Для заявления о стабильности нужны дополнительные seeds.

Особенно интересно, что `STR_all` имеет **лучшую conditioning**, чем `STR_f5`, при существенно худшей accuracy. Это независимая поддержка центрального тезиса Round 4 о недостаточности \(\kappa\).

Part E следует отделить от intervention probe. Здесь bs=256, обрабатываются все три matrix layers, Adam state переносится между tasks, а Last-5 означает среднюю final training accuracy последних пяти задач.

### 2.6. Part G — существенное улучшение теоретической части

Корректное sign-free условие превосходства STR над SGD по first-order изменению \(\log\kappa\):

\[
\boxed{
\frac{(s_1-1)g_1}{\sigma_1}>
\frac{(s_r-1)g_r}{\sigma_r}
}
\]

Оно предсказывает

\[
\Delta\log\kappa_{\mathrm{STR}}
-\Delta\log\kappa_{\mathrm{SGD}}<0
\]

в first-order approximation при simple positive singular values и актуальном SVD.

Критически важно проверить, что в notebook под `actual` действительно понимается эта **разность двух counterfactual updates**. Для абсолютного уменьшения \(\log\kappa\) у STR условие другое:

\[
\frac{s_1g_1}{\sigma_1}>
\frac{s_rg_r}{\sigma_r}.
\]

Если teammate сравнивал именно counterfactual difference, результат **177/180 = 98.3% sign agreement** превосходно подходит для Proposition 1.

Причём частота отрицательного эффекта около 47% делает историю интереснее. Теория предсказывает и полезные, и неблагоприятные шаги. Это поддерживает идею conditional intervention.

Старое `92.7%` в статье нужно отделить от новой метрики. Частота выполнения условия и accuracy предсказания его результата — разные величины.

---

## 3. Frozen-basis STR — идея teammate #3

**Мой голос — тестировать. Приоритет сразу после исправления STR implementation и head-reset control.**

Предложенная версия:

\[
W_0=U_0\Sigma_0V_0^\top,
\]

\[
\widetilde G_e
=U_0D_0U_0^\top G_eV_0V_0^\top,
\qquad e=1,\ldots,5.
\]

Это естественный эксперимент для проверки того, насколько полезна геометрия aged checkpoint сама по себе.

### Почему идея сильная

| Свойство | Epoch-cached | Frozen |
|---|---:|---:|
| SVD на layer за transition | 5 | 1 |
| Снижение количества SVD | — | **80%** |
| Отслеживание evolving geometry | Да | Нет |
| Изоляция initial basis | Нет | Да |
| Возможность precompute постоянного operator | Частичная | Да |

При этом **5× fewer SVDs не означает 5× wall-clock speedup**. Forward, backward, Adam и matrix multiplications сохраняются.

### Может ли revival разрушить frozen basis?

Да, но сама цифра 75% revival ничего не доказывает о скорости rotation. ReLU neuron может пересечь threshold даже при небольшом изменении weights.

Есть две конкурирующие гипотезы:

**H1 — Initial geometry is sufficient.** Первичный mixing открывает путь для восстановления, после чего сеть обучается самостоятельно. Frozen STR сохраняет почти весь benefit.

**H2 — Adaptive geometry matters.** После первых epochs меняются singular directions и relative spectral scales. Старый preconditioner начинает усиливать нерелевантные directions.

Особенно важно, что в projected implementation замораживается также row-space projector \(V_0V_0^\top\). Следовательно, frozen experiment одновременно тестирует basis staleness и ограничение пространства gradient.

### Минимальный эксперимент

На тех же пяти paired seeds, checkpoint ages \(t=5,15,30\):

| Branch | Зачем |
|---|---|
| STR_epoch | Текущий reference |
| STR_frozen | Проверка initial geometry |
| Hybrid_epoch | Текущий practical reference |
| Hybrid_frozen | Проверка дешёвого Hybrid |

Логировать online, final, rev@1, rev@5, wall-clock и drift.

Для drift лучше сравнивать действующие operators на одном текущем gradient:

\[
d_e=
\frac{\|\mathcal P_e(G_e)-\mathcal P_0(G_e)\|_F}
{\|\mathcal P_e(G_e)\|_F+\varepsilon}.
\]

Дополнительно — cosine similarity между двумя transformed gradients и principal angles для top/bottom singular subspaces. Сравнение отдельных singular vectors ненадёжно из-за sign ambiguity и почти вырожденных singular values.

Практический критерий можно заранее установить как non-inferiority margin в 1 pp online accuracy с paired CI.

**Любой исход полезен для статьи.**

- Frozen сопоставим — получаете более дешёвый алгоритм и свидетельство достаточности initial geometry.
- Frozen хуже — получаете свидетельство важности adaptive spectral geometry.
- Frozen работает только в Hybrid — появляется дополнительная гипотеза о стабилизирующей роли AdamO.

---

## 4. Обновлённый AC score

| Критерий | Оценка | Комментарий |
|---|---:|---|
| Novelty | 8/10 | State-dependent revival через spectral mixing |
| Empirical evidence | 8/10 | Round 4 factorial + matched Round 5 + Part E |
| Theory | 7.5/10 | При подтверждении корректной метрики Part G |
| Methodological rigor | 6/10 | Две реализации STR, head confound |
| Practical relevance | 7.5/10 | Hybrid 91.85%, сильный timing result |
| External validity | 5.5/10 | Основная mechanistic evidence пока на MNIST MLP |

**Overall — 7.5/10, Weak Accept / Accept для исследовательского трека с таким масштабом экспериментов.**

До Strong Accept мне как AC нужны согласованная реализация STR, прямой mechanism control и более надёжная статистика. Frozen basis — полезный дополнительный результат, но он не должен вытеснить эти проверки.

---

## 5. Финальный blueprint для `main.tex` — ровно пять изменений

1. **Abstract и Introduction — переписать центральный thesis.**  
   *Plasticity recovery depends jointly on representation geometry, residual gradient availability, and intervention timing.* Вынести три основных результата — Round 4 rotation при сохранении spectrum, Round 5 standalone revival 75% и Part E Hybrid 91.85%.

2. **Methodology — согласовать STR и формализовать механизм.**  
   Явно разделить residual и projected implementations либо унифицировать их экспериментально. Добавить derivation cross-neuron gradient mixing, условие \(G=0\), независимый AdamO update. Заменить Proposition 1 на sign-free comparison и после проверки notebook привести 177/180 sign agreement.

3. **Results I — сохранить Round 4 как основание статьи.**  
   Показать shallow `Rot-Both +7.16 pp` против `Clip-NM +1.96 pp`, deep `Rot-Both +65.37 pp` и function-preserving controls. Отметить, что rotation меняет функцию сети. Добавить корректную accuracy/CE figure и head-reset ablation.

4. **Results II — сделать Round 5 центральным mechanistic experiment.**  
   Построить figure по age с online accuracy, L1 revival и paired contrasts. Выделить \(t=5\), `+44.42 ± 4.37 pp` standalone и `+4.42 ± 1.05 pp` поверх AdamO. Для late collapse показать individual seeds. Удалить утверждение о невозможности standalone revival и заменить synergy на state-dependent complementarity.

5. **Results III, Discussion и Conclusion — завершить Part E.**  
   Привести unified timing table с `+10.01`, `+49.98`, `+4.80 pp`, разделить SD и CI, подчеркнуть различие continual и probe protocols. Frozen basis включить как ablation при наличии результатов, иначе оставить в Future Work. Сохранить ограничения CNN, small-seed evaluation и random-label memorization.

---

**Мой главный совет команде:** сейчас strongest contribution — связь между spectral geometry и доступностью gradient для восстановления dead units. Если вы экспериментально изолируете cross-neuron mixing от простой projection, получится значительно более убедительная mechanistic paper. Именно на этот контроль я бы потратил следующий GPU budget.
Reading additional input from stdin...
