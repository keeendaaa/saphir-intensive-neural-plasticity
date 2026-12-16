# Вердикт AC: у нас есть хорошая научная работа, но мы пока продаём её неправильно

Я прочитал оба отчёта, `main.tex` на `02b48dd` и дополнительно сверил ключевые утверждения с четырьмя экспериментальными скриптами и сохранёнными сводками результатов.

**Мой главный тезис — самая сильная часть SAPFIR сегодня заключается в экспериментальном исследовании механизмов plasticity loss. STR занимает второе место.** Сейчас статья пытается одновременно продать фундаментальное открытие, новый оптимизатор, теорию и победу над конкурентами. Именно это делает её уязвимой.

Я бы перевернул иерархию вкладов.

---

# 1. Triage десяти Critical Issues

С твоей позицией согласен примерно на 90%.

**Обязательных новых GPU-запусков для исправления всех десяти Critical Issues — ноль.** Однако некоторые исправления потребуют отказаться от части научных претензий.

| Issue | Решение | GPU | Мой вердикт |
|---|---|---|---|
| `0001` | Удалить 92.7%, 49×, исправить диагностический код | $0 | Drop |
| `0002` | Строгие assumptions и Appendix proofs | $0 | Fix |
| `0003` | Убрать Muon из основного сравнения, переименовать в Appendix | $0 | Drop + disclose |
| `0004` | Полная матрица online/final, включая отрицательные результаты | $0 | **Повысить до центрального результата** |
| `0005` | Развести per-step и cached SVD, пересобрать таблицы | $0 | Fix + narrow claim |
| `0006` | Уточнить реализации ReDo/ReGraMa, снять SOTA claims | $0 | Частично снимает научное возражение |
| `0007` | Развести post-hoc clipping и continual SingularClip | $0 | Reframe |
| `0008` | Разделить Mean, Last-5, raw pp и recovery | $0 | Fix |
| `0009` | Полная анонимизация submission package | $0 | Fix |
| `0010` | Исправить `\&`, пересобрать и проверить PDF | $0 | Fix |

### Где я с тобой спорю

**`ISSUE-0006` нельзя полностью закрыть текстом, если мы сохраняем амбиции algorithm paper.**

Рецензент совершенно обоснованно спросит, насколько Hybrid конкурентоспособен относительно полноценных CBP, NaP, ReDo и современных spectral baselines.

Фраза в Limitations не превращает слабый baseline в сильный.

Но для mechanistic paper это возражение существенно слабее. Основными сравнениями становятся контролируемые вмешательства, AdamO, STR, norm-matched и shuffled controls.

Поэтому я предлагаю изменить позиционирование статьи уже сейчас.

### Ещё три замечания, которые я бы повысил до Critical

- **`0016` — статистика.** Показывать `+64.9% ±1.16pp` некорректно, поскольку CI относится к raw accuracy difference.
- **`0023` — пустой Results.** Сейчас научная аргументация фактически спрятана в captions.
- **`0027` — prevention versus recovery.** Это центральный интеллектуальный вопрос всей статьи.

Есть и дополнительная проблема, которую аудит недооценил. В `run_topic1_factorial.py:300–302` для Random-Label используется:

```python
Xp_ev, yp_ev = Xp_tr, yp_tr
```

Следовательно, `final` на Random-Label — **final training accuracy / memorization**, а на Permuted MNIST — **final test accuracy**.

В новой таблице необходимо явно разделить эти показатели.

---

# 2. Proposition 1 и Proposition 2

## Proposition 1 — удалить 92.7% без сожалений

Я против 30-секундного rerun в предложенном виде.

Даже если исправленный результат окажется прекрасным, допустим 96%, остаётся более фундаментальная проблема:

- теорема описывает SGD;
- реальные эксперименты используют Adam;
- для cached SVD используются устаревающие singular vectors;
- в Hybrid дополнительно действует AdamO.

Исправленная проверка знаков подтвердит локальное условие для гипотетического SGD update. Связь с реальной динамикой Hybrid останется открытой.

Зачем создавать дополнительную точку атаки?

### Предлагаю следующую формулировку

**Proposition 1 (First-order effect of STR on spectral conditioning).**

Пусть \(W\in\mathbb R^{m\times n}\) имеет полный ранг \(r=\min(m,n)\), положительные простые singular values и

\[
\kappa(W)=\frac{\sigma_1}{\sigma_r},
\qquad
g_k=u_k^\top Gv_k.
\]

Для STR, вычисленного в текущем singular basis, определим

\[
W_{\mathrm{STR}}=W-\eta G_{\mathrm{STR}},
\qquad
W_{\mathrm{SGD}}=W-\eta G.
\]

Тогда

\[
\begin{aligned}
&\log\kappa(W_{\mathrm{STR}})
-\log\kappa(W_{\mathrm{SGD}})\\
&=\eta\left[
(1-s_1)\frac{g_1}{\sigma_1}
+(s_r-1)\frac{g_r}{\sigma_r}
\right]+O(\eta^2).
\end{aligned}
\]

При \(g_1\geq0,\ g_r<0\) STR обеспечивает строго большее уменьшение \(\log\kappa\) **to first order in \(\eta\)** тогда и только тогда, когда

\[
\boxed{
(s_r-1)\frac{-g_r}{\sigma_r}
>
(1-s_1)\frac{g_1}{\sigma_1}
}
\]

### Appendix proof

Из стандартной perturbation formula для простых singular values:

\[
\sigma_k(W+\eta E)
=\sigma_k(W)+\eta u_k^\top Ev_k+O(\eta^2).
\]

Поскольку

\[
u_k^\top G_{\mathrm{STR}}v_k=s_kg_k,
\]

получаем

\[
\log\sigma_k(W_{\mathrm{STR}})
=\log\sigma_k(W)-\eta\frac{s_kg_k}{\sigma_k}
+O(\eta^2).
\]

Вычитаем выражения для \(k=1,r\), затем соответствующее выражение для SGD. Получаем заявленное условие. \(\square\)

Чисто, корректно, достаточно.

**Обязательно добавить сразу после Proposition:**

> This result characterizes an instantaneous SGD direction in the current singular basis. It does not imply monotonic conditioning improvement under Adam, cached decompositions, or hybrid updates.

Так мы заранее закрываем очевидное возражение.

---

## Proposition 2 — я бы понизил до Lemma

Текущая Proposition 2 математически слабая. Она практически утверждает, что switching лучше continuous STR тогда, когда итоговый loss меньше.

Уточнение assumptions исправит корректность, но научная ценность останется ограниченной.

Здесь есть возможность получить более содержательный результат за $0.

Пусть

\[
L(e)=\frac12e^\top He,\qquad H\succeq0,
\]

а фиксированный симметричный положительно определённый preconditioner \(P\) коммутирует с \(H\):

\[
Hq_k=h_kq_k,\qquad Pq_k=s_kq_k.
\]

Для \(h_k>0\) потребуем

\[
0<\eta h_k<2,\qquad
0<\eta s_kh_k<2.
\]

Оба условия нужны для устойчивости обеих сравниваемых динамик.

После первых \(K\) шагов preconditioned GD:

\[
e_{k,K}=(1-\eta s_kh_k)^Ke_{k,0}.
\]

Для оставшихся \(M=T-K\) шагов:

\[
L_{\mathrm{off}}-L_{\mathrm{on}}
=
\frac12\sum_k h_ke_{k,K}^2
\left[
(1-\eta h_k)^{2M}
-
(1-\eta s_kh_k)^{2M}
\right].
\]

### А теперь содержательная часть

В non-oscillatory regime

\[
0<\eta h_k,\eta s_kh_k<1
\]

получаем:

- \(s_k>1\) — continuous preconditioning выгоднее для данной моды;
- \(s_k<1\) — switching off выгоднее для данной моды.

Следовательно, если amplified modes быстро теряют residual error, а оставшаяся ошибка концентрируется в suppressed modes, отключение preconditioner становится выгодным.

Это уже даёт проверяемую механистическую интерпретацию temporal switching.

Но я бы честно написал:

> The model illustrates how transient preconditioning can be beneficial when residual error shifts toward suppressed modes. Whether this redistribution occurs in nonlinear networks remains an empirical question.

Связь между singular basis весов и eigenbasis Hessian у нас пока не установлена.

**Обе Proposition я бы оставил в Appendix. В основном тексте — один абзац с intuition. C3 как самостоятельный theoretical contribution убрал бы.**

---

# 3. Muon и SingularClip

## Muon — убрать из Fig. 3

Здесь мой выбор однозначный.

**Убрать из основного рисунка, сохранить в supplementary под именем `NS-Adam`.**

Причины:

1. NS-Adam не нужен для проверки основной гипотезы статьи.
2. Его присутствие отвлекает внимание от реальной проблемы CIFAR-10.
3. Нестандартный baseline без tuning создаёт впечатление strawman.
4. Даже корректно реализованный Muon не закроет главную дыру в механистической аргументации.

В supplementary достаточно написать:

> We additionally evaluated an exploratory variant applying Newton–Schulz iterations to raw matrix gradients before Adam. We denote this variant NS-Adam and do not interpret its performance as evidence about canonical Muon.

Сохранить его результаты важно для прозрачности.

### Какой должна стать Fig. 3

| Method | CIFAR Label-Shuffled Last-3 | CIFAR Random-Label Last-3 |
|---|---:|---:|
| Adam | 0.726 | ≈0.107 |
| AdamO | 0.743 | 0.357 ± 0.016 |
| STR | По логам | ≈0.107 |
| Hybrid | 0.741 | 0.472 ± 0.301 |
| Hybrid-NM | По логам | 0.375 ± 0.211 |

Главный вывод здесь — **external validity remains inconclusive**.

Особенно учитывая, что на Random-Label CIFAR-10 Mean Acc у Hybrid составляет 0.428 против 0.482 у AdamO.

Попытка продать этот результат как успешный transfer будет работать против нас.

## SingularClip — согласен, но формулировку сделал бы ещё точнее

Предлагаю название:

**`Clip-NM — norm-matched post-hoc spectral clipping`**

И следующий текст:

> Motivated by the spectral hypothesis underlying SingularClip, we construct a one-shot, Frobenius-norm-matched clipping intervention on aged checkpoints. This intervention isolates the effect of modifying singular values at fixed singular vectors and weight norm. It does not evaluate the continual SingularClip training algorithm.

Убрать `3.7× better than SingularClip` везде.

Более того, я бы вообще отказался от множителя 3.7×. Намного убедительнее показать абсолютный контраст:

\[
\Delta A_{\mathrm{Rot}}=+7.16\text{ pp},
\qquad
\Delta A_{\mathrm{Clip}}=+1.96\text{ pp}.
\]

Разница составляет **5.20 pp online accuracy** при одинаковом aged checkpoint.

Это сильный результат сам по себе.

---

# 4. Единый narrative — здесь находится потенциальная A* работа

Я бы отверг обе предложенные формулировки в их исходном виде.

### «Three distinct regimes of plasticity loss»

Интересно, но пока слишком сильно. У нас четыре экспериментальных сетапа. Мы ещё не показали, что существует именно три воспроизводимых режима, и не умеем определять режим до вмешательства.

### «Spectrum is neither necessary nor sufficient»

Логически неоднозначно. Необходимо уточнять, что именно рассматривается как необходимое или достаточное условие.

В частности, `Scale-Down` сохраняет \(\kappa\), но **меняет абсолютные singular values**. Его нельзя использовать как доказательство инвариантности полного спектра.

### Моя формулировка

> **Plasticity is a property of the interaction between the learned representation, its parameterization, and the optimization dynamics. Weight spectra alone cannot determine how readily a network adapts to a new task.**

И более острый вариант для Abstract:

> **Networks with identical singular spectra can exhibit substantially different plasticity, while functionally identical networks can differ in their ability to learn. Moreover, interventions that preserve plasticity during training need not restore it after collapse.**

Вот это я считаю центральным научным результатом SAPFIR.

Он объединяет все четыре экспериментальных раунда и не требует придумывать универсальную теорию причин деградации.

---

## 4.1. Первый результат — Fixed spectrum, different plasticity

`shallow_rl` даёт наиболее чистый контрпример чисто спектральному объяснению.

| Intervention | \(\kappa\) | Online recovery | Raw gain |
|---|---:|---:|---:|
| Aged | 34.7 | 0% | 0 pp |
| Clip-NM | 4 | +17.7% | +1.96 pp |
| White | 1 | +45.7% | +5.03 pp |
| **Rot-Both** | **34.7** | **+64.9%** | **+7.16 pp** |
| Rot-White | 1 | +62.1% | +6.84 pp |

Но мы можем извлечь из этой таблицы гораздо больше, чем сейчас извлекаем.

### Настоящий factorial analysis за $0

В статье написано \(2\times2\), но фактически взаимодействия почти не анализируются.

Определим interaction contrast:

\[
I=
A_{\mathrm{Rot+White}}
-A_{\mathrm{Rot}}
-A_{\mathrm{White}}
+A_{\mathrm{Aged}}.
\]

Для `shallow_rl` по сохранённым средним:

\[
I=6.84-7.16-5.03
=\boxed{-5.35\text{ pp}}.
\]

Для clipping:

\[
I_{\mathrm{Clip}}
=6.92-7.16-1.96
=\boxed{-2.20\text{ pp}}.
\]

Это значительно интереснее фразы «rotation beats clipping».

Мы видим сильную отрицательную non-additivity в наблюдаемых средних. Whitening даёт +5.03 pp на исходном checkpoint, но после rotation его marginal effect составляет −0.32 pp.

Это мотивирует гипотезу о перекрывающихся механизмах восстановления.

Для статистического вывода нужны paired seed-level contrasts. В доступной директории `experiments/` я нашёл агрегированные `.txt`, а скрипт сохраняет индивидуальные результаты в `/tmp/r4_*.json`. Если эти JSON не сохранились отдельно, точные paired CI для новых contrasts восстановить из summary невозможно.

Поэтому пока говорим **observed negative interaction**, без заявления статистической значимости.

И ещё одна граница: rotation меняет функцию, активации и представления. Мы доказали эффект вмешательства при фиксированном спектре. Конкретный механизм этого эффекта остаётся открытым.

---

## 4.2. Второй результат — Same function, different plasticity

**На мой взгляд, `deep_pmnist` — самый интеллектуально сильный результат всей статьи.**

Именно здесь находится наиболее интересный отрицательный результат.

| Intervention | Online ΔAcc | Final test ΔAcc | \(R_{\rm online}\) | \(R_{\rm final}\) |
|---|---:|---:|---:|---:|
| Aged-KeepOpt | +3.18 pp | +0.92 pp | +61.1% | +40.0% |
| Rot-Both | +3.66 pp | **−1.21 pp** | +70.4% | −52.6% |
| Clip-NM | +3.29 pp | −0.31 pp | +63.3% | −13.5% |
| White | **+5.38 pp** | −0.41 pp | +103.6% | −17.8% |
| **Scale-Down** | +3.92 pp | **+1.64 pp** | +75.4% | +71.3% |
| Scale-Up | −1.13 pp | −1.02 pp | −21.8% | −44.3% |

Здесь я поправлю твою интерпретацию.

**Scale-Down не доминирует по online accuracy.** White выигрывает по этой метрике. Scale-Down выигрывает по final test accuracy среди показанных вмешательств в aged model.

Именно расхождение двух рейтингов делает эксперимент ценным.

Мы одновременно показываем:

1. Быстрая адаптация на обучающих данных может сопровождаться ухудшением итоговой generalization.
2. Положительное ReLU-rescaling сохраняет исходную функцию и condition numbers, но меняет последующую обучаемость.
3. Состояние Adam само по себе объясняет заметную часть наблюдаемого разрыва.

Таким образом, появляется второй сильный тезис:

> **Recovering online adaptation and recovering final generalization are distinct experimental objectives.**

Это заслуживает отдельной панели главной Figure.

### Что нельзя утверждать

Текущий Discussion говорит, что bloated input-layer norms уменьшают effective learning rates.

Это правдоподобная интерпретация, но причинный механизм пока непосредственно не измерен. `Scale-Down` одновременно меняет масштаб двух соседних слоёв.

Я бы написал:

> The result is consistent with a layerwise effective-learning-rate explanation, although the contributions of the two rescaled layers remain unresolved.

И обязательно связал с Dinh et al., NaP и литературой по scale invariance, как рекомендует `0022`.

---

## 4.3. Третий результат — Prevention and recovery are different objectives

Рассмотрим `deep_rl`.

| Intervention | Online recovery | Final memorization recovery |
|---|---:|---:|
| Scale-Down | 0.0% | 0.0% |
| STR | 0.0% | 0.0% |
| AdamO | +39.7% | +64.2% |
| Hybrid | +57.7% | +81.7% |
| Rot-Both | +116.8% | +101.3% |
| White | +126.5% | +101.5% |

Здесь я бы добровольно вынес в основной текст неудобный факт:

**Hybrid далеко не лучший rescue intervention на collapsed checkpoint.**

White и rotation восстанавливают memorization практически полностью.

И это совершенно нормально для нашей новой статьи.

STR — gradient preconditioner. Если отсутствует информативный gradient signal, простое преобразование этого сигнала может оказаться бесполезным. Для полностью нулевого матричного градиента это следует непосредственно из определения:

\[
G=0\implies G_{\mathrm{STR}}=0.
\]

AdamO имеет дополнительный update, который может оставаться ненулевым при нулевом task gradient.

Это даёт естественную механистическую гипотезу.

Однако есть важная тонкость. STR смешивает координаты матричного градиента, поэтому нулевая строка градиента отдельного нейрона вовсе не обязана оставаться нулевой после STR.

**Мы не можем доказать фразой \(G=0\), что STR принципиально неспособен оживлять отдельные dead ReLUs.**

Кроме того, Round 4 непосредственно не логирует траекторию dead-unit revival.

Корректный вывод:

> STR alone produced no measurable recovery on the collapsed deep Random-Label checkpoints. Its positive incremental effect appeared when combined with AdamO, consistent with the hypothesis that spectral gradient amplification benefits from an independently restored learning signal.

Слово *consistent* здесь принципиально.

---

## 4.4. Как связать с continual training

Вот где я особенно не согласен с формулировкой «works preventively across tasks».

Результаты неоднородны.

| Continual setting | AdamO Last-5 | Hybrid Last-5 | Δ |
|---|---:|---:|---:|
| RL-MNIST ReLU | 84.52% | 88.48% | **+3.96 pp** |
| RL-MNIST GELU | 85.38% | 90.61% | **+5.23 pp** |
| RL-MNIST Depth-4 | 54.45% | 92.80% | **+38.35 pp** |
| RL-MNIST Depth-6 | 52.74% | 45.18% | **−7.56 pp** |
| Permuted MNIST, \(\lambda=0.01\) | 94.12% | 93.89% | −0.23 pp |

У Depth-4 дополнительно огромная дисперсия AdamO, поэтому +38.35 pp нельзя делать главным рекламным числом.

Я бы сформулировал вклад так:

> Transition-localized STR improves continual adaptation in several Random-Label MNIST configurations, with limited additional benefit on Permuted MNIST and a reversal at greater depth.

### Есть ещё один важный confound

Между continual и probe experiments меняется сразу несколько факторов:

| | Continual Hybrid | Probe Hybrid |
|---|---|---|
| STR strength | \(\alpha=1\) в основном сравнении | \(\alpha=2\) |
| Layer scope | Hidden + head | Hidden only |
| Optimizer state | Сохраняется | Сбрасывается |
| Intervention history | На каждом переходе | Только после aging |

Следовательно, имеющиеся результаты **не изолируют causal effect prevention versus recovery**. Они мотивируют эту гипотезу.

Именно сюда я бы направил последний GPU-бюджет.

---

# 5. Venue verdict и единственный дополнительный эксперимент

## 5.1. Реалистичная оценка

Моя субъективная AC-оценка по условной десятибалльной шкале:

| Версия | Score | Вердикт |
|---|---:|---|
| Текущая `02b48dd` | 2–3/10 | Strong Reject / Reject |
| Только исправление формальных ошибок | 4/10 | Reject |
| Полный $0 rewrite с новой научной аргументацией | 5/10 | Borderline Reject |
| Сильный rewrite + убедительный mechanistic experiment | 5–6/10 | Borderline / Weak Accept territory |
| Дополнительно убедительная external validation | 6–7/10 | Реальный конкурент на main track |

Это экспертное суждение, без претензии на прогноз вероятности принятия.

### Почему сейчас Reject

Если убрать проблемы компиляции и анонимности, остаются пять научных возражений:

1. Большая часть evidence сосредоточена на MNIST MLP.
2. Слабое обоснование generality за пределами Random-Label.
3. Неизолированная связь между prevention и recovery.
4. Теория пока почти не объясняет реальные Adam experiments.
5. Сильные claims систематически превышают evidence.

При этом factorial intervention design и norm-matched/shuffled controls уже выглядят значительно выше уровня обычной студенческой экспериментальной работы.

**После хорошего $0 rewrite я бы считал работу сильной workshop submission и научно оправданной рискованной заявкой на A* main track.**

Но обещать уверенный NeurIPS/ICML acceptance за дополнительные $0.30 было бы нечестно.

---

## 5.2. Один эксперимент на оставшиеся $0.30

Мой выбор:

# Matched intervention timing experiment

**Когда STR перестаёт помогать и зависит ли это от AdamO?**

Это эксперимент, который непосредственно объединяет две половины статьи.

### Protocol

Используем существующий `deep_rl`:

- MLP `784–256–256–10`;
- plain ReLU;
- Random-Label MNIST;
- 2,000 examples;
- 35 epochs/task;
- Adam, \(\eta=10^{-3}\);
- epoch-cached SVD;
- одинаковая область слоёв;
- \(\alpha=1\), \(K=5\), \(\lambda=0.01\);
- 5 paired seeds.

Один раз состариваем Adam model для каждого seed. Сохраняем checkpoints после задач

\[
t\in\{0,5,15,30\}.
\]

Из каждого checkpoint запускаем четыре ветки с идентичными probe labels, minibatch orders и freshly reset Adam state.

| Branch | STR | AdamO |
|---|---|---|
| Adam | — | — |
| STR | First 5 epochs | — |
| AdamO | — | Continuous |
| Hybrid | First 5 epochs | Continuous |

Итого 5 aging trajectories и 80 коротких probe branches. Полное переобучение каждого checkpoint с нуля не требуется.

### Что логировать

На каждом checkpoint и после эпох 1, 5, 35:

- online accuracy;
- final memorization accuracy;
- dead-unit fraction отдельно по слоям;
- \(\|\nabla_{W_\ell}L\|_F\);
- долю изначально мёртвых нейронов, которые стали активными;
- \(\kappa(W_\ell)\).

Ключевая метрика:

\[
\Delta_{\mathrm{STR}}(t)
=A_{\mathrm{STR}}(t)-A_{\mathrm{Adam}}(t),
\]

\[
\Delta_{\mathrm{STR}\mid\mathrm{AO}}(t)
=A_{\mathrm{Hybrid}}(t)-A_{\mathrm{AdamO}}(t).
\]

А основной interaction contrast:

\[
\boxed{
I(t)=
\Delta_{\mathrm{STR}\mid\mathrm{AO}}(t)
-\Delta_{\mathrm{STR}}(t)
}
\]

Показываем индивидуальные paired seed differences и CI. Primary endpoint — online accuracy в raw pp.

### Какой результат будет научно ценным

| Наблюдение | Интерпретация |
|---|---|
| STR помогает на ранних checkpoint, затем эффект исчезает | Age-dependent efficacy |
| AdamO восстанавливает активность, после чего появляется вклад STR | Evidence в пользу conditional complementarity |
| STR не помогает ни на одном возрасте | Пересматриваем гипотезу о local transition benefit |
| STR улучшает accuracy без изменения dead-unit fraction | Dead-unit explanation недостаточна |
| Hybrid не превосходит AdamO при matched protocol | Исходный rescue claim зависит от настроек |

Это эксперимент с высокой информационной ценностью при любом исходе.

Он всё ещё не изолирует полностью cumulative prevention, поскольку не сравнивает разные истории обучения. Зато он проверяет ключевой промежуточный прогноз — меняется ли эффективность STR с возрастом checkpoint при фиксированном протоколе.

### Бюджет

По локальному `round4_topic1_factorial_summary.txt` полный `deep_rl` с пятью seeds и 19 ветками занял 243 секунды. Предложенный дизайн имеет сопоставимое число probe branches и использует общую aging trajectory для каждого seed.

Поэтому он выглядит реалистичным кандидатом на бюджет $0.30. Точная стоимость зависит от тарифа GPU, времени запуска и billing granularity. Я бы установил жёсткий лимит расходов.

**Я бы не тратил этот бюджет на Muon, проверку 92.7%, ещё один alpha sweep или одиночный ResNet seed.**

---

# 6. Конкретный roadmap переписывания

## Новый title

Мой фаворит:

> **Beyond the Spectrum: When Identical Spectra and Identical Functions Yield Different Plasticity**

Более консервативный:

> **What Determines Neural Plasticity? Controlled Interventions on Spectra, Orientations, and Parameterization**

## Новая структура

| Section | Основное содержание |
|---|---|
| 1. Introduction | Почему singular values недостаточно для предсказания plasticity |
| 2. Related Work | Spectral methods, normalization, scale invariance, neuron revival |
| 3. Experimental Framework | Aging, matched probes, interventions, metrics |
| 4. Same Spectrum, Different Plasticity | Rotation, clipping, whitening, factorial interactions |
| 5. Same Function, Different Plasticity | Scale-Down/Up, optimizer state, online versus final |
| 6. Preventing and Recovering Plasticity | STR, temporal controls, Hybrid, checkpoint age |
| 7. Boundaries of Generalization | Depth-6, PMNIST, Cyclic, CIFAR |
| 8. Discussion | Что установлено экспериментально и какие механизмы остаются гипотезами |
| Appendix | Proofs, pseudocode, complete results, hyperparameters, exploratory baselines |

## Порядок выполнения

**P0 — Integrity**

- Удалить недостоверную эмпирическую проверку Prop 1.
- Убрать Muon claims и SingularClip superiority.
- Пересобрать все таблицы непосредственно из сохранённых результатов.
- Исправить единицы, протоколы и отрицательные результаты.
- Уточнить 340 probes + 20 aging trajectories.
- Анонимизировать и исправить LaTeX.

**P1 — Scientific contribution**

- Переписать Abstract, Introduction, Results, Discussion.
- Добавить factorial interaction contrasts.
- Сделать центральный рисунок online versus final recovery.
- Добавить Appendix proofs и воспроизводимый pseudocode.
- Восстановить seed-level JSON, если они сохранились.

**P2 — Optional GPU**

- Один matched intervention timing experiment.
- Обновить narrative в соответствии с фактическим результатом.

---

# Итог

