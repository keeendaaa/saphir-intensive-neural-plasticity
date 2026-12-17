# AC verdict — Round 7 & Round 8

**Оба раунда стоит включить в статью. Но их научная ценность существенно отличается от того, что можно подумать по leaderboard.**

Я прочитал все шесть запрошенных файлов, дополнительно проверил исходный код Part E (`run_round5_timing.py`), сводки Round 5/6, соответствующие места `main_ru.tex` и первоисточник `recos`.

Мой вердикт как AC:

| Результат | Научная ценность | Куда поместить |
|---|---|---|
| Projected vs Residual STR, разница 19.54 pp | **Очень высокая** | Main text, обязательно |
| Frozen constant vs epoch-cached f5, +13.91 pp | Высокая, есть confound | Main text с оговоркой |
| Frozen cosine при $\kappa=1512.6$ | Средняя, поддерживает T0 | Appendix B |
| Провал exponential relaxation | Высокая как negative result | Appendix B |
| `recos` vs `cos` diagnostic | Низкая | Убрать или одна фраза |
| Standalone adaptive gates | Полезный negative result | Appendix B |
| Hybrid recos, 96.27% | **Очень интересный exploratory result** | Appendix B + упоминание в Results |
| Причинное преимущество `recos` | Не установлено | Не заявлять |
| Гипотеза о noisy singular-vector chasing | Не проверена | Discussion, максимум hypothesis |

**Самая важная находка аудита — в текущем `main.tex` уже есть потенциальный Critical issue, который Round 7 сделал очевидным.** Статья определяет Residual STR как основной алгоритм, но главный continual experiment в Part E использует Projected STR. Разница между ними достигает почти 20 pp.

Это необходимо исправить независимо от того, включите ли вы новые эксперименты.

---

# 1. Round 7 — что вы действительно обнаружили

## 1.1. Почему 46.06% вместо 65.60%?

Я проверил обе реализации непосредственно в коде.

**Part E**, `run_round5_timing.py:365–366`:

```python
Gp = U.T @ G @ Vh.T
W.grad.copy_((U @ (w_s.unsqueeze(1) * Gp) @ Vh).to(W.grad.dtype))
```

Это Projected STR:

\[
\mathcal P_{\mathrm{proj}}(G)
=
U\operatorname{diag}(s)U^\top GVV^\top.
\]

**Round 7**, `run_round7_relaxed_frozen_str.py:66–68`:

```python
Gp = U.T @ G @ Vh.T
G_new = G + gamma * (U @ ((s.unsqueeze(1) - 1.0) * Gp) @ Vh)
```

При $\gamma=1$ это Residual STR:

\[
\mathcal P_{\mathrm{res}}(G)
=
G+U\operatorname{diag}(s-1)U^\top GVV^\top.
\]

Для используемой архитектуры все матрицы квадратные либо широкие, поэтому $UU^\top=I$, откуда

\[
\boxed{
\mathcal P_{\mathrm{res}}(G)
-
\mathcal P_{\mathrm{proj}}(G)
=
G(I-VV^\top)
}
\]

Это принципиально разные алгоритмы.

### Насколько существенна разница?

| Layer | Размер | Размерность отбрасываемого правого подпространства |
|---|---:|---:|
| `fc1` | $256\times784$ | $528/784=67.35\%$ |
| `fc2` | $256\times256$ | $0\%$ |
| `fc3` | $10\times256$ | $246/256=96.09\%$ |

Это доли размерности пространства. Фактическая доля энергии градиента в этих направлениях пока не измерена.

Особенно интересен `fc3`: Projected STR радикально ограничивает пространство градиентов классификатора на этапе перехода между случайными разметками. При этом Adam вследствие покоординатного масштабирования не обязан сохранять это ограничение для итогового displacement.

### Я проверил остальные условия

В Part E и Round 7 совпадают:

- архитектура $784\to256\to256\to10$;
- первые 2,000 изображений MNIST и стандартизация;
- seeds `0,1,2`;
- генерация labels через `RandomState(1000+s)`;
- Adam, learning rate, сохранение optimizer state между задачами;
- batch size 256, 30 задач по 35 эпох;
- $\alpha=1$, $\varepsilon=10^{-3}$;
- все три матричных слоя;
- epoch-cached SVD для соответствующих f5-ветвей.

Даже Adam baseline совпадает до последнего опубликованного знака.

| Method | First-5 | Mean | Last-5 | Dead | $\kappa$ |
|---|---:|---:|---:|---:|---:|
| Adam, Part E / R7 | 67.58 | 21.15 | 10.86 | 56.4% | 2948.2 |
| Projected f5 | 97.20 | 78.87 ± 1.29 | **65.60 ± 2.33** | 0.7% | 758.2 |
| Residual f5 | 91.55 | 59.23 ± 2.22 | 46.06 ± 6.21 | 5.0% | 351.6 |
| $\Delta$ Projected − Residual | +5.65 | **+19.64** | **+19.54** | −4.3 pp | +406.6 |

### AC interpretation

Это сильный сигнал **operator sensitivity**.

В рамках проверенного кода наиболее очевидное объяснение расхождения — изменение самого оператора STR. Приписывать разницу исключительно seed variance оснований мало. Для окончательной статистической проверки нужны paired per-seed результаты.

Более того, здесь есть действительно интересная научная история:

- В Control B на коротком probe при $t=5$ Residual STR слегка лучше Projected STR по online accuracy: 62.94% против 61.64%.
- Обе ветви оживляют 75% dead units.
- В continual regime Projected STR существенно лучше Residual STR.

Это показывает, что **одинаковая способность оживлять нейроны на коротком probe не гарантирует одинаковой долгосрочной пластичности**.

При этом probe и continual protocol различаются также batch size, набором слоёв и состоянием Adam. Поэтому строгий вывод о взаимодействии именно с горизонтом обучения пока преждевременен.

**Я бы включил этот результат в основной текст раньше, чем 96.27% Hybrid.** Он непосредственно уточняет механизм, изучаемый статьёй.

---

## 1.2. Действительно ли Frozen-Basis меняет знак temporal effect?

Посмотрим на полный набор результатов.

| Operator | SVD refresh | Schedule | Mean, % | Last-5, % | Dead | $\kappa$ |
|---|---|---|---:|---:|---:|---:|
| Projected | Epoch | First 5 | 78.87 ± 1.29 | **65.60 ± 2.33** | 0.7% | 758.2 |
| Projected | Epoch | All 35 | 71.87 ± 1.69 | 55.59 ± 1.63 | 8.6% | 437.5 |
| Residual | Epoch | First 5 | 59.23 ± 2.22 | 46.06 ± 6.21 | 5.0% | 351.6 |
| Residual | Frozen | Constant | **76.35 ± 4.32** | **59.97 ± 7.85** | 2.3% | 335.4 |
| Residual | Frozen | Cosine | 70.15 ± 6.27 | 58.05 ± 9.59 | 2.4% | 1512.6 |
| Residual | Frozen | Exp5 | 47.37 ± 3.08 | 30.40 ± 6.65 | 11.8% | 600.4 |

Наблюдаемые контрасты:

\[
\Delta_{\mathrm{Projected,Epoch}}
=
55.59-65.60=-10.01\text{ pp}.
\]

\[
\Delta_{\mathrm{Residual,FrozenAll-EpochF5}}
=
59.97-46.06=+13.91\text{ pp}.
\]

Кажется, что получился reversal величиной 23.92 pp.

**Заявить такой reversal как установленное взаимодействие нельзя.**

### Почему?

Факторный дизайн пока выглядит так:

| Residual STR | $K=5$ | $K=35$ |
|---|---:|---:|
| Epoch-cached | 46.06 | **Missing** |
| Frozen-basis | **Missing** | 59.97 |

Вы сравниваете диагональные ячейки.

Одновременно меняются два фактора:

1. Частота обновления SVD.
2. Продолжительность действия STR.

При сравнении с Part E меняется третий фактор — Projected vs Residual.

Данные совместимы со всеми следующими объяснениями:

- заморозка действительно помогает;
- Residual STR нуждается в более длинном окне независимо от заморозки;
- взаимодействуют оба фактора;
- один фактор помогает, а другой частично компенсирует выигрыш;
- часть разницы обусловлена seed variability.

Control C не заполняет недостающую ячейку Frozen f5, поскольку там single-probe experiment с другим протоколом.

### Что всё-таки можно утверждать?

> A frozen residual preconditioner can remain effective throughout all 35 epochs, challenging the generality of the finite-window advantage observed for epoch-cached Projected STR.

Это содержательный и защищаемый вывод.

Он ограничивает область применимости C1 в `CLAIMS.md`.

---

## 1.3. Гипотеза о noisy rotating singular vectors

Гипотеза разумная. Механизм пока не установлен.

Более того, замораживаются одновременно

\[
(U_0,s_0,V_0^\top).
\]

Поэтому даже при обнаружении чистого преимущества freezing останутся потенциальные объяснения:

- drift of singular subspaces;
- изменение самих spectral multipliers;
- изменение геометрии row-space projection;
- взаимодействие с накопленными Adam moments;
- различия в эффективных displacement norms.

Есть и математическая тонкость. Для Residual STR при близких singular values соответствующие multipliers тоже близки. Вращение singular vectors внутри почти вырожденного подпространства может слабо влиять на сам оператор.

Поэтому измерять стоит непосредственно изменение оператора, а не только углы между отдельными singular vectors.

Например,

\[
D_e=
\frac{
\|\mathcal P_e(G_e)-\mathcal P_0(G_e)\|_F
}{
\|\mathcal P_e(G_e)\|_F+\epsilon
}.
\]

Особенно для эпох 6–35, где предполагается harmful drift. Round 8 Part 1 этот интервал вообще не исследует.

**В Discussion допустимо написать:**

> One possible explanation is that reusing the task-initial preconditioner avoids harmful within-task changes in the spectral transform. Our experiments do not isolate this mechanism from changes in preconditioning duration or spectral multipliers.

Утверждение `freezing avoids chasing noisy singular vectors` в качестве установленного результата я бы отклонил.

---

## 1.4. Насколько опасна variance?

Очень.

В ваших continual experiments указаны **sample SD**, а не 95% CI.

При трёх seeds обычный marginal $t$-интервал имеет полуширину

\[
t_{0.975,2}\frac{s}{\sqrt3}
\approx 2.484s.
\]

Получаем следующие ориентировочные интервалы для средних Last-5.

| Method | Last-5, % | Marginal 95% $t$-CI |
|---|---:|---:|
| Residual epoch f5 | 46.06 ± 6.21 | [30.63, 61.49] |
| Frozen constant | 59.97 ± 7.85 | [40.47, 79.47] |
| Frozen cosine | 58.05 ± 9.59 | [34.23, 81.87] |
| Frozen Exp5 | 30.40 ± 6.65 | [13.88, 46.92] |
| Hybrid recos | 96.27 ± 0.27 | [95.60, 96.94] |

Это marginal intervals. Для сравнения методов нужны парные разности:

\[
d_i=A_i^{(a)}-A_i^{(b)}.
\]

По имеющимся summary нельзя восстановить их дисперсию. Файлы `round7_per_seed.json` и `round8_recos_data.json`, которые генерируют скрипты, в доступной рабочей копии я не нашёл.

### Что можно сказать уже сейчас

- **+13.91 pp** — интересный наблюдаемый эффект.
- **+1.92 pp** между constant и cosine не заслуживает утверждения о superiority.
- **+29.57 pp** между constant и exponential — гораздо более убедительный descriptive contrast.
- Результаты cosine из R7 и R8 идентичны и получены на тех же seeds. Считать их независимой репликацией или шестью seeds нельзя.

Три seeds здесь допустимы для exploratory appendix, но слабы для нового центрального causal claim.

---

## 1.5. Frozen cosine и $\kappa=1512.6$

Это полезное дополнительное свидетельство для T0.

Сравните:

| Method | Last-5 | Dead | $\kappa$ |
|---|---:|---:|---:|
| Frozen constant | 59.97% | 2.3% | 335.4 |
| Frozen cosine | 58.05% | 2.4% | 1512.6 |
| Frozen Exp5 | 30.40% | 11.8% | 600.4 |

Cosine имеет:

- в **4.51 раза** более высокую $\kappa$, чем constant;
- близкую наблюдаемую Last-5 accuracy;
- на **27.65 pp** более высокую accuracy, чем Exp5, несмотря на более высокую $\kappa$.

Это хороший пример нарушения монотонного ранжирования по condition number.

Но есть две оговорки:

1. `kappa` и `dead` в Round 7 — показатели после задачи 30, усреднённые по seeds. Last-5 охватывает задачи 26–30.
2. У вас нет equivalence test между constant и cosine.

Поэтому:

**Да:**

> Final weight conditioning did not monotonically rank the observed Last-5 accuracies.

**Нет:**

> Frozen cosine proves that conditioning is irrelevant.

Ваша A1/A4 с контролируемым сохранением спектра существенно сильнее как причинное доказательство.

---

# 2. Round 8 — честный разбор `recos`

## 2.1. Part 1 — Diagnostic

Я проверил [Xinbo Ai, *Beyond Cosine Similarity*, 2026](https://arxiv.org/abs/2602.05266), включая Definition 4 в [полном тексте](https://arxiv.org/pdf/2602.05266).

Реализация соответствует основной формуле `recos` с дополнительными численными safeguards.

Для положительного dot product:

\[
\operatorname{recos}(u,v)
=
\frac{u^\top v}
{u^\uparrow{}^\top v^\uparrow}.
\]

В силу rearrangement inequality и Cauchy–Schwarz:

\[
u^\top v
\le
u^\uparrow{}^\top v^\uparrow
\le
\|u\|\|v\|.
\]

Следовательно, при положительном dot product:

\[
\operatorname{recos}(u,v)\geq\cos(u,v).
\]

Это принципиально важно для интерпретации.

| Age | Cos | Recos | Gap |
|---|---:|---:|---:|
| 5 | 0.9769 | 0.9777 | +0.0008 |
| 15 | 0.9780 | 0.9788 | +0.0007 |
| 30 | 0.9770 | 0.9780 | +0.0010 |

Сам знак положительной разницы математически ожидаем для положительно коррелирующих пар.

**Научная информация здесь состоит в малой величине поправки.** Доказательств дополнительной predictive power нет.

### В коде есть ещё три ограничения

`run_round8_recos.py:128–149`:

- измеряется только `fc1`;
- только первый minibatch каждой эпохи;
- только первые пять эпох probe.

Кроме того, при первой эпохе frozen и live SVD вычисляются для одних и тех же весов. При ненулевом градиенте это даёт практически тривиальную similarity 1 и повышает среднее.

И это сравнение **outputs of preconditioners on sampled gradients**. Оно не оценивает близость операторов в operator norm.

### Обнаруженная проблема с нулевыми градиентами

В Round 8:

```python
if P_live.norm() > 1e-12 and P_frz.norm() > 1e-12:
    c_list.append(...)
```

Нулевые пары исключаются. Если у seed отсутствуют валидные пары, исключается весь seed для данного возраста.

В Round 6 `F.cosine_similarity` учитывал нулевые пары иначе. Поэтому standalone frozen cosine в Round 6 составляет около 0.782 на поздних возрастах, тогда как Round 8 даёт около 0.978.

Это согласуется с исключением одного collapsed seed из пяти. Точное число валидных seeds необходимо проверить по JSON.

**Нельзя заменить старую similarity новой без объяснения фильтрации.**

### Scale-Down invariance 0.8000

Это ещё один red flag.

При точной положительной перемасштабировке

\[
h'_1=0.25h_1
\]

для ненулевого $h_1$ обе similarity должны равняться единице.

Значение 0.8000 очень похоже на четыре единицы и один ноль из-за полностью нулевой activation matrix. Ваша реализация задаёт нулевую similarity в таком случае, хотя математически cosine для нулевого вектора не определён.

По предоставленной сводке это наиболее вероятное объяснение, но проверить конкретный seed невозможно.

### Моя рекомендация

**Part 1 убрать целиком из main text.**

Если очень хочется сохранить, максимум одна фраза в Appendix B после проверки числа валидных seeds:

```latex
On nonzero first-layer probe gradients sampled during the first
five epochs, replacing cosine similarity with
$\operatorname{recos}$~\cite{ai2026beyond} changed the mean
frozen--live preconditioned-gradient similarity by only
$0.0007$--$0.0010$ across checkpoint ages.
```

Scale-Down diagnostic в статью не добавлять.

---

## 2.2. Part 2 — adaptive gamma реализована немного иначе, чем описана

Критически важная деталь из `run_round8_recos.py:182–209`.

Фактический алгоритм имеет вид

\[
\bar G_e^{(1)}
=
\frac{1}{B}\sum_{b=1}^{B}
\nabla_{W_1}\mathcal L_{e,b},
\]

где берутся исходные, ещё не преобразованные STR градиенты первого слоя, вычисленные вдоль траектории обучения.

Затем

\[
\boxed{
\gamma_0=\gamma_1=1,\qquad
\gamma_{e+1}=
1-\max\left(0,
\operatorname{sim}
(\bar G_e^{(1)},\bar G_{e-1}^{(1)})
\right),\quad e\ge1.
}
\]

Одна scalar $\gamma$ применяется ко всем трём слоям.

Следствия:

- первые две эпохи каждой задачи всегда имеют full-strength STR;
- gate начинает адаптацию с третьей эпохи;
- состояние gate сбрасывается на каждой задаче;
- gradient similarity оценивается только по первому слою;
- используется lagged similarity, поэтому отсутствует look-ahead.

В статье нужно написать именно эту формулу. Текущая формулировка из вопроса с $\gamma_e$ и $G_e$ может создать впечатление использования будущего градиента.

Ещё одна деталь: при нулевом gradient similarity реализация возвращает 0, следовательно, $\gamma=1$. Это не гарантирует восстановления dead layer, поскольку преобразование нулевого градиента по-прежнему даёт ноль.

---

## 2.3. Standalone adaptive gate — отрицательный результат

| Frozen Residual STR | Mean | Last-5 | Dead | $\bar\gamma$ |
|---|---:|---:|---:|---:|
| Constant | **76.35 ± 4.32** | **59.97 ± 7.85** | 2.3% | 1.000 |
| Cosine schedule | 70.15 ± 6.27 | 58.05 ± 9.59 | 2.4% | 0.500 |
| Cosine gradient gate | 69.61 ± 4.06 | 49.36 ± 6.31 | 8.5% | 0.881 |
| Recos gradient gate | 67.07 ± 3.17 | 43.85 ± 2.90 | 8.7% | 0.875 |
| Exp5 | 47.37 ± 3.08 | 30.40 ± 6.65 | 11.8% | 0.157 |

Наблюдаемые Last-5 contrasts:

\[
\begin{aligned}
\mathrm{RecosGate}-\mathrm{CosGate}&=-5.51\text{ pp},\\
\mathrm{RecosGate}-\mathrm{CosSched}&=-14.20\text{ pp},\\
\mathrm{RecosGate}-\mathrm{Constant}&=-16.12\text{ pp}.
\end{aligned}
\]

Нет ни одного standalone сравнения, поддерживающего преимущество `recos`.

Есть более интересное наблюдение: обе adaptive gates имеют высокую среднюю интенсивность, но уступают cosine schedule со средней интенсивностью 0.5.

Это мотивирует изучение temporal structure of preconditioning. Одной средней $\gamma$ недостаточно, чтобы объяснить наблюдаемое ранжирование.

Более того, для одинаковой пары ненулевых градиентов математически выполняется

\[
\gamma_{\mathrm{recos}}\leq\gamma_{\mathrm{cos}}.
\]

Для отрицательной similarity обе gates дают 1, для положительной `recos` сильнее подавляет STR. После расхождения траекторий обучения это не гарантирует соответствующего порядка средних по разным runs.

**Я бы сохранил обе adaptive ветви в appendix.** Они защищают вас от обвинения в cherry-picking успешного Hybrid.

---

## 2.4. Hybrid_recos_gate — 96.27%. Что это доказывает?

Это лучший сообщённый результат в рассматриваемом continual Random-Label MNIST protocol.

| Method | Mean | Last-5 | Dead | $\bar\gamma$ |
|---|---:|---:|---:|---:|
| AdamO all | 87.47 ± 3.18 | 87.05 ± 2.52 | 0.4% | — |
| Hybrid Projected f5 | 93.22 ± 0.28 | 91.85 ± 0.32 | 0.0% | 0.143 |
| Hybrid Frozen Exp5 | 92.08 ± 0.98 | 89.51 ± 0.60 | 0.7% | 0.157 |
| **Hybrid Frozen Recos** | **95.61 ± 0.18** | **96.27 ± 0.27** | 0.1% | 0.933 |

Для Projected f5 значение 0.143 обозначает долю активных эпох $5/35$. Это не полностью сопоставимая residual relaxation strength.

Разницы:

- **+9.22 pp** к AdamO all;
- **+4.42 pp** к Hybrid Projected f5;
- **+6.76 pp** к Hybrid Frozen Exp5;
- **+52.42 pp** к standalone Recos gate.

Последнее сравнение особенно важно. В пределах Round 8 единственная явная модификация конфигурации между standalone `recos` и Hybrid — добавление continuous AdamO, которое также изменяет последующую траекторию gate.

Это сильное свидетельство полезности добавления AdamO к данной конфигурации.

### Можно ли приписать результат `recos`?

**Нет. Категорически.**

Вы пока не оценили ни одну из двух необходимых величин:

\[
\Delta_{\mathrm{adaptivity}}
=
A(\mathrm{Hybrid}_{\mathrm{recos}})
-
A(\mathrm{Hybrid}_{\mathrm{constant}}),
\]

\[
\Delta_{\mathrm{recos}}
=
A(\mathrm{Hybrid}_{\mathrm{recos}})
-
A(\mathrm{Hybrid}_{\mathrm{cosgate}}).
\]

Обе неизвестны.

Вполне возможно, что `Hybrid_frozen_const` даст 96.5%, 97% или даже больше. Вполне возможно и обратное.

Фактический результат обоснованно повышает приоритет гипотезы о пользе сочетания **persistent frozen Residual STR + continuous AdamO**. Самостоятельная роль adaptive gate остаётся открытой.

### Что означает $\bar\gamma=0.933$?

Средняя интенсивность близка к полной.

Однако это не означает, что gate полностью включена ровно 93.3% времени. Средняя величина не определяет распределения.

Возможны существенно разные режимы:

- почти постоянная $\gamma\approx0.933$;
- редкие глубокие провалы $\gamma$;
- систематическое снижение в конце задач.

Даже небольшое подавление в критические эпохи может причинно влиять на результат. Поэтому высокий $\bar\gamma$ одновременно мотивирует constant control и не позволяет заранее объявить gate бесполезной.

### Как бы я написал reviewer comment при завышенном claim

> The reported 96.27% result is promising, but the absence of a constant-strength frozen hybrid and a cosine-gated hybrid prevents attribution to the proposed similarity measure. Moreover, the standalone recos gate underperforms the tested non-adaptive schedules. The claimed contribution of adaptive similarity gating therefore remains unsubstantiated.

Если вы сами явно формулируете это ограничение, проблема перестаёт быть Critical.

---

# 3. Какие изменения нужны в `main.tex` уже сейчас

В текущем исходнике раздел Continual Learning имеет номер **4.3**, а не 5.3. Лучше ориентироваться на `\label{sec:results_continual}`.

## 3.1. Обязательное исправление терминологии STR

Сейчас Section 3.3 определяет Residual STR как основной метод, после чего Results и Abstract часто используют просто STR.

Это создаёт неправильное впечатление, что 65.60%, 91.85% и новый 96.27% получены одним оператором с разными расписаниями.

### В конец Section 3.3

**`main.tex`:**

```latex
\paragraph{Operator conventions.}
For the square and wide matrices used in our MNIST MLPs,
Residual and Projected STR satisfy
\[
\mathcal{P}_{\mathrm{res}}(G)
-
\mathcal{P}_{\mathrm{proj}}(G)
=
G(I-VV^\top).
\]
Thus, the two operators coincide on square layers and differ
in their treatment of gradient components outside the current
row space on wide layers. The unified continual comparison
in Table~\ref{tab:continual} (top block) uses Projected STR,
including its Hybrid variant. The frozen-basis experiments
in Appendix~\ref{app:details} use Residual STR.
```

**`main_ru.tex`:**

```latex
\paragraph{Варианты оператора STR.}
Для квадратных и широких матриц используемых MNIST MLP
Residual и Projected STR удовлетворяют равенству
\[
\mathcal{P}_{\mathrm{res}}(G)
-
\mathcal{P}_{\mathrm{proj}}(G)
=
G(I-VV^\top).
\]
На квадратных слоях операторы совпадают, а на широких
по-разному обрабатывают компоненты градиента вне текущего
пространства строк. В едином непрерывном сравнении
в верхней части Таблицы~\ref{tab:continual}, включая
вариант Hybrid, используется Projected STR.
В экспериментах с замороженным базисом
в Приложении~\ref{app:details} используется Residual STR.
```

В таблице переименовать три строки:

- `STR all` → `Projected STR all`;
- `STR f5` → `Projected STR f5`;
- `Hybrid f5` → `Projected STR f5 + AdamO`.

То же уточнение внести в caption Figure 4b.

---

## 3.2. Новый абзац в Section 4.3

Вставить сразу после `Unified epoch-cached SVD temporal contrast`, перед `Depth, activation, auto-trigger, and CIFAR-10 boundaries`.

**Это единственный новый полноценный абзац, который я добавил бы в основной Results.**

### `main.tex`

```latex
\paragraph{Operator and schedule sensitivity.}
Under the same continual Random-Label MNIST protocol,
epoch-cached Residual STR with $K=5$ attained
$46.06 \pm 6.21\%$ Last-5 accuracy, compared with
$65.60 \pm 2.33\%$ for Projected STR.
This $19.54$ pp difference highlights the empirical
importance of retaining or removing gradient components
outside the weight row space.
Freezing the Residual STR preconditioner at each task
boundary and applying it throughout all 35 epochs yielded
$59.97 \pm 7.85\%$ with constant strength and
$58.05 \pm 9.59\%$ with cosine relaxation.
The constant-strength configuration exceeded epoch-cached
Residual STR with $K=5$ by $13.91$ pp in observed Last-5
accuracy. Because both the refresh frequency and the
application window changed, this comparison does not
isolate the effect of freezing.
An exploratory frozen Residual STR variant with adaptive
relaxation and continuous \texttt{AdamO} reached
$96.27 \pm 0.27\%$ Last-5 accuracy; the incremental
contribution of adaptive gating remains unresolved
(Appendix~\ref{app:details}).
```

### `main_ru.tex`

```latex
\paragraph{Чувствительность к оператору и расписанию STR.}
В том же протоколе непрерывного обучения на Random-Label
MNIST вариант Residual STR с пересчётом SVD раз в эпоху
и $K=5$ достиг $46.06 \pm 6.21\%$ Last-5 accuracy
против $65.60 \pm 2.33\%$ у Projected STR.
Разница в $19.54$ п.п. указывает на существенную роль
сохранения или удаления компонент градиента вне
пространства строк весовой матрицы.
При замораживании предобуславливателя Residual STR
в начале каждой задачи и его применении на протяжении
всех 35 эпох результат составил $59.97 \pm 7.85\%$
при постоянной интенсивности и $58.05 \pm 9.59\%$
при косинусном затухании.
При постоянной интенсивности наблюдаемая Last-5 accuracy
оказалась на $13.91$ п.п. выше, чем у Residual STR
с пересчётом SVD раз в эпоху и $K=5$.
Поскольку одновременно изменялись частота обновления
базиса и длительность применения STR, этот эксперимент
не позволяет выделить эффект замораживания.
В дополнительном эксперименте замороженный Residual STR
с адаптивной интенсивностью и непрерывным
\texttt{AdamO} достиг $96.27 \pm 0.27\%$ Last-5 accuracy.
Самостоятельный вклад адаптивного управления остаётся
неустановленным (Приложение~\ref{app:details}).
```

В английском варианте последнюю фразу с `;` можно разделить на два предложения при редактуре.

---

# 4. Appendix B — куда поместить все новые результаты

Я бы добавил одну компактную таблицу и два абзаца. Отдельная Figure 5 сейчас избыточна.

## 4.1. Общая таблица для обеих языковых версий

```latex
\begin{table}[t]
\centering
\caption{Exploratory Residual STR schedules on continual
Random-Label MNIST (30 tasks, 35 epochs per task,
batch size 256, three seeds, mean $\pm$ sample SD).
Mean and Last-5 denote end-of-task training memorization
accuracy. Dead and $\kappa$ are measured after task 30.
$\bar{\gamma}$ denotes mean preconditioning strength.
A dash indicates an unrecorded quantity.}
\label{tab:frozen_schedules}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccc}
\toprule
SVD & Schedule & Mean (\%) & Last-5 (\%) &
Dead (\%) & $\kappa$ & $\bar{\gamma}$ \\
\midrule
\multicolumn{7}{l}{\textit{Residual STR}} \\
Epoch & First 5
& $59.23\pm2.22$ & $46.06\pm6.21$
& 5.0 & 351.6 & 0.143 \\
Frozen & Constant
& $76.35\pm4.32$ & $59.97\pm7.85$
& 2.3 & 335.4 & 1.000 \\
Frozen & Cosine schedule
& $70.15\pm6.27$ & $58.05\pm9.59$
& 2.4 & 1512.6 & 0.500 \\
Frozen & Exponential ($\tau=5$)
& $47.37\pm3.08$ & $30.40\pm6.65$
& 11.8 & 600.4 & 0.157 \\
Frozen & Cosine gradient gate
& $69.61\pm4.06$ & $49.36\pm6.31$
& 8.5 & --- & 0.881 \\
Frozen & Recos gradient gate
& $67.07\pm3.17$ & $43.85\pm2.90$
& 8.7 & --- & 0.875 \\
\midrule
\multicolumn{7}{l}{\textit{Residual STR +
continuous \texttt{AdamO} ($\lambda=0.01$)}} \\
Frozen & Exponential ($\tau=5$)
& $92.08\pm0.98$ & $89.51\pm0.60$
& 0.7 & 473.4 & 0.157 \\
Frozen & Recos gradient gate
& $95.61\pm0.18$ & $96.27\pm0.27$
& 0.1 & --- & 0.933 \\
\bottomrule
\end{tabular}}
\end{table}
```

Для `main_ru.tex` достаточно заменить caption:

```latex
\caption{Дополнительные эксперименты с расписаниями
Residual STR на Random-Label MNIST
(30 задач, 35 эпох на задачу, batch size 256,
три сида, среднее $\pm$ выборочное SD).
Mean и Last-5 обозначают точность запоминания обучающих
меток после завершения каждой задачи.
Dead и $\kappa$ измерены после задачи 30.
$\bar{\gamma}$ обозначает среднюю интенсивность
предобуславливания. Прочерк означает отсутствие измерения.}
```

Замечания:

- $\bar\gamma$ для Exp5 вычисляется непосредственно из расписания и составляет приблизительно 0.1575.
- Для epoch f5 это $5/35$.
- Не заполнять отсутствующие $\kappa$ в Round 8 посредством интерполяции.
- Cosine schedule включается один раз.
- First-5 оставить в supplementary logs.

## 4.2. Описание метода в Appendix B

### `main.tex`

```latex
\paragraph{Frozen Residual STR and relaxation schedules.}
At the beginning of each task, including the first task,
we compute one compact SVD per weight matrix and retain
$(U_0,s_0,V_0^\top)$ throughout training on that task.
For epoch $e\in\{0,\ldots,34\}$, the transformed gradient is
\[
G'_e =
G_e + \gamma_e U_0
\operatorname{diag}(s_0-\mathbf{1})
U_0^\top G_e V_0 V_0^\top .
\]
We evaluate constant strength ($\gamma_e=1$),
exponential relaxation ($\gamma_e=\exp(-e/5)$),
and cosine relaxation
($\gamma_e=(1+\cos(\pi e/34))/2$).
For adaptive variants, let $\bar G_e^{(1)}$ denote the
arithmetic mean of raw first-layer minibatch gradients
during epoch $e$. We reset $\gamma_0=\gamma_1=1$
at each task boundary and use
\[
\gamma_{e+1}
=1-\max\{0,\operatorname{sim}
(\bar G_e^{(1)},\bar G_{e-1}^{(1)})\},
\qquad 1\leq e\leq33,
\]
with either cosine similarity or the rearrangement-based
$\operatorname{recos}$ similarity~\cite{ai2026beyond}.
The resulting scalar is shared across all matrix layers.
```

### `main_ru.tex`

```latex
\paragraph{Замороженный Residual STR и расписания релаксации.}
В начале каждой задачи, включая первую, мы вычисляем
одно компактное SVD для каждой весовой матрицы и сохраняем
$(U_0,s_0,V_0^\top)$ до конца обучения на данной задаче.
На эпохе $e\in\{0,\ldots,34\}$ преобразованный градиент
имеет вид
\[
G'_e =
G_e + \gamma_e U_0
\operatorname{diag}(s_0-\mathbf{1})
U_0^\top G_e V_0 V_0^\top .
\]
Мы рассматриваем постоянную интенсивность ($\gamma_e=1$),
экспоненциальное затухание ($\gamma_e=\exp(-e/5)$)
и косинусное затухание
($\gamma_e=(1+\cos(\pi e/34))/2$).
В адаптивных вариантах $\bar G_e^{(1)}$ обозначает
среднее арифметическое исходных градиентов первого слоя
по мини-батчам эпохи $e$.
В начале каждой задачи полагаем $\gamma_0=\gamma_1=1$
и далее используем
\[
\gamma_{e+1}
=1-\max\{0,\operatorname{sim}
(\bar G_e^{(1)},\bar G_{e-1}^{(1)})\},
\qquad 1\leq e\leq33,
\]
где $\operatorname{sim}$ обозначает cosine similarity
или основанную на неравенстве о перестановках меру
$\operatorname{recos}$~\cite{ai2026beyond}.
Полученный скаляр применяется ко всем матричным слоям.
```

## 4.3. Интерпретация результатов в Appendix B

### `main.tex`

```latex
\paragraph{Schedule sensitivity and unresolved attribution.}
Table~\ref{tab:frozen_schedules} shows that constant and
cosine relaxation attained observed Last-5 accuracies of
$59.97\%$ and $58.05\%$, respectively, despite a
$4.51\times$ difference in final mean weight condition number.
Faster exponential relaxation yielded $30.40\%$.
Neither adaptive gate exceeded the constant or cosine
schedule in standalone STR.
With continuous \texttt{AdamO}, the recos-gated variant
attained $95.61\pm0.18\%$ Mean and
$96.27\pm0.27\%$ Last-5 accuracy.
Its mean gate strength was $0.933$.
Because constant-strength and cosine-gated frozen hybrids
were not evaluated, we cannot attribute this result to
adaptive gating or to the choice of similarity measure.
All schedule comparisons are exploratory and use three seeds.
```

### `main_ru.tex`

```latex
\paragraph{Чувствительность к расписанию и ограничения интерпретации.}
В Таблице~\ref{tab:frozen_schedules} постоянная интенсивность
и косинусное затухание дают наблюдаемую Last-5 accuracy
$59.97\%$ и $58.05\%$ соответственно при различии
финального среднего числа обусловленности в $4.51$ раза.
Более быстрое экспоненциальное затухание даёт $30.40\%$.
При использовании STR без \texttt{AdamO} оба адаптивных
варианта уступают по наблюдаемой Last-5 accuracy
постоянному и косинусному расписаниям.
В сочетании с непрерывным \texttt{AdamO} вариант
с управлением на основе recos достигает
$95.61\pm0.18\%$ Mean и $96.27\pm0.27\%$ Last-5 accuracy.
Средняя интенсивность составляет $0.933$.
Поскольку замороженные гибриды с постоянной интенсивностью
и с управлением на основе cosine similarity не оценивались,
выделить вклад адаптивного управления или выбора меры
сходства невозможно.
Все сравнения расписаний носят исследовательский характер
и выполнены на трёх сидах.
```

Для `references.bib`:

```bibtex
@misc{ai2026beyond,
  title         = {Beyond Cosine Similarity},
  author        = {Ai, Xinbo},
  year          = {2026},
  eprint        = {2602.05266},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2602.05266}
}
```

Отдельный подраздел Related Work про `recos` не нужен.

---

# 5. Что обязательно ослабить в существующем A* rewrite

## 5.1. Abstract

Текущая формулировка:

> finite-window STR ($K=5$) outperforms continuous STR by +10.01 pp

Слишком широкая после Round 7.

Заменить на:

```latex
Under epoch-cached Projected STR on Random-Label MNIST,
restricting preconditioning to the first five epochs
improves observed Last-5 accuracy by $10.01$ pp over
continuous application. Continuous \texttt{AdamO} exceeds
its five-epoch counterpart by $49.98$ pp, and combining
it with five-epoch Projected STR yields
$91.85\pm0.32\%$ Last-5 accuracy.
```

Для русского текста:

```latex
В экспериментах с Projected STR на Random-Label MNIST
при пересчёте SVD раз в эпоху ограничение
предобуславливания первыми пятью эпохами повышает
наблюдаемую Last-5 accuracy на $10.01$ п.п.
по сравнению с непрерывным применением.
Непрерывный \texttt{AdamO} превосходит пятиэпоховый
вариант на $49.98$ п.п., а его сочетание с пятиэпоховым
Projected STR достигает $91.85\pm0.32\%$ Last-5 accuracy.
```

**96.27% в Abstract пока не добавлять.**

У вас есть контролируемый результат 91.85%, сравнительная ценность которого сейчас выше.

## 5.2. Introduction, contribution 3

Заменить название

> Temporal Complementarity, Controls, and Honest Boundaries

на

> Operator-Dependent Temporal Effects and Empirical Boundaries

И исправить `AdamO requires continuous application` на более точное

```latex
continuous \texttt{AdamO} outperforms its five-epoch
counterpart in this protocol
```

Вы проверили несколько расписаний. Необходимость непрерывного применения как общее свойство не установлена.

## 5.3. Утверждение об оптимальном $K=5$

Текущий текст:

> A separate window sweep ... confirms an interior optimum at K=5.

Я бы заменил его на:

```latex
In a separate window sweep, $K=5$ attained the highest
observed accuracy among the tested window lengths.
```

Оставить эту фразу только при наличии соответствующего воспроизводимого sweep с явно указанным оператором. В проверенных мной summary не удалось однозначно идентифицировать именно заявленный sweep $K\in\{3,5,10,35\}$.

## 5.4. Frozen-Basis non-inferiority

Здесь обнаружилась ещё одна проблема, существовавшая до Round 7.

В Abstract написано:

> with zero accuracy loss (-0.18 to +0.64 pp)

Однако в самом Control C опубликовано:

| Age | Frozen − Epoch, STR | Frozen − Epoch, Hybrid |
|---|---:|---:|
| 5 | −0.18 ± 0.77 | +0.27 ± 0.70 |
| 15 | +0.25 ± 1.01 | +0.31 ± 0.78 |
| 30 | **−0.55 ± 2.28** | +0.64 ± 0.70 |

Во-первых, правильный диапазон point estimates составляет **−0.55 до +0.64 pp**.

Во-вторых, отсутствие статистически значимой потери не устанавливает non-inferiority. Для неё нужен заранее определённый margin и соответствующий анализ.

Заменить в Abstract, Introduction, Results и Conclusion на:

```latex
Reusing the task-initial SVD over five transition epochs
reduces preconditioner SVD evaluations by $80\%$, with
observed paired online-accuracy differences ranging from
$-0.55$ to $+0.64$ pp across the tested probe settings.
```

Также важно считать SVD корректно. Для R7 при трёх матрицах:

- Frozen — 90 полных SVD за 30 задач;
- Epoch f5 — 450;
- Epoch all — 3150.

Это сокращение на 80% и 97.14% соответственно, если считать только построение preconditioner.

**Wall-clock speedup из этого не следует.** В Round 7 Frozen constant занимал 67.4 s против 55.8 s для Epoch f5 из-за большего количества gradient transformations.

## 5.5. Discussion и Conclusion

Фраза `established a clean temporal complementarity` теперь слишком категорична.

Предлагаю заменить последнюю часть Conclusion:

```latex
We further found that the temporal benefits of singular-basis
preconditioning depend on the experimental configuration.
Epoch-cached Projected STR favored a finite transition
window, while frozen Residual STR remained effective under
persistent application. Separating the effects of operator
choice, basis refresh, and application duration remains an
open empirical question.
```

Русская версия:

```latex
Мы также показали, что наблюдаемые преимущества различных
расписаний спектрального предобуславливания зависят
от конфигурации эксперимента.
Для Projected STR с пересчётом SVD раз в эпоху преимущество
имело конечное переходное окно, тогда как замороженный
Residual STR сохранял эффективность при непрерывном
применении.
Раздельная оценка влияния выбора оператора, частоты
обновления базиса и длительности предобуславливания
остаётся открытой экспериментальной задачей.
```

Lemma в Appendix A можно оставить. Это условный результат в commuting quadratic model. Его нельзя позиционировать как доказательство универсальной оптимальности finite-window STR.

---

# 6. Обновлённый `CLAIMS.md`

Я бы изменил граф утверждений следующим образом.

| ID | Утверждение | Статус |
|---|---|---|
| B3 | Frozen-basis сокращает SVD evaluations на 80%, наблюдаемые парные отклонения −0.55…+0.64 pp | ✅ Descriptive, formal non-inferiority отсутствует |
| C1 | Epoch-cached **Projected** STR f5 превосходит Projected STR all на 10.01 pp | ✅ 3 seeds, конкретный оператор |
| C2 | AdamO all превосходит AdamO f5 на 49.98 pp | ✅ В исследованном протоколе |
| C3 | Projected STR f5 + AdamO достигает 91.85 ± 0.32% | ✅ 3 seeds |
| **C4** | Projected f5 превосходит Residual f5 на 19.54 pp в continual experiment | ✅ Сильный descriptive contrast |
| **C5** | Frozen Residual constant достигает 59.97 ± 7.85%, на 13.91 pp выше Epoch Residual f5 | 🟡 Refresh и duration смешаны |
| **C6** | Frozen cosine сохраняет 58.05% Last-5 при $\kappa=1512.6$ | 🟡 Дополнительное свидетельство T0 |
| **C7** | Adaptive standalone gates не превзошли constant/cosine schedule | ✅ Negative result, 3 seeds |
| **C8** | Frozen Residual recos gate + AdamO достигает 96.27 ± 0.27% | 🟡 Exploratory |
| **C9** | Преимущество обусловлено специфически `recos` | ❓ Нет необходимых controls |
| **C10** | Замораживание помогает за счёт подавления noisy singular-vector chasing | ❓ Механизм не изолирован |

T0 и B2 остаются центральными результатами статьи.

---

# 7. Round 9 — минимальный эксперимент, который действительно изменит решение AC

Если остался GPU budget, я бы сейчас прекратил придумывать новые schedules и закрыл четыре отсутствующие ячейки.

| Priority | Configuration | Что устанавливает |
|---|---|---|
| **P0** | `Hybrid_frozen_const` | Нужна ли вообще adaptive gate |
| **P0** | `Hybrid_cos_grad_gate` | Есть ли специфическая польза `recos` |
| **P0** | `STR_residual_epoch_all` | Эффект freezing при фиксированном $K=35$ |
| **P0** | `STR_residual_frozen_f5` | Эффект freezing при фиксированном $K=5$ |
| P1 | `Hybrid_frozen_cos_sched` | Достаточно ли простого schedule |
| P1 | `Hybrid_frozen_gamma0933` | Нужна ли адаптивность при близкой средней интенсивности |
| P1 | `Hybrid_residual_epoch_f5` | Разделение Projected/Residual внутри Hybrid |

Для проверки именно адаптивности особенно полезен дополнительный control с временной перестановкой записанной последовательности $\gamma$, сохраняющей распределение интенсивностей.

### После первых четырёх runs вы сможете оценить настоящее взаимодействие

\[
I_{\mathrm{freeze}\times K}
=
(A_{\mathrm{Frozen,35}}-A_{\mathrm{Frozen,5}})
-
(A_{\mathrm{Epoch,35}}-A_{\mathrm{Epoch,5}}).
\]

Вот это уже будет прямой ответ на исходную гипотезу о reversal.

Для основных сравнений я бы использовал минимум 5 paired seeds, желательно 10 для нестабильных standalone методов, с сохранением:

- per-seed Last-5 и Mean;
- per-task accuracy;
- per-epoch $\gamma$;
- доли $\gamma=1$, квантилей и temporal profile;
- final dead fraction и $\kappa$;
- per-layer gradient projection energy;
- frozen/live drift на всех 35 эпохах.

Последний показатель, который особенно рекомендую:

\[
\rho_\ell=
\frac{
\|G_\ell(I-V_\ell V_\ell^\top)\|_F^2
}{
\|G_\ell\|_F^2+\varepsilon
}.
\]

Он поможет интерпретировать крупнейшую неожиданную находку Round 7 — расхождение Projected и Residual STR.

---

# 8. Что категорически нельзя писать

| Не писать | Почему |
|---|---|
| `Recos enables 96.27% accuracy` | Нет constant и cosine hybrid controls |
| `Recos outperforms cosine similarity` | Standalone point estimates говорят об обратном |
| `Freezing reverses the optimal STR schedule` | Отсутствуют две ячейки факторного дизайна |
| `Frozen STR prevents noisy singular-vector chasing` | Механизм не проверен |
| `Frozen cosine matches constant STR` | Нет equivalence test |
| `STR should only be applied during transitions` | Обобщение выходит за пределы данных |
| `Frozen STR has zero accuracy loss` | Есть отрицательные point estimates |
| `Frozen STR provides an 80% training speedup` | Измерено сокращение SVD calls |
| `96.27% generalization accuracy` | Это training memorization случайных меток |
| `Recos gate is task-agnostic` | Заморозка и reset gate используют task boundaries |
| `High gamma proves adaptivity is unnecessary` | Среднее не определяет temporal structure |
| `Six independent seeds confirm cosine relaxation` | R7 и R8 используют одинаковые seeds |

Отдельно необходимо пересчитать заявленные GPU-hours и cloud cost перед включением новых runs. Текущие числа в Discussion нельзя автоматически переносить на расширенный набор экспериментов.

---

# Итоговая AC recommendation

Если бы я сейчас принимал решение о направлении статьи, я бы оставил её название **Beyond the Spectrum** и сохранил центральную линию исследования.

1. **Spectrum is insufficient** — подтверждается контролируемыми вмешательствами.
2. **Cross-neuron gradient mixing enables dead-unit revival** — подтверждается knockout.
3. **Operator choice matters for continual plasticity** — наиболее важное добавление Round 7.
4. **Temporal effects are configuration-dependent** — честное уточнение прежнего результата.
5. **Persistent frozen preconditioning with AdamO is promising** — перспективный результат Round 8.

Я бы не превращал статью в работу про `recos`.

**Самое ценное открытие этих двух раундов — разница 19.54 pp между Projected и Residual STR при практически идентичном continual protocol.** Она показывает, что одного объяснения через dead-unit revival недостаточно для понимания долгосрочной динамики пластичности.

А 96.27% — отличный повод провести следующий контролируемый эксперимент. Пока это результат конфигурации, причинный вклад отдельных компонентов которой ещё предстоит установить.

Исходные `.tex` и `CLAIMS.md` я не изменял. Выше приведены готовые двуязычные вставки и конкретные замены по результатам аудита.
hook: Stop
hook: Stop Completed
tokens used
60 091
