# Final AC Briefing — Round 10

**Вердикт: Weak Accept / Borderline Accept.** Основной научный результат выдерживает проверку. Однако текущую версию я бы **ещё не замораживал**. Обнаружены несколько конкретных проблем, включая расхождение между описанием Round 10 и фактическим протоколом.

Я сверил `main.tex`, `round10_summary.txt`, `dead_neuron_grad_correction.py`, дополнительно проверил экспериментальный runner и пересчитал статистику из исходных CSV.

## 1. Critical Check

| Компонент | Вердикт |
|---|---|
| Основной тезис Beyond the Spectrum | 🟢 PASS |
| Factorial interventions и ReLU rescaling | 🟢 PASS |
| Projected / Residual STR conventions | 🟢 PASS |
| Proposition 1 и Switching Lemma | 🟢 PASS |
| Major–Minor mathematical formalization | 🟡 Minor revision |
| DeadGradCorr claims | 🔴 FAIL |
| Round 10 statistical reporting | 🔴 FAIL |
| Универсальность механизма STR | 🟠 Overclaim |

**Фатальных проблем, опровергающих центральный результат статьи, нет.** Есть блокирующие замечания к формулировкам и воспроизводимости.

### A. Major–Minor Gram-Spectrum Hypothesis

**Gram matrix \(M(W)\)** определена корректно. Размерность \(r\times r\), собственные значения \(\lambda_k=\sigma_k^2\), связь с AdamO математически согласована.

**Cutoffs \(k^*\)** требуют небольших уточнений.

- Явно задать \(\sigma_1\ge\dots\ge\sigma_r\), \(\|W\|_F>0\), \(0<\rho\le1\), \(0<\delta<1\).
- Для effective rank убрать \(\varepsilon\) внутри логарифма и использовать соглашение \(0\log0=0\). Назвать величину *effective rank of the Gram matrix*.
- При кратных singular values на границе разбиения проекторы могут зависеть от выбора базиса. Особенно актуально при приближении к isometry.

**Главная математическая тонкость — \(P_{\mathrm{min}}\).**

Ваши проекторы корректны относительно Frobenius inner product. Однако

\[
P_{\mathrm{min}}(G)=G-P_{\mathrm{maj}}(G)
\]

содержит также смешанные major–minor блоки и компоненты вне compact singular subspaces. Это **orthogonal complement of the major block**, а не исключительно minor singular modes.

Кроме того, произвольный \(\mathcal T_\gamma\) может вернуть компоненты в major subspace. Даже при корректной проекции subsequent Adam update и AdamO regularization не гарантируют сохранение major components.

Это исправляется локально.

### B. DeadGradCorr — фактический overclaim

В `main.tex:239,332` написано:

> leaves all active-unit gradients untouched

Код использует:

```python
dead_mask = dead_act | dead_grad
```

Следовательно, коррекция затрагивает и activation-active neurons с практически нулевым gradient norm. Более того, маска вычисляется на minibatch, тогда как основное определение dead units в статье относится ко всему training set.

QR-ортогонализация также условная — применяется только при \(\|x_{\mathrm{orth}}\|>0.1\).

Наконец, unit test подтверждает увеличение mean pre-activation при одном GD step. Он не доказывает фактическое пересечение ReLU threshold или гарантированное revival под Adam.

### C. Round 10 — наиболее существенное замечание

При проверке `run_round10_ref_baseline_protocol.py` и CSV обнаружено следующее.

| Метрика | В статье | Фактически |
|---|---:|---:|
| Fresh Adam | \(87.53\pm0.26\%\) | \(87.53\pm0.04\%\) по трём seed means |
| AdamO | \(87.35\pm0.07\%\) | Подтверждено |
| AdamO + DeadGradCorr | \(87.36\pm0.08\%\) | Подтверждено |
| Increment over AdamO | \(+0.01\) pp после округления | \(+0.0056\) pp |
| DeadGradCorr dead units | \(0.0\%\) | Подтверждено на последней задаче |

**Проблема статистики.** Fresh SD вычисляется по 90 значениям task × seed, остальные SD — по трём seed means. В одной таблице смешаны разные единицы агрегации.

**Проблема протокола.** Runner:

- использует первые 2,000 изображений официального MNIST test split как validation set;
- выбирает лучший checkpoint по этому же validation set;
- восстанавливает только model weights, сохраняя Adam moments последней эпохи;
- вычисляет Dead на validation set выбранного checkpoint последней задачи.

Поэтому Round 10 измеряет **best validation accuracy under checkpoint selection**. Независимой оценки test generalization в этом эксперименте нет.

**Главный вывод Round 10:** DeadGradCorr практически сохраняет наблюдаемую accuracy AdamO при снижении final dead-unit fraction с \(6.1\%\) до \(0.0\%\). Доказательств преимущества по accuracy нет. В одном из трёх seeds коррекция даже ухудшает результат.

### D. STR — оставшийся логический overclaim

В `main.tex:228`:

> whenever \(G\neq0\), and fails only at the \(G=0\) absorbing boundary

Это математически неверно.

Например, при \(U=I\) mixing matrix диагональна. Даже при \(G\neq0\) нулевая строка останется нулевой.

Также AdamO gradient может обращаться в ноль при \(G=0\), например при \(M(W)=I_r\) или \(W=0\).

Вы установили необходимое условие для gradient mixing и эмпирический механизм в исследованных checkpoints. Достаточное условие revival не доказано.

---

## 2. Coherence Check

**PASS — при сохранении статуса гипотезы.**

Major–Minor хорошо вписывается в narrative:

1. **Spectrum is insufficient** — одинаковые singular values допускают разную пластичность.
2. **Orientation and parameterization matter** — rotations и rescaling демонстрируют дополнительные степени свободы.
3. **Gradient routing matters** — knockout изолирует механизм STR.
4. **Recruitment has a cost** — восстановление memorization может сопровождаться ухудшением validation accuracy.
5. **Major–Minor hypothesis** предлагает проверяемое объяснение избирательного recruitment.

Однако reviewer немедленно спросит:

> If singular values alone are insufficient, why should spectral energy identify functionally important directions?

Это сильное возражение. Высокая spectral energy сама по себе не устанавливает task relevance. Тем более что DeadGradCorr вообще не вычисляет \(P_{\mathrm{maj}}\) и \(P_{\mathrm{min}}\).

**Моя рекомендация:** сохранить гипотезу в Discussion, сократить примерно на треть, явно обозначить её как *untested mechanistic hypothesis*. В Abstract и Contributions её не выносить.

---

## 3. Exact micro-fixes перед freeze

### Fix 1 — исправить формализацию projector update

`main.tex:235–239`

```latex
Here, $P_{\mathrm{min}}$ denotes the Frobenius-orthogonal
complement of the major block, including mixed major--minor
components and components outside the compact singular subspaces.
```

Заменить update на

```latex
G' = P_{\mathrm{maj}}(G)
   + P_{\mathrm{min}}\!\left(
       \mathcal{T}_\gamma(P_{\mathrm{min}}(G))
     \right).
```

Добавить:

```latex
This construction preserves the major block of the raw gradient
before Adam preconditioning and isometry regularization.
Spectral energy is only a candidate proxy for task relevance.
```

### Fix 2 — заменить заключение Major–Minor

`main.tex:239`

```latex
An exploratory row-selective intervention, DeadGradCorr,
combined with AdamO achieved $87.36\pm0.08\%$ best validation
accuracy ($P=0.9981$), compared with $87.35\pm0.07\%$ for
AdamO alone, while reducing the observed final dead-unit
fraction from $6.1\%$ to $0.0\%$.
This experiment does not directly test the proposed spectral
partition or establish an accuracy improvement.
```

### Fix 3 — синхронизировать Appendix B с кодом

`main.tex:332–336`

```latex
DeadGradCorr targets hidden-layer rows with zero minibatch
ReLU activation or gradient norm $\leq 10^{-12}$.
The normalized mean input direction is projected away from
unmasked weight rows when the residual norm exceeds $0.1$.
```

Добавить в описание протокола:

```latex
We use 2,000 examples from the official MNIST test split
for validation and checkpoint selection, without a separate
held-out test evaluation. We restore the best model weights
while retaining end-of-task Adam moments.
Dead and $\kappa$ are measured at the selected checkpoint
of task 30, with inactivity evaluated on validation examples.
```

Исправить Fresh на \(87.53\pm0.04\%\), унифицировать SD по seed means и обозначить агрегированные показатели \(\bar A,\bar P,\bar G\).

### Fix 4 — ограничить causal claim

`main.tex:74,228`

```latex
Our knockout identifies off-diagonal cross-neuron gradient
mixing as necessary for the observed STR-mediated revival
in these probes. A nonzero layer gradient enables, but does
not guarantee, revival. At $G=0$, STR produces no correction,
whereas AdamO can still provide a task-independent update.
```

Для wide layers в формуле смешивания строк также явно сохранить правую проекцию:

\[
\widetilde G_{i,:}=
\sum_{j\ne i}M_{ij}G_{j,:}VV^\top.
\]

### Fix 5 — исправить две численные неточности

- `main.tex:92,134,227` — \(66.30/67.17=98.7\%\), а не \(97\%\) of Fresh.
- Abstract — явно обозначить \(-52.6\%\) и \(-17.8\%\) как **normalized final recovery**, чтобы читатель не принял их за абсолютное падение test accuracy.

Все изменения зеркально перенести в `main_ru.tex`.

---

## 4. Defense Cheat-Sheet — 5 bullets

- **«В чём главный научный вклад?»**  
  Мы предъявляем контролируемые контрпримеры достаточности weight spectrum для определения plasticity. При идентичном спектре `Rot-Both` восстанавливает \(+7.16\) pp online, а exact function-preserving rescaling при неизменном \(\kappa\) восстанавливает \(71.3\%\) final generalization gap.

- **«Rotations просто уничтожают старую функцию. Где причинность?»**  
  Именно поэтому мы разделяем spectrum-preserving rotations и function-preserving rescaling. Первый эксперимент демонстрирует недостаточность singular values, второй — недостаточность исходной функции и condition number для предсказания дальнейшей адаптации. Head-reset control сохраняет преимущество \(+8.05\) pp.

- **«STR — просто замаскированный learning-rate warmup?»**  
  Norm-matched controls сохраняют практически весь эффект. Shuffled multipliers разрушают его. MaskDead knockout снижает revival с \(75\%\) до \(0\%\). Совокупность контролей указывает на существенную роль направления обновления и cross-neuron mixing.

- **«Почему STR ухудшает Permuted MNIST? Зачем тогда Major–Minor?»**  
  Memorization и validation generalization предъявляют разные требования к обновлениям. Round 10 демонстрирует эту границу применимости. Major–Minor предлагает проверяемую гипотезу о selective recruitment. Прямой эксперимент с разделением подпространств остаётся открытым.

- **«Где масштабируемость и преимущество над AdamO?»**  
  Наш strongest claim — mechanistic identification. Hybrid даёт \(+4.80\) pp Last-5 на Random-Label MNIST, но проигрывает на Depth-6, а CIFAR-10 остаётся inconclusive. DeadGradCorr уменьшает наблюдаемую долю dead units при практически неизменной accuracy AdamO. Универсального превосходства мы не заявляем.

---

## Финальная оценка AC

| Критерий | Оценка |
|---|---:|
| Originality | 7/10 |
| Technical soundness после правок | 8/10 |
| Experimental rigor | 7/10 |
| External validity | 4/10 |
| Narrative coherence | 8/10 |
| Overall recommendation | **6/10 — Weak Accept** |

**Мой окончательный совет:** исправить пять пунктов и заморозить рукопись. Дополнительный Round 11 для защиты существующего центрального тезиса не требуется.

Самая ценная часть paper — контролируемое экспериментальное доказательство недостаточности спектра и механистический knockout. Major–Minor добавляет перспективу, но пока не обладает сопоставимой доказательной силой. Не позволяйте новой гипотезе забрать научный вес у уже полученных результатов.
hook: Stop
hook: Stop Completed
tokens used
40 669
