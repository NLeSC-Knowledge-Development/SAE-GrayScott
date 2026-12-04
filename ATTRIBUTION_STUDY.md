# Feature attribution: which features make a blob split?

[Back to the main README](README.md#7-feature-attribution)

The [steering study](STEERING_STUDY.md) showed that feature 213, the clearest marker of a blob
about to split, does not cause the split: removing it changes nothing. This study uses
**feature attribution** to find the features that do contribute to splitting, and then tests
them by steering.

## Contents

- [1. What feature attribution is](#1-what-feature-attribution-is)
- [2. Attribution in our emulator](#2-attribution-in-our-emulator)
- [3. Attribution at the waist of a splitting blob](#3-attribution-at-the-waist-of-a-splitting-blob)
- [4. From attribution to control: steering the group](#4-from-attribution-to-control-steering-the-group)
- [5. Limitations](#5-limitations)

*What to run* (after training the emulator and the SAE, README sections 3–4, and detecting
the division events, [division study](DIVISION_STUDY.md#1-find-candidate-divisions)):

```bash
# sections 2-3: the attribution, the ranking and the check against removal
python -m steering.attribution --data data/gray_scott.npz --model-dir model \
  --source results/division_candidates/summary.json --out figures/attribution \
  --group 403 506 395 213 307 336 384

# section 4.1: each candidate removed (0x), reversed (-1x) or doubled (2x) on its own
for f in 429 117 395 403 506 307 336 384; do
  python -m steering.steer --data data/gray_scott.npz --model-dir model \
    --out figures/attribution/feature_$f --features $f --label "Feature $f" \
    --doses -1 0 2 --plots blobs splits --gif-doses 0 2
done

# sections 4.2-4.3: the group, and the group without 395
python -m steering.steer --data data/gray_scott.npz --model-dir model \
  --out figures/attribution/group --features 403 506 395 213 307 336 384 \
  --label "Waist group" --doses -5 -3 -2 -1 0 0.5 2 3 5 \
  --plots splits merges blobs --gif-doses 0 1 -3
python -m steering.steer --data data/gray_scott.npz --model-dir model \
  --out figures/attribution/group_without_395 --features 403 506 213 307 336 384 \
  --label "Waist group without 395" --doses -3 -1 0 2 --plots splits merges blobs \
  --gif-doses 0 -3
```

The results for 474 and 213 alone come from the [steering study](STEERING_STUDY.md). No command
retrains the emulator or the SAE.

## 1. What feature attribution is

### 1.1 The question

A model produces an output $y$ from an input $x$. Inside the model, the input is represented by
intermediate quantities; here these are the activations $a_1, \dots, a_n$ of the SAE features.
**Attribution** asks: *for this particular input, how much of the output is due to each
feature?* It assigns one number $c_f$, the **contribution** of feature $f$, to every feature.

This is a different question from steering. Steering asks *what happens if I change a
feature?* — an intervention, measured by running the model again. Attribution asks *how is
this output made up?* — an accounting of a single, unchanged prediction.

### 1.2 What a good attribution should satisfy

The most important property is **completeness**: the contributions, plus a part that does not
depend on any feature (a constant, or a baseline), must add up exactly to the output:

$$y = c_0 + \sum_f c_f .$$

With completeness, the attribution is a full account of the prediction: nothing is left
unexplained, and the contributions can be compared with each other and added up over groups
of features.

### 1.3 The exact case: a linear readout

Many attribution methods exist (for example gradient × activation, integrated gradients or
removing a feature and measuring the change). They differ when the output depends on the
features in a non-linear way, and then each is only an approximation. There is one case
where they all agree and the answer is exact: when the output is a **linear function** of the
features,

$$y = b + \sum_f a_f\, w_f ,$$

where $w_f$ is a fixed number for each feature and $b$ a constant. Then the natural
contribution of feature $f$ is

$$c_f = a_f\, w_f \qquad(\text{activation} \times \text{weight}),$$

and completeness holds exactly, with $c_0 = b$. We call $w_f$ the **write** of feature $f$:
what one unit of the feature adds to the output. It is the same for every input. The
activation $a_f$ is what changes from input to input. In the interpretability of language
models this is known as *direct attribution* (or *direct logit attribution*): the contribution
of each component through the final linear layer.

### 1.4 A toy example

Take a model whose output is $y = 3\,a_A - 1\,a_B$: feature A has write $+3$, feature B has
write $-1$, and there is no constant. Two inputs:

| | $a_A$ | $a_B$ | contribution of A | contribution of B | output $y$ |
|---|---|---|---|---|---|
| input 1 | 2 | 3 | $2 \times 3 = +6$ | $3 \times (-1) = -3$ | $+3$ |
| input 2 | 1 | 3 | $1 \times 3 = +3$ | $3 \times (-1) = -3$ | $0$ |
| **input 2 − input 1** | | | **−3** | **0** | **−3** |

Each row adds up to the output (completeness). The last row is a **contrastive attribution**:
the output is 3 lower for input 2, and the subtraction shows that all of the difference comes
from feature A being weaker. Feature B is just as active in both inputs, so although it
contributes −3 to each output, it explains none of the *difference*. This is why we always
compare two situations: a single attribution says what makes up an output, a difference of
attributions says what makes two outputs differ.

### 1.5 What attribution does not tell

* **Why a feature is active.** Attribution takes the activations as given; whatever produced
  them happened earlier in the model.
* **What a change would do.** The contribution of a feature is not, in general, the change
  in output when the feature is removed: if the model is not exactly linear, removing a
  feature also changes how the others act. The two coincide only for an exactly linear readout.
* **What happens later.** It describes one prediction. In a model that is run repeatedly,
  like our emulator, effects can grow or cancel over many calls.

So attribution is a tool for **finding candidates**. Whether a feature actually **controls**
a behaviour must be tested by intervening on it, which we do with steering in section 4.

## 2. Attribution in our emulator

### 2.1 What comes after block 6

The SAE reads the output of block 6, the last block of the emulator. At each cell this is a
**token** of 32 numbers $x_1, \dots, x_{32}$. After block 6 the emulator applies only two
operations, and each acts on one cell at a time:

1. **`head_norm`**, a layer normalisation. It computes the mean $\mu$ and the standard deviation
   $\sigma$ of the 32 numbers, and returns $\gamma_c (x_c - \mu)/\sigma + \beta_c$ for each
   position $c$, with learned weights $\gamma_c$ and biases $\beta_c$.
2. **`head`**, a 1×1 convolution: a weighted sum of those 32 numbers, with 32 learned weights
   $h_c$ for $v$ and a bias $b_v$. The result is $\Delta v$, the predicted change of $v$ at that
   cell over the next 100 simulator steps (the emulator adds it to the current $v$).

There is no activation function after block 6. The only non-linear step is the division by
$\sigma$, the overall size of the token.

### 2.2 The token as a sum of features

The SAE writes each token as a sum of its features plus a small error:

$$x_c = \sum_f a_f\, d_{f,c} + e_c ,$$

where $a_f$ is the activation of feature $f$ at this cell (at most 16 are non-zero), $d_f$ is
the feature's **decoder column** (32 fixed numbers, learned by the SAE) and $e$ is the part of
the token the SAE does not reconstruct.

### 2.3 The exact decomposition

Putting the two together: subtracting the mean $\mu$ is linear, so
$x_c - \mu = \sum_f a_f (d_{f,c} - \bar d_f) + (e_c - \bar e)$, where a bar means the mean over
the 32 positions. If we **hold $\sigma$ at its actual value for this cell**, everything left is
linear, and the predicted change of $v$ becomes

$$\Delta v \;=\; \sum_f \frac{a_f\, w_f}{\sigma} \;+\; \frac{1}{\sigma}\sum_c h_c\,\gamma_c\,(e_c-\bar e)
\;+\; \Big(\sum_c h_c\,\beta_c + b_v\Big),$$

with the **write** of feature $f$

$$w_f = \sum_c h_c\,\gamma_c\,\big(d_{f,c} - \bar d_f\big).$$

In words:

* **contribution of feature $f$** = activation × write ÷ σ. The activation depends on the cell;
  the write is one fixed number per feature; σ depends on the cell but is the same for all
  features in it;
* **the write** combines the feature's decoder column (from the SAE) with the head's weights for
  $v$ (from the emulator): multiply them position by position and add up the 32 products. A
  positive write means the feature adds $v$, a negative write that it removes $v$. The factors
  $\gamma_c$ are all close to 1 and the mean subtraction is a small correction;
* **the error piece** is the part of the prediction carried by what the SAE does not reconstruct;
* **the constant** comes from the biases and is the same in every cell.

All values below are converted from the emulator's standardised units to real $v$ units
(multiplied by the standard deviation of $v$ in the training data).

**Check.** At every cell of every event used below, the contributions plus the error piece plus
the constant equal the emulator's actual prediction to within $1.4 \times 10^{-6}$ in
standardised units. The decomposition is exact, not an approximation.

### 2.4 A real example

One event from simulation seed 9, at the last moment before the blob separates. We compare the
cell at the waist (the thin neck where the blob will break) with the centre of a matched
blob that does not split (section 3.1). σ is 2.44 at the waist and 2.48 at the control.

| feature | activation (waist) | contribution (waist) | activation (control) | contribution (control) | waist − control |
|---|---|---|---|---|---|
| 429 (write +0.042) | 5.2 | +0.090 | 7.8 | +0.133 | **−0.043** |
| 117 (write −0.028) | 9.0 | −0.103 | 6.2 | −0.070 | **−0.033** |
| 252 (write −0.010) | 0 | 0 | 7.5 | −0.032 | **+0.032** |
| 474 (write −0.005) | 3.2 | −0.007 | 0 | 0 | −0.007 |
| 403, 336, 213, 307, 384 together | 0.6–1.0 each | −0.011 | 0 | 0 | −0.011 |
| 395 (write +0.016) | 0 | 0 | 0.8 | +0.005 | −0.005 |
| other features, error piece, constant | | | | | |
| **predicted Δv** | | **−0.046** | | **−0.007** | **−0.040** |

For example, the contribution of 117 at the waist is $9.0 \times (-0.028) / 2.44 = -0.103$.

The emulator predicts that the waist loses $v$ about 0.04 faster than the control. The
largest part of that difference is **429**, which adds $v$ (positive write) but is weaker at
the neck: the neck is **refilled less**. Next comes **117**, which removes $v$ and is stronger
at the neck. **252** works the other way: it drains blob centres, not necks. And a small group
of features (403, 336, 213, 307, 384) is on only at the neck and removes a little $v$ there.

## 3. Attribution at the waist of a splitting blob

### 3.1 Events and regions

We use exactly the events of the [division study](DIVISION_STUDY.md#3-what-happens-at-the-waist):

* six Gray-Scott simulations: seeds **9, 14, 35** are the **discovery** seeds, used to choose
  features; seeds **39, 40, 44** are the **evaluation** seeds, used only to check that the
  choice holds;
* **158 splitting events** with a clean two-peaked parent and a matched control (21, 27, 35
  from the discovery seeds and 22, 28, 25 from the evaluation seeds);
* the state is the **last one before the blob separates**; the emulator predicts the next one;
* two regions per event: the **waist**, the 3×3 cells around the lowest-$v$ cell on the line
  between the two peaks; and the **control**, the 3×3 cells around the brightest cell of a
  blob of similar size, present at the same time, that does not split in the next three states.

For every feature we average its contribution over the 9 waist cells and over the 9 control
cells, take **waist − control**, and average over events. On average the emulator predicts
$\Delta v = -0.071$ per call at the waist and $-0.024$ at the control: the waist loses $v$
**0.047 faster**. The question is which features make up that difference.

### 3.2 The ranking

![Which features make the waist drain faster](figures/attribution/ranking.png)

*Figure 1 — the 15 features with the largest waist − control contribution. Grey bars: the
discovery seeds, used to choose. Red markers: each evaluation seed separately. Negative values
mean the feature makes the waist lose $v$ faster than the control; positive values mean it
works against that. An asterisk marks a candidate (section 3.3).*

**How to read it.** The red markers sit on the grey bars for every feature: what was found on
the discovery seeds holds on the three evaluation seeds.

* **429 (−0.044)** is by far the largest. It is the feature that adds $v$ (write +0.042), and it
  is weaker at the waist: the neck is starved of new $v$.
* **117 (−0.021)** removes $v$ and is stronger at the waist.
* **252, 81, 70 (positive)** remove $v$ from blob centres more than from necks, so they work
  against splitting.
* A group of smaller features, **474, 403, 506, 395, 213, 307, 336, 384**, each adds a little
  to the faster loss at the waist.

### 3.3 The candidates

A feature is a **candidate** if its waist − control contribution is below −0.001 (about 2% of
the 0.047 difference) on the discovery seeds **and** negative on each of the three evaluation
seeds. Ten features pass:

| feature | write | on in (% of cells) | waist − control, discovery | evaluation seeds 39 / 40 / 44 | events with negative value |
|---|---|---|---|---|---|
| 429 | +0.042 | 35% | −0.0443 | −0.040 / −0.039 / −0.035 | 91% |
| 117 | −0.028 | 60% | −0.0207 | −0.019 / −0.022 / −0.019 | 97% |
| 474 | −0.005 | 76% | −0.0043 | −0.005 / −0.004 / −0.004 | 94% |
| 403 | −0.009 | 7% | −0.0030 | −0.004 / −0.004 / −0.003 | 87% |
| 506 | −0.014 | 6% | −0.0018 | −0.002 / −0.002 / −0.002 | 82% |
| 395 | +0.016 | 72% | −0.0014 | −0.001 / −0.001 / −0.001 | 59% |
| 213 | −0.005 | 3% | −0.0012 | −0.001 / −0.001 / −0.002 | 89% |
| 307 | −0.007 | 3% | −0.0012 | −0.001 / −0.002 / −0.001 | 72% |
| 336 | −0.007 | 3% | −0.0012 | −0.001 / −0.001 / −0.001 | 83% |
| 384 | −0.005 | 7% | −0.0011 | −0.001 / −0.001 / −0.002 | 91% |

*Write: what one unit adds to Δv before dividing by σ (σ is about 2.4), in $v$ units per call.
"On in": share of cells of the validation dataset where the feature is active. Last column:
share of the 158 events in which waist − control is negative.*

A negative waist − control can arise in two ways. A feature that **removes** $v$ (negative
write) can be **stronger** at the waist: 117, 474, 403, 506, 213, 307, 336 and 384. Or a feature
that **adds** $v$ (positive write) can be **weaker** at the waist: 429 and 395, which feed
normal blobs and are switched down at necks.

### 3.4 Does attribution predict what removing a feature does?

Attribution is exact for the prediction as it is (section 2.3), but section 1.5 warned that
it need not equal the effect of removing a feature, because removal also changes σ. We check:
for each candidate we remove it for **one** call and measure the actual change of the waist −
control difference.

| removed | attribution predicts | actual change | correlation over the 158 events |
|---|---|---|---|
| 429 | +0.041 | +0.059 | 0.99 |
| 117 | +0.020 | +0.034 | 0.69 |
| 474 | +0.004 | **−0.001** | **0.20** |
| 403 | +0.003 | +0.003 | 0.95 |
| 506 | +0.002 | +0.001 | 0.86 |
| 395 | +0.001 | +0.001 | 0.99 |
| 213 | +0.001 | +0.0004 | 0.68 |
| 307 | +0.001 | +0.0007 | 0.92 |
| 336 | +0.001 | +0.0005 | 0.79 |
| 384 | +0.001 | +0.0005 | 0.60 |
| the 7 features of section 4 together | +0.011 | +0.008 | 0.85 |

*A positive number means that removing the feature makes the waist lose $v$ less fast relative
to the control.*

For most candidates the attribution is a good guide to the effect of removal, in sign and
roughly in size. The exception is **474**: it is a large feature in most cells, so removing it
shrinks σ, which magnifies everything else in the cell, mainly the drain of 117. The two effects
cancel. Attribution alone would have overrated 474.

## 4. From attribution to control: steering the group

Attribution gives candidates for one prediction. To know whether they **control** splitting
over many calls, we steer them as in the [steering study](STEERING_STUDY.md): multiply the
features by a number $m$ at every cell and every call, run 32 validation starts for 10 calls,
and count splits. Note that this is **different data** from the attribution: the features were
chosen on the division events of six separate simulations, and the test runs from the
validation dataset.

### 4.1 Which candidates to steer together

We want features that change **splitting**, not features that change the whole pattern. So we
first remove each candidate on its own and look at the number of blobs and at the share of the
grid they cover after 10 calls. A candidate is excluded if removing it changes either by more
than 20%.

| removed alone (0x) | blobs (untouched: 17.8) | area covered by blobs | splits per call (untouched: 0.52) | verdict |
|---|---|---|---|---|
| 429 | **0 (−100%)** | **−100%** | 0 | excluded: all spots die |
| 117 | 19.3 (+9%) | **+31%** | 0.53 | excluded: spots grow |
| 474 | **13.4 (−25%)** | −15% | 0.47 | excluded: fewer, fused spots |
| 395 | 17.5 (−2%) | −6% | 0.35 | kept |
| 403 | 18.9 (+6%) | +2% | 0.56 | kept |
| 506 | 18.2 (+2%) | 0% | 0.54 | kept |
| 213 | 17.7 (−1%) | −2% | 0.53 | kept |
| 307 | 17.8 (0%) | 0% | 0.53 | kept |
| 336 | 17.8 (0%) | −1% | 0.53 | kept |
| 384 | 17.6 (−1%) | −1% | 0.54 | kept |

The rule separates the candidates clearly: the three excluded ones change the pattern by 15% to
100%, all the others by 6% or less. 429 and 117 are the two main $v$ features of the emulator
(117 predicts local $v$ with R² 0.84, README section 5.2), and 474 is the "number of spots"
dial of the steering study. Changing them changes everything, so a change in splits would mean
little. Seven features remain, the **waist group**: **403, 506, 395, 213, 307, 336, 384**.

### 4.2 Steering the waist group

![The waist group removed and reversed](figures/attribution/group/rollout.gif)

*Figure 2 — one validation start, over 12 calls. Top row: $v$ with the waist group removed (0x),
untouched (centre) and reversed (−3x); white outlines are the blobs of the untouched run, and
each title gives the splits so far. Bottom row: each steered run minus the untouched run (red =
more $v$, blue = less).*

**How to read it.** Untouched, the blobs split 4 times in 10 calls; removed, 2 times;
reversed, once. The elongated, two-lobed blobs that pinch off in the untouched run mostly stay
in one piece when the group is reduced. The bottom row shows that the
reversed run also has slightly less $v$ in the gaps (blue background) and that the spots shift a
little to the right.

![The waist group dose response](figures/attribution/group/dose_response.png)

*Figure 3 — the result for each multiplier (x-axis), averaged over the 32 starts. Solid line:
steered runs; dashed line: untouched run. Panels: splits per call; merges per call; number of
blobs after 10 calls.*

| $m$ | −5x | −3x | −2x | −1x | 0x (removed) | 0.5x | 1x | 2x | 3x |
|---|---|---|---|---|---|---|---|---|---|
| splits per call | 0.05 | 0.06 | 0.13 | 0.23 | 0.35 | 0.45 | 0.52 | 0.77 | 1.01 |
| change in splits | −90% | **−88%** | −75% | −55% | **−33%** | −13% | | **+49%** | +95% |
| starts with fewer splits | 29/32 | 29/32 | 27/32 | 27/32 | 22/32 | 17/32 | | 2/32 | 0/32 |
| blobs after 10 calls | 17.4 | 17.3 | 17.1 | 17.2 | 17.6 | 18.2 | 17.8 | 15.4 | 12.9 |

**How to read it.** The left panel is a dial: the number of splits goes up steadily with the
multiplier, from almost none at −5x to twice as many at 3x. On the reducing side the right panel
stays on the dashed line: the blobs are still there (17.3 against 17.8 at −3x), they just stop
splitting. Merges stay low (0.04–0.09 per call). On the enhancing side, from 2x on, there are
fewer blobs and more merges: the pattern starts to churn.

### 4.3 Inside the group

Is every member needed? We steer **395** alone and the **group without 395**:

| | 0x (removed) | −1x | −3x (reversed) | 2x (doubled) |
|---|---|---|---|---|
| waist group (7 features) | −33% | −55% | **−88%** | +49% |
| 395 alone | −33% | −58% | — | +45% |
| group without 395 (6 features) | +6% | −9% | −37% | −9% |

*Change in splits per call relative to the untouched run (0.52), 32 starts. Blobs stay between
16.8 and 18.6 in every case except 395 doubled (14.9).*

**395 does much of the work.** Alone, it already gives the dial: fewer splits when removed,
more when doubled. 395 is a feature that **adds** $v$ (positive write), is on in most of the grid
and is switched off at necks. So, like 429 but without destroying the pattern, it controls how
well blobs are fed: reduce it and blobs, now fed less everywhere, no longer form the thin
starved neck that breaks.

**The six neck features alone are weak.** Removing them does nothing; only reversing them gives
−37%, and doubling them does not add splits. They strengthen the effect of 395 (at −1x: −55%
together, −58% for 395 alone; together at −3x: −88%), but they are not a lever on their own. This
is the same story as 213 in the steering study: being active at the neck is not enough to
control the split.

### 4.4 Conclusion

* **Attribution** shows how the emulator makes a waist lose $v$ faster than a normal blob:
  mostly by **feeding the neck less** (429, and 395) and **draining it more** (117 and a small
  group of neck features). This holds on the evaluation seeds and in nearly every event.
* **Steering** shows which of these the emulator uses to control splitting without changing
  the rest of the pattern. Turning the seven-feature waist group down stops most splits
  (−88% at −3x, fewer splits in 29 of 32 starts) while the blobs survive; turning it up
  doubles them. Most of the effect comes from 395, a broad "feed" feature that is switched off
  at necks; the neck-specific features help but do not control the split alone.
* **Attribution finds candidates; steering decides.** 213 and the other neck features have
  the clearest attribution at the waist but little control, 474 has a clear attribution but
  its removal does not act as predicted, and the strongest lever, 395, has one of the smallest
  attributions.

## 5. Limitations

* **Events are defined by a detector.** Splits, waists and controls come from thresholding
  $v$ at 0.2 and linking overlapping blobs; a different detector could give different events.
* **The six simulations were explored before**, in the division study; they are not a fresh
  blind test. The steering test uses different data (the validation dataset), but that dataset
  also selected the emulator's checkpoint.
* **Two thresholds are our choice:** −0.001 for a candidate and 20% for excluding a
  pattern-wide feature. Features 450 and 155 just miss the first threshold (−0.0009 and −0.0008).
* **Attribution is for one prediction with σ held fixed.** Section 3.4 shows where this
  matters (474).
* **The steering effect is measured in the emulator, not in the real equations.** Reversing a
  feature (negative multipliers) puts the model in states it never saw in training; the reversed
  runs also have slightly smaller spots (18% less area at −3x) and drift sideways.
* **32 starts and 10 calls.** Counts per start are small (about 5 splits per start in the
  untouched run), so per-start numbers are noisy; the means and the count of starts with fewer
  splits are more reliable.
