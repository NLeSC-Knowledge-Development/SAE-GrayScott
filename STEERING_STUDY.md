# Steering block-6 features

[Back to the main README](README.md#6-steering-features)

Section 5 of the README shows which features go together with physical quantities. That is a
correlation: it does not show that the model **uses** a feature to make its prediction.
**Steering** tests this directly: we change one feature inside the running emulator and watch
what the emulator does.

## Contents

- [1. What steering is](#1-what-steering-is)
- [2. Feature 402: pushing spots left and right](#2-feature-402-pushing-spots-left-and-right)
- [3. Feature 474: splitting blobs](#3-feature-474-a-dial-for-the-number-of-spots)
- [4. Feature 213: splitting blobs n2](#4-feature-213-a-marker-of-splitting-not-a-cause)

## 1. What steering is

At every emulator call and at every grid cell, right after block 6:

1. the SAE turns the cell's 32 numbers into its 512 feature activations;
2. the activation $z_f$ of the chosen feature is multiplied by a number $m$;
3. the change is added back to the 32 numbers along the feature's decoder column $d_f$:
   $\text{token}' = \text{token} + (m-1)\,z_f\,d_f$;
4. the emulator finishes the call from the edited numbers.

$m = 1$ leaves the model untouched, $m = 0$ removes the feature, $m = 8$ makes it 8 times
stronger and $m = -3$ reverses it and makes it 3 times stronger. Nothing else in the token
changes. The edit is applied at every cell, but a feature only has an effect where it is on, so
the model itself decides where the edit acts.

We start from 32 evenly spaced states of the validation dataset and let the emulator run on its
own for 10 calls (1,000 simulator steps), once untouched and once for each value of $m$. Every
steered run is compared with the untouched run from the same starting state.

## 2. Feature 402: pushing spots left and right

*What to run* (after training the emulator and the SAE, README sections 3–4):

```bash
python -m steering.steer --data data/gray_scott.npz --model-dir model \
  --out figures/steering/feature_402 --features 402 --label "Feature 402" \
  --doses -30 -20 -12 -8 -5 -3 -2 -1 0 2 3 5 8 15 30 60 100 \
  --gif-doses -3 1 8 --gif-names "push left: -3x" "push right: 8x"
```

It writes the two figures below and `dose_response.json` with every number per starting state.

**Why 402.** The [feature study](FEATURE_STUDY.md#feature-402--horizontal-spatial-gradient)
shows that 402 is on where $v$ decreases from left to right, which is the **right-hand edge**
of a spot. Where it is on, it adds a little $v$ to the prediction. So we expect that amplifying
402 makes spots grow on their right side and drift right, and that reversing it makes them
drift left. A clear, visible prediction makes 402 a good first test of steering.

![Feature 402 steered left and right](figures/steering/feature_402/rollout.gif)

*Figure 1 — one validation start, over 12 calls. Top row: $v$ with 402 reversed (−3x, left),
untouched (centre) and amplified (8x, right). White outlines show where the blobs are in the
untouched run. Bottom row: each steered run minus the untouched run at the same call; red
means more $v$, blue less.*

**How to read it.** In the top row, the spots on the left sit to the left of the white
outlines and the spots on the right sit to their right. In the bottom row every spot becomes a
red–blue pair: red where the spot has moved to, blue where it was. The pairs point left for
−3x and right for 8x. The spots keep their shape; they move.

![Feature 402 dose response](figures/steering/feature_402/dose_response.png)

*Figure 2 — the result for each value of $m$ (x-axis). Solid line: the steered runs, averaged
over the 32 starts. Dashed line: the untouched run. Panels, left to right: how far the pattern
has moved sideways after 10 calls (cells, + = right; median rather than mean, because a start
whose pattern gets scrambled gives a meaningless shift); splits per call; merges per call;
number of blobs after 10 calls. Splits and merges are counted with the detector of the
[division study](DIVISION_STUDY.md).*

**How to read it.** The left panel is the main result: the shift grows steadily with $m$.

| $m$ | −30x | −3x | −1x | 0x (removed) | 2x | 8x | 100x |
|---|---|---|---|---|---|---|---|
| shift after 10 calls (cells) | −6.6 | −3.7 | −1.7 | −0.7 | +0.5 | +2.1 | +4.6 |

* **The direction matches the prediction.** The shift grows smoothly and levels off at about
  6–7 cells to the left and 4–5 to the right.
* **Removing 402 (0x) moves spots 0.7 cells left.** So in the normal model 402 gives a small
  push to the right, which the rest of the model balances.
* **Side effects** (the other three panels): pushing right adds blobs (21.9 at 8x, against
  17.8 untouched). Very strong pushes in either direction reduce splits (0.34 per call at −30x
  and 0.32 at 100x, against 0.52) and scramble the pattern of some starts. For moderate values
  ($-3 \le m \le 8$), splits and merges stay close to the untouched run.

**Conclusion.** The model really uses 402: turning this one feature up or down moves the spots
sideways, in the direction its activity pattern predicts, by an amount set by the multiplier.

## 3. Feature 474: splitting blobs

*What to run:*

```bash
python -m steering.steer --data data/gray_scott.npz --model-dir model \
  --out figures/steering/feature_474 --features 474 --label "Feature 474" \
  --doses 0 0.25 0.5 2 3 5 10 --plots blobs coverage background splits \
  --gif-doses 0 0.5 1 3
```

**Why 474.** In the [division study](DIVISION_STUDY.md#3-what-happens-at-the-waist), 474 is
on in about 99% of waist cells (the thin neck of a blob about to split), and about 2.7 times
stronger there than at the centre of other blobs. It is not a waist-only feature, though: it is
on in about three quarters of all cells, mostly in the gaps between spots, and off in spot
cores. So we ask: does the model use 474 to shape the spots and the gaps between them?

Here we test three cases: **removed** (0x), **diminished** (0.25x, 0.5x) and
**enhanced** (2x to 10x).

![Feature 474 removed, diminished and enhanced](figures/steering/feature_474/rollout.gif)

*Figure 3 — one validation start, over 12 calls. Top row: $v$ with 474 removed (0x),
diminished (0.5x), untouched and enhanced (3x); white outlines are the blobs of the untouched
run, and each title gives the splits so far. Bottom row: each steered run minus the untouched
run (red = more $v$, blue = less).*

**How to read it.** With 474 **removed**, there are fewer spots, several neighbouring spots
have fused into larger blobs, and a fine grid-scale ripple appears in places (bottom right),
a sign that the model is now outside the situations it was trained on. **Diminished** (0.5x)
is the same change, milder. **Enhanced** (3x), there are more spots, smaller and more
elongated, and more splits (6 against 4 untouched). In every steered run the pattern also
drifts sideways, which is why the bottom row shows red–blue pairs.

![Feature 474 dose response](figures/steering/feature_474/dose_response.png)

*Figure 4 — the result for each multiplier (x-axis), averaged over the 32 starts. Solid line:
steered runs; dashed line: untouched run. Panels, left to right: number of blobs after 10
calls; fraction of the grid inside blobs; mean $v$ outside blobs (the gaps); splits per call.*

| | 0x (removed) | 0.25x | 0.5x (diminished) | 1x (untouched) | 2x | 3x (enhanced) | 5x | 10x |
|---|---|---|---|---|---|---|---|---|
| blobs after 10 calls | 13.4 | 14.2 | 15.4 | 17.8 | 21.4 | 22.4 | 20.7 | 22.3 |
| fraction of grid in blobs | 0.153 | 0.162 | 0.165 | 0.181 | 0.179 | 0.185 | 0.191 | 0.183 |
| mean $v$ in the gaps | 0.032 | 0.036 | 0.038 | 0.043 | 0.045 | 0.043 | 0.041 | 0.041 |
| splits per call | 0.48 | 0.44 | 0.47 | 0.52 | 0.61 | 0.66 | 0.71 | 1.57 |
| merges per call | 0.05 | 0.05 | 0.05 | 0.03 | 0.04 | 0.11 | 0.35 | 0.98 |
| sideways shift (cells) | −2.8 | −2.3 | −1.6 | 0 | +2.9 | +3.8 | +4.3 | +4.5 |

**How to read it.**

* **Removed or diminished:** fewer blobs (13.4 instead of 17.8 when removed, −25%), less of the
  grid covered by spots, slightly fewer splits. The gaps also contain *less* $v$, not more,
  even though 474 itself removes $v$ where it is on: its effect works through the rest of the
  model, not only through what it writes directly.
* **Enhanced:** more blobs (+20–26% from 2x to 3x) and more splits (+18% at 2x, +28% at 3x).
  From 5x on, merges rise sharply as well (0.98 per call at 10x against 0.03): spots keep
  splitting and fusing again, so the pattern churns rather than settling.
* **Side effect:** the whole pattern drifts sideways, left when 474 is reduced and right when it
  is enhanced (last row). Like 402, 474 carries some left-right asymmetry.

**Conclusion.** 474 works as a **dial for how many spots there are**: less 474 gives fewer,
partly fused spots; more 474 gives more, smaller spots that split more often. It is a broad
"shape of the pattern" feature, active in most gaps, not a specific switch for splitting:
changing it changes the whole pattern, and the extra splits come together with extra blobs,
extra merges at high doses and a sideways drift. So it is not a good feature to control the blob splitting, it is a more general feature.

## 4. Feature 213: blob splitting n2

*What to run:*

```bash
python -m steering.steer --data data/gray_scott.npz --model-dir model \
  --out figures/steering/feature_213 --features 213 --label "Feature 213" \
  --doses 0 0.25 0.5 2 3 5 10 20 --plots splits merges blobs --gif-doses 0 0.5 1 20
```

**Why 213.** The [division study](DIVISION_STUDY.md) found that 213 rises before a blob
separates, peaks at separation and is on mostly at the waist. It is rare (about 3% of all
cells), so it is the best single candidate for a "split here" signal. If the model used it to
split blobs, then removing or diminishing it should give fewer splits, and enhancing it more.

![Feature 213 removed, diminished and enhanced](figures/steering/feature_213/rollout.gif)

*Figure 5 — one validation start, over 12 calls. Top row: $v$ with 213 removed (0x),
diminished (0.5x), untouched and enhanced (20x); white outlines are the blobs of the untouched
run, and each title gives the splits so far. Bottom row: each steered run minus the untouched
run.*

**How to read it.** Removed and diminished, the field is practically **identical** to the
untouched run: the white outlines sit exactly on the spots and the bottom panels are blank.
The splits are the same too (4 in every run at call 10). Only a very large enhancement (20x)
changes the field: the spots shift a little, but they still split as often.

![Feature 213 dose response](figures/steering/feature_213/dose_response.png)

*Figure 6 — the result for each multiplier, averaged over the 32 starts. Solid line: steered
runs; dashed line: untouched run. Panels: splits per call; merges per call; number of blobs
after 10 calls.*

| | 0x (removed) | 0.25x | 0.5x (diminished) | 1x (untouched) | 2x | 3x (enhanced) | 5x | 10x | 20x |
|---|---|---|---|---|---|---|---|---|---|
| splits per call | 0.53 | 0.52 | 0.52 | 0.52 | 0.52 | 0.52 | 0.49 | 0.47 | 0.45 |
| merges per call | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.04 | 0.02 | 0.03 | 0.02 |
| blobs after 10 calls | 17.7 | 17.6 | 17.8 | 17.8 | 17.8 | 17.9 | 18.0 | 18.4 | 18.9 |

**How to read it.** All three lines stay on the dashed line.

* **Removed or diminished:** no change at all in splits, merges or blobs.
* **Enhanced:** no change up to 3x. Only at 10x–20x do splits drop slightly (0.45 at 20x, −13%),
  the *opposite* of what a "split here" signal would do.

**Conclusion.** The model does **not** use 213 to decide whether a blob splits. 213 **marks**
where and when splits happen, which is why it looked so promising in the division study, but
removing it does not prevent a single split. Something else in the model must produce the
split; README section 7 introduces feature attribution to find out what.
