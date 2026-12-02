# PHASE0.md — Phase 0: End-to-End Baseline

---

## Plain-English Summary (Read This First)

### What We Were Trying to Do

Before building the smart "accept/reject" system that is the actual thesis, we needed to answer: **"If we just train on everything — every sample, no filtering, no decisions — how accurate does the model get?"** That answer becomes the ceiling. Every future phase is judged against it.

Think of Phase 0 as building the racetrack before timing any cars. Without knowing what 100% of the data gives you, you can't claim that 50% of the data gives you "almost the same result."

### What We Actually Built

We built the entire training pipeline from scratch:

1. **The model** — a small 2-layer convolutional neural network (CNN) for classifying MNIST handwritten digits (0–9). No BatchNorm (it breaks when you train one image at a time). Simple architecture, nothing fancy.

2. **The streaming loop** — instead of training on batches of 32 or 256 images like normal deep learning, we feed images **one at a time**, in sequence. This is the "streaming" constraint of the thesis. Every image is seen exactly once, in order, and the model updates immediately after seeing it.

3. **The noise injector** — for one of the two runs, we artificially corrupted 10% of the labels before training. Specifically, we changed each corrupted label to whatever wrong class the model was most confident about at the start of training. This is the TracIn adversarial protocol — the hardest kind of label noise, not random flipping.

4. **The eval runner** — every 1000 samples, we pause, run the model on the full 10,000-image test set, and record accuracy. This gives us the "learning curve" — how accuracy climbs as training progresses.

5. **Accept everything** — in Phase 0, there is no filter. Every sample gets `score = 1.0` and `accept = True`. The scorer and accept functions are literal one-liners. This is intentional: we want the upper bound, not a smart system.

### The Two Runs

**Run 1 (Clean data, 10% noise) — FAILED**
Both runs got ~10-11% accuracy, which is random chance for 10-class MNIST. The model learned nothing. The dead giveaway: the noisy run (11.35%) "outperformed" the clean run (10.32%) — impossible if anything real was being learned. Both runs were predicting digit "1" for everything (class 1 appears 11.35% of the time in MNIST).

Root cause: learning rate 0.01 is too high when training one image at a time with no normalization. Each update was pulling the weights in a random direction, and with high momentum (0.9), bad updates compounded fast. The model diverged immediately.

**Run 2 (Fixed: lr=0.001) — WORKED**
Dropping learning rate 10x (from 0.01 to 0.001) fixed it completely.
- Clean data: **98.20% accuracy** in 104 seconds
- 10% corrupted labels: **96.39% accuracy** in 105 seconds

### What the Numbers Mean

**98.20% (clean ceiling)** — If you train on all 60,000 MNIST images, one pass, no filtering, this is what you get. This is the ceiling for all future experiments. Any filtering method that claims to use less data must get close to this number.

**96.39% (noisy floor)** — If you train on all data but 10% of labels are wrong (adversarially), you drop 1.81%. This is the baseline without any noise filtering. Phase 1's job is to detect and reject those bad samples, which should push accuracy back up toward 98.20%.

**-1.81% degradation** — This is small. 10% adversarial noise only costs 1.81% accuracy when you train on everything. This is actually a hard problem for a filter to solve: the noise is subtle enough that the model partially learns through it. A good filter needs to be sharper than the model's implicit robustness.

**Noise recovery = N/A** — In Phase 0, all scores are 1.0 (we accept everything equally). So when we ask "did the filter assign low scores to the bad samples?" — there is no filter, so all scores tie. This metric is degenerate here and will be meaningful starting Phase 1.

### What This Means for Phase 1

Phase 1 introduces actual filtering. For each incoming sample, we will:
1. Compute the gradient (how much this sample wants to change the model weights)
2. Compare it to a running reference direction (what direction has been useful so far)
3. Score the sample based on that comparison
4. Accept if score is high enough, reject otherwise

The **two numbers to beat:**
- Accuracy with filtering must stay above **96.39%** (otherwise filtering hurts more than noise does)
- Noise recovery at top 20% inspected must beat random chance (>10% = better than nothing, target is >80%)

The **fixed config that carries forward:** SGD lr=0.001, momentum=0.9, no BatchNorm, batch=1, seed=42, MNIST, 60k samples, 1 epoch.

---

## What This Phase Tests
Verify the full pipeline works end-to-end before adding any filtering — train on all data, accept every sample, log all 4 evaluation metrics.

## Goal
Establish accuracy ceiling. Every later phase compares against these numbers.

## Implementation Plan
- Model: 2-layer CNN, no BatchNorm, batch=1 (same as Phase 1 prototype)
- Accept every sample: score = 1.0, no threshold, no reference direction
- Log after every sample (or every N): test accuracy, selection rate (=100%), loss
- Final report: accuracy ceiling, total train time, samples seen

## Fixed Variables
- Dataset: MNIST
- Model: 2-layer CNN, no BN
- Batch size: 1
- No noise injection in Phase 0 (clean baseline)

## Files
- `experiments/phase0_baseline.py`
- Results → `results/phase0_baseline/`

---

## Run 1 Results — SGD lr=0.01, no norm, batch=1

| Metric | Clean | Noisy 10% |
|--------|-------|-----------|
| Final test acc | 10.32% | 11.35% |
| Selection rate | 100% | 100% |
| Train time | 339s | 321s |

**FAILED — model not learning.** Both runs at ~10-11% = random chance (10 MNIST classes).
Noisy "outperforming" clean is the smoking gun — both collapsed to predicting majority class (class=1, freq=11.35%).

**Root cause:** SGD lr=0.01 + batch=1 + no normalization → divergence.
Single-sample gradients are pure noise. No normalization = unstable feature scales. High momentum (0.9) amplifies bad updates.

**Fixes to try (in order):**
1. Lower LR: SGD lr=0.001 or 0.0001
2. Switch optimizer: Adam lr=0.001 (robust to gradient variance at batch=1)
3. Add LayerNorm (professor said "no BatchNorm" — LN is fine at batch=1)

---

## Run 2 Results — SGD lr=0.001, no norm, batch=1  ✓ WORKING

| Metric | Clean | Noisy 10% |
|--------|-------|-----------|
| Final test acc | 98.20% | 96.39% |
| Selection rate | 100% | 100% |
| Train time | 104s | 105s |
| Samples streamed | 60,000 | 60,000 |

**Degradation from noise:** -1.81% (clean 98.20% → noisy 96.39%)

**Noise recovery @ top 20%:** N/A — all scores=1.0, metric degenerate for Phase 0 (random chance)

---

## Phase 0 Finalized

**Winner:** SGD lr=0.001, no norm, batch=1 — full accept, 1 epoch over 60k MNIST samples.

**Accuracy ceiling:** 98.20% clean.  
**Noisy baseline (floor for Phase 1 to beat):** 96.39%.

**Surprise:** Single-sample SGD at lr=0.001 (no BN, no momentum tricks) reaches 98.2% — much higher than expected for a 1-epoch pass. BatchNorm is not necessary at batch=1 if LR is right. lr=0.01 caused total collapse (10% = random chance). The gap between lr=0.01 and lr=0.001 is enormous at batch=1.

**Fix for Phase 1:** Hold constant — SGD lr=0.001, momentum=0.9, no BN, batch=1, seed=42. Phase 1 must beat 96.39% noisy accuracy with filtering, approaching 98.20% ceiling. Noise recovery @ top 20% is the key new metric (Phase 0 is degenerate, Phase 1 will be real).

---
<!-- Phase 0 DONE -->
