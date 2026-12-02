# PHASE5.md — Phase 5: Reference Direction Comparison

---

## Context (Why This Phase Exists)

Phase 4 proved the combined score formula is correct but the reference direction (running mean of all accepted gradients) has no discriminative power. In 5120-dimensional space, the average of many gradients from 10 different classes is near-orthogonal to almost every individual gradient — cosine ≈ 0.5 for all samples regardless of whether they're clean or noisy. Combined score degrades to a scaled grad norm, giving 0% noise recovery.

The warmup contamination experiment (warmup = 0/500/1000/2000) confirmed this: noise recovery stays 0% regardless of warmup length. Problem is geometric, not contamination.

**Phase 5 question:** Which reference direction actually separates clean from noisy gradients?

---

## Fixed Variables

- Combined score formula: `‖g‖ × (1+cosine(g, ref))/2` — Phase 4 fixed, not changing
- Gradient: last-layer only (5120-dim)
- Budget: 50%, reservoir K=2000
- Noise: 10% TracIn adversarial (6000 mislabelled of 60000)
- Model: 2-layer CNN, no BN, SGD lr=0.001, momentum=0.9, seed=42

---

## Reference Directions Tested

### avg_grads (baseline — Phase 4 result reused)
Running mean of all accepted gradients since start of training. Phase 4: 0.1% noise recovery. The broken reference — included as baseline only.
- Warmup: 2000 (existing result, not re-run)

### recent_k50 (K=50)
Circular buffer of last 50 accepted gradients. Mean of buffer = reference. Much less diluted than all-time average. Motivated by: the model's useful gradient direction at time T is similar to its recent accepted gradients, not an average across all model states from epoch 0 to now.
- Warmup: 500 (seed buffer before filtering)

### adam_moment
Reads SGD's momentum buffer directly from `optimizer.state[fc.weight]['momentum_buffer']`. This is the optimizer's own exponential moving average (β=0.9) of gradients. Key property: consistent gradients (clean samples) accumulate in momentum; one-off noisy gradients decay fast (0.9^10 = 0.35 after just 10 steps). Fully free — already computed.
- Warmup: 0 (momentum builds from step 1 automatically)

### delta_w (parameter updates Δw)
Reference = mean of accepted weight changes. Before each accepted step, capture w_before. After optimizer.step(), delta_w = w_after - w_before. Accumulate via running mean. Direction of model's actual weight drift over time. Noisy sample gradients push weights in incoherent directions that cancel when averaged; clean sample gradients push consistently.
- Warmup: 0 (Δw starts meaningful immediately)

### probe_set ★ (TracIn-inspired gold standard)
Reference = gradient of loss on a fixed 256-sample probe set drawn from the test split (never trained on). Refreshed every 500 accepted samples. This is the oracle: it directly captures "what direction improves performance on clean held-out data." A training sample whose gradient aligns with this probe gradient is genuinely useful.
- Warmup: 0 (reference is external, available from step 0)
- Probe size: 256 samples (first batch of test_loader)

---

## Implementation Notes

**Loop addition:** `pre_step_fn` callback added to `stream_train` — called before `optimizer.step()`, used by `delta_w` to capture `w_before`.

**ProbeSetRef:** Refreshes reference by doing a forward+backward pass on the probe batch every 500 accepts. Switches model to eval() during refresh, back to train() after. Adds ~30 extra probe-pass computations over the full stream (negligible overhead).

**AdamMomentRef:** Reads live from optimizer state — no manual update needed. `update(gi)` is a no-op.

---

## Success Criteria

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| Noise recovery @top20% | > 50% | Beats Phase 4's best (loss_reject=49.8%) without accuracy loss |
| Noise recovery @top20% | > 80% | Beats TracIn CIFAR-10 benchmark — thesis main result |
| Test accuracy | ≥ 96.39% | At or above Phase 0 noisy floor — no accuracy-noise tradeoff |

**Thesis passes if:** any reference achieves >50% recovery with ≥96.39% accuracy.
**Thesis wins if:** probe_set or adam_moment achieves >80% recovery with ≥96.39% accuracy.

---

## Results — Rescaled Formula `‖g‖ × (1+cos)/2` (original runs)

| Reference    | Warmup | Test Acc | Sel%  | NoiseRec@20% |
|--------------|--------|----------|-------|--------------|
| avg_grads    | 2000   | 95.82%   | 50.2% | 0.1%         |
| recent_k50   | 500    | 96.00%   | 48.5% | 0.0%         |
| adam_moment  | 0      | 95.82%   | 49.1% | 0.0%         |
| **delta_w**  | 0      | **96.53%** | 48.4% | 0.0%       |
| probe_set    | 0      | 95.78%   | 48.9% | 0.0%         |

Phase 0 ref: clean=98.20% | noisy (no filter)=96.39%

## Results — Raw Formula `‖g‖ × cosine` (re-run, no rescaling)

| Reference    | Warmup | Test Acc | Sel%  | NoiseRec@20% | Acc Δ | Rec Δ |
|--------------|--------|----------|-------|--------------|-------|-------|
| avg_grads    | 2000   | 76.35%   | 49.2% | **46.0%**    | -19.5% | +45.9% |
| recent_k50   | 500    | 18.63%   | 50.2% | 3.5%         | -77.4% | +3.5% |
| adam_moment  | 0      | 11.35%   | 49.7% | 3.5%         | -84.5% | +3.5% |
| delta_w      | 0      | 84.49%   | 51.3% | 0.9%         | -12.0% | +0.9% |
| **probe_set**| 0      | **90.61%** | 50.4% | **17.7%**  | -5.2% | +17.7% |

Phase 0 ref: clean=98.20% | noisy (no filter)=96.39%

---

## Analysis — Raw Formula Re-run

Raw formula detects noise but destroys accuracy. The tradeoff severity depends entirely on reference stability.

### Why Recovery Improves with Raw Formula

With rescaled formula `‖g‖ × (1+cos)/2 ≥ 0`: noisy samples have large ‖g‖ × ~0.5 = large positive score → land in top 80% → not detected.
With raw formula `‖g‖ × cosine`: noisy samples have large ‖g‖ × slightly_negative_cosine = large negative → bottom 20% → detected.
The product amplifies tiny cosine differences by grad_norm magnitude. avg_grads: rescaled=0.1%, raw=46.0%. Same reference, formula change alone = +45.9%.

### Why Accuracy Collapses

The same raw formula that catches noise also rejects clean samples with negative cosine. How badly depends on reference **stability**:

**Volatile references (recent_k50: 19%, adam_moment: 11%):**
Recent_k50 = mean of last 50 accepted gradients. When 50 recent samples happen to cluster in one class (local streaming order), reference ≈ that class's gradient direction. Samples from other classes get negative cosine → rejected → catastrophic class imbalance in training → accuracy collapses to 11–19%.
Adam_moment (β=0.9) is even more volatile: recent samples dominate exponentially → same class-skew problem, worse severity.

**Stable references (avg_grads: 76%, probe_set: 90%):**
avg_grads accumulates ALL training history → very stable, slowly-changing direction → consistent cosine for all samples → noisy reliably negative, but many clean samples also weakly negative by chance → systematic clean rejection → 76% accuracy.
probe_set (external, fixed clean test gradient) is the most stable: never changes due to training noise. Higher accuracy (90.61%) because stable direction has lower false-positive rejection of clean samples. Best balance: 17.7% recovery with 90.6% accuracy.

**Summary of raw formula accuracy-recovery tradeoff:**

| Ref | Stability | Noise Rec | Accuracy | Verdict |
|-----|-----------|-----------|----------|---------|
| avg_grads | High | 46.0% | 76.35% | Best recovery, unacceptable accuracy |
| probe_set | Very High | 17.7% | 90.61% | Best accuracy/recovery balance — still below targets |
| delta_w | Medium | 0.9% | 84.49% | Neither goal met |
| recent_k50 | Very Low | 3.5% | 18.63% | Catastrophic |
| adam_moment | Very Low | 3.5% | 11.35% | Catastrophic |

No raw formula + global reference combination meets thesis targets (>50% recovery AND ≥96.39% accuracy). Reference direction stability is the dominant factor for accuracy, reference quality for recovery. Global references lack the discriminative power to achieve both simultaneously.

---

## Analysis — Rescaled Formula (original, all fail)

**All 5 references fail on noise recovery (0%). None meet success criteria.**

### Smoking Gun: probe_set = 0%

probe_set is the oracle reference — gradient of loss on 256 clean held-out test samples, refreshed every 500 accepts. If even the oracle fails, the problem is not "which reference" but the structure of the reference itself.

**Why probe_set fails:**
The 256 probe samples span all 10 MNIST classes (~25 per class). Probe gradient = average of 256 individual gradients across 10 classes. In 5120-dim space, averaging across multiple classes produces a near-zero direction relative to individual sample gradients. Result: cosine(gi, ref_probe) ≈ constant for ALL samples (clean and noisy alike) → combined score = scaled grad_norm → 0% noise discrimination.

This is the same geometric problem as avg_grads — just with a cleaner reference. The issue is not reference quality but reference structure.

### Root Cause Confirmed: Multi-class Averaging Destroys Direction

MNIST last-layer gradient shape: [10 × 512] = 5120 dims. For sample from class k:
- Clean (label=k, true=k): gradient concentrated in row k of weight matrix
- Noisy (label=k, true=j, j≠k): gradient concentrated in row j of weight matrix

Any reference that averages across multiple classes spreads across all 10 rows equally. Cosine of a single-class gradient (1/10 of dims active) with a 10-class average (all dims active equally) ≈ same constant for all samples. **No discrimination is mathematically possible.**

This means: `combined_score(gi, multi_class_ref)` ≡ `f(‖gi‖)` for all practical purposes.

### delta_w Best Accuracy: 96.53% (above noisy floor 96.39%)

delta_w selects samples whose gradient aligns with overall weight drift. This improves learning efficiency even without noise discrimination — it picks "directionally consistent" samples. This is a real positive result for data efficiency, just not for noise filtering.

### Why This Changes the Thesis Approach

Every reference direction tested (global average, recent window, momentum EMA, weight drift, clean probe set) fails for the same geometric reason: all are multi-class mixtures. The fix is not a better global reference — it's class-conditional scoring.

---

## Root Cause Fix: Class-Conditional Reference (Phase 6)

**Hypothesis:** For sample with claimed label yi = k, compare gi against ref_k (class-k specific reference). Clean samples have gradient aligned with ref_k; noisy samples (true class j ≠ k) do not.

**Why this works:**
- Clean sample (true=k, label=k): gi concentrated in row k → high cosine with ref_k
- Noisy sample (true=j, label=k): gi concentrated in row j → low cosine with ref_k
- ref_k is built only from accepted class-k samples → no cross-class contamination

**Variants to test:**
1. Per-class running mean: `ref[yi] = running_mean(accepted gradients where label=yi)`
2. Per-class probe set: `ref[yi] = gradient of loss on probe_set filtered to class yi`
3. Per-class adam momentum: read row `yi` of momentum buffer only
4. Per-class recent-K: `ref[yi] = mean of last K accepted gradients with label=yi`

**Predicted outcome:** Class-conditional cosine(gi, ref[yi]) will be high for clean samples (gradient rows match) and low for noisy samples (gradient rows don't match). This should recover the 49.8% noise recovery of loss_reject while maintaining delta_w-level accuracy.

---

## Warmup=2000 Ablation

All refs re-run with warmup=2000 to test whether longer force-accept period helps.

| Reference | W_default | Acc | Rec@20% | W=2000 | Acc | Rec@20% |
|-----------|-----------|-----|---------|--------|-----|---------|
| avg_grads | 2000 | 95.82% | 0.1% | 2000 | 95.82% | 0.1% |
| recent_k50 | 500 | 96.00% | 0.0% | 2000 | 95.67% | 0.0% |
| adam_moment | 0 | 95.82% | 0.0% | 2000 | 96.33% | 0.0% |
| delta_w | 0 | 96.53% | 0.0% | 2000 | **96.79%** | 0.1% |
| probe_set | 0 | 95.78% | 0.0% | 2000 | 96.27% | 0.0% |

**Finding:** Warmup length has zero effect on noise recovery. Confirms Phase 4 warmup experiment — geometric problem is independent of contamination. Accuracy varies ±0.5% with no consistent direction. delta_w warmup=2000 achieves 96.79% (highest accuracy seen yet).

---

## SCAFFOLD Experiments (Phase 5 Extension) — superseded, see SCAFFOLD_RESULTS.md

**2026-06-23 correction:** this section originally documented 5 variants (`scaffold_global_raw/classcond/rowk/full/oja`) and concluded SCAFFOLD needs a pretrained model to break a "cold-start" problem. That conclusion was wrong — those 5 variants all misused SCAFFOLD as a per-class/global running-mean reference scored with plain cosine, never the paper's actual correction mechanism. Code, notebooks, and results for all 5 were deleted; don't cite the numbers above (66.86%/34.6% etc.) — they no longer exist anywhere in the repo.

The real fix wasn't a pretrained model — it was putting the drift-correction term inside the accept/reject **score** itself rather than only applying it to the training gradient. `scaffold_driftconflict` gets 93.3% acc / 48.6% noise-rec@20% **from scratch**, no pretraining needed. Full writeup: [`SCAFFOLD_RESULTS.md`](SCAFFOLD_RESULTS.md) in this same folder.

---

## Phase 5 Summary

- **Winner (accuracy):** delta_w warmup=2000 — 96.79% test acc, above noisy floor
- **Winner (noise recovery + accuracy, SCAFFOLD track):** scaffold_driftconflict — 48.6% noise rec @ 93.3% acc, see [`SCAFFOLD_RESULTS.md`](SCAFFOLD_RESULTS.md)
- **Key findings:**
  1. Multi-class averaging + rescaled cosine = 0% noise recovery (geometric + formula)
  2. Raw cosine formula vs a global/per-class running-mean reference detects some noise but at a steep accuracy cost (see deleted-experiment note above — not a cold-start issue, just the wrong place to put the correction)
  3. SCAFFOLD's drift-correction term has to live in the score, not just the optimizer step — see `SCAFFOLD_RESULTS.md`
- **Next direction:** statistical validation of scaffold_driftconflict (3 seeds, noise-rate sweep, paired t-test vs best non-scaffold reference) per thesis statistical standards
