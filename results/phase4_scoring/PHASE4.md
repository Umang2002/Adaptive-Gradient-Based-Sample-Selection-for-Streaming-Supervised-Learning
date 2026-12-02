# PHASE4.md — Phase 4: Scoring Metric Comparison

---

## Plain-English Summary

Phase 1 proved the filtering pipeline works end-to-end and found that the combined scorer detects noise (37-46% recovery vs 10% random) but has infrastructure bugs. Phase 4 fixes those bugs and asks the core question:

**Which scoring metric best identifies mislabelled samples in a streaming setting?**

This is the central empirical claim of the thesis: that combined score (‖g‖ × alignment with reference) beats gradient norm alone (GraNd). If combined wins on noise recovery, the thesis has its main result.

---

## Infrastructure Fixes (from Phase 1 bugs)

### Fix 1 — Combined score rescaling
Old: `score = ‖g‖ × cosine(g, ref)` — range: negative to positive. Bimodal distribution.
New: `score = ‖g‖ × (1 + cosine(g, ref)) / 2` — range: [0, ‖g‖]. Always non-negative. Unimodal.

Samples opposing reference get score near 0 (not large negative). Budget approximation can now work.

### Fix 2 — Reservoir budget (replaces z-score approximation)
Old: z-score threshold assuming normality — completely broke for bimodal combined score.
New: rolling window of last K=2000 scores, threshold = empirical (1-budget)th percentile via `np.percentile`. No distribution assumption. Exact budget tracking.

### Fix 3 — Loop scorer signature
Old: `scorer(gi, step)` — scorer couldn't access loss or model output.
New: `scorer(gi, out, y, loss_val, step, ref)` — scorer gets everything it needs. No scorer needs its own forward pass.

### Fix 4 — Warmup increased: 1000 → 2000 samples
Phase 1 reference built on 1000 samples showed instability. 2000 gives more stable initial direction (3.3% of stream, still cheap).

---

## Metrics Compared

| Metric | Formula | Reference? | Interpretation |
|--------|---------|-----------|----------------|
| grad_norm | `‖g‖` | No | GraNd baseline — large gradient = impactful |
| loss_reject | `-L(fθ(xi), yi)` | No | Reject high-loss = reject noisy (negated so high score = accepted) |
| loss_accept | `+L(fθ(xi), yi)` | No | Accept high-loss = curriculum learning |
| el2n_reject | `-‖softmax(out) - one_hot(y)‖₂` | No | Reject high error = reject noisy |
| combined | `‖g‖ × (1+cosine(g,ref))/2` | Yes (avg) | Main method — direction + magnitude |
| alignment | `(1+cosine(g,ref))/2` | Yes (avg) | Direction only — ablation for combined |

Both loss directions tested: loss_reject (reject noisy, noise-filtering view) and loss_accept (curriculum view). One should clearly win on noise recovery metric.

---

## Fixed Variables

- Model: 2-layer CNN, no BN, SGD lr=0.001, momentum=0.9, seed=42
- Noise: 10% TracIn adversarial mislabelling
- Budget: 50% (reservoir K=2000, empirical percentile)
- Warmup: 2000 samples (accept all, build reference)
- Gradient: last-layer only (Phase 3 decision, carried forward)
- Reference: running mean of accepted gradients (fixed for all reference-based metrics)
- Similarity: cosine (fixed for this phase)

---

## Hypothesis

| Metric | Expected noise recovery | Reasoning |
|--------|------------------------|-----------|
| grad_norm | 40-50% | Phase 1 saw 37.8%; big gradient ≠ bad label |
| loss_reject | 50-65% | High loss correlates with mislabelling |
| loss_accept | < 40% | Curriculum direction wrong for noise filtering |
| el2n_reject | 50-65% | Similar signal to loss |
| **combined** | **> 65%, target > 80%** | Direction catches what norm misses |
| alignment | 50-60% | Direction alone, without magnitude power |

**Thesis passes if:** combined > grad_norm on noise recovery @ top 20%.
**Stretch goal:** combined > 80% (beats TracIn CIFAR-10 benchmark).

---

## Results

### Numbers

| Metric | Acc | Sel% | NoiseRec@20% | Time | Notes |
|--------|-----|------|--------------|------|-------|
| grad_norm | **96.69%** | 51.0% | 0.0% | 125s | best acc, zero noise detect |
| loss_reject | 93.88% | 52.6% | **49.8%** | 111s | best noise detect, worst acc |
| loss_accept | 96.47% | 51.4% | 0.0% | 114s | curriculum effect, no noise detect |
| el2n_reject | 93.84% | 52.6% | **49.8%** | 134s | identical to loss_reject |
| combined | 95.82% | 50.2% | 0.1% | 162s | thesis method — effectively zero detect |
| alignment | 46.68% | 47.4% | 30.0% | 145s | collapse, confirms magnitude is essential |

Phase 0 reference: clean=98.20%, noisy(no filter)=96.39%, random noise recovery=~10%

---

### Analysis — What Each Result Means

#### grad_norm: 96.69% accuracy, 0.0% noise recovery

The best accuracy of all metrics, and also the most revealing failure.

Noise recovery = 0.0% means mislabelled samples are concentrated at the **top** of the grad norm ranking, NOT the bottom. The bottom 20% by grad norm score (the "rejected" zone) contains essentially zero mislabelled samples. This confirms GraNd's known failure: mislabelled samples produce **large** gradients (model is very wrong → large loss → large gradient), so grad norm accepts noisy samples preferentially.

Yet accuracy is 96.69%, better than Phase 0 noisy (96.39%). Why? Budget=50% grad norm rejects low-gradient samples — samples the model has already learned well (easy, clean). Rejecting easy samples = implicit hard-sample curriculum. The model trains on the 50% harder samples, which are more informative even when some are noisy. This is an **active learning effect**, not noise filtering. Grad norm improves accuracy through a completely different mechanism than our thesis proposes.

#### loss_reject and el2n_reject: 49.8% noise recovery, 93.84% accuracy

Best noise detection. 49.8% of the bottom 20% by score are mislabelled — nearly 5× better than random chance (10%). The filter IS catching bad samples.

But accuracy dropped to 93.84%, worse than Phase 0 noisy (96.39%). The trade-off: rejecting high-loss samples means rejecting ALL hard samples, including hard-but-clean samples that are critical for learning boundary cases. Look at the learning curves — after step 3k both flatten completely and barely change for 57k more steps. The model converges to an easy subset of data and stops improving.

Loss and EL2N give nearly identical results (loss_reject vs el2n_reject: 93.88 vs 93.84%, both 49.8% recovery). EL2N is just a proxy for the same signal as loss.

Both interpretations of loss are now resolved: **loss_reject detects noise, loss_accept doesn't**. But detection comes at the cost of accuracy.

#### loss_accept: 96.47% accuracy, 0.0% noise recovery

Mirrors grad_norm — accepts high-loss (potentially noisy) samples. Curriculum learning effect keeps accuracy high. Zero noise detection because noisy samples are at top of ranking, not bottom.

#### combined: 95.82% accuracy, 0.1% noise recovery — THESIS METHOD FAILING

The most important result. Combined score = ‖g‖ × (1+cosine(g,ref))/2 achieves:
- 0.1% noise recovery (essentially zero — same as random or grad_norm)
- 95.82% accuracy (slightly WORSE than Phase 0 noisy 96.39%)

The thesis claim says combined score beats grad norm by using direction. Here, combined is worse than grad_norm on accuracy AND equally bad at noise detection. What went wrong?

**Root cause — reference contamination:** The running mean reference is built from ALL accepted gradients during training. In the first 2000 steps (warmup, all accepted), the reference absorbs gradients from both clean AND noisy samples. After warmup, mislabelled samples whose gradients happen to align with this contaminated reference still score highly and get accepted. The reference fails to represent "useful direction" because it's an average of everything seen, not an oracle of what's genuinely good.

Additionally, the running mean of gradients across 10 classes averages to a near-zero or generic direction. Each new class cluster may align or misalign with the reference partly by chance, providing weak discriminative signal. The cosine term (1+cosine)/2 ≈ 0.5 for most samples (near-orthogonal gradients in high-dimensional space), effectively reducing combined score to ≈ 0.5 × ‖g‖, which is just a scaled grad norm — same ranking order, same behavior.

#### alignment: 46.68%, 30.0% — confirms magnitude is essential

Pure direction (no magnitude) causes catastrophic forgetting. The saw-tooth collapse in the learning curve (87%→64%→93%→77%→11%→47%) is severe. Without magnitude weighting, the filter over-corrects: it rejects too many samples in certain class groups (those whose gradients temporarily oppose the reference), creating gaps in the training distribution. Magnitude is a necessary stabilizer.

The 30.0% noise recovery is better than grad_norm (0.0%), which is actually the strongest signal that **direction does carry noise information**. But without magnitude, the method destabilizes.

---

### Key Findings

**Finding 1 — Fundamental tension: noise detection vs accuracy**

At budget=50%, we cannot have both simultaneously with these simple metrics:
- High noise detection (loss_reject, el2n_reject): 49.8% recovery, but -2.5% accuracy
- High accuracy (grad_norm, loss_accept): 96.69%, but 0% noise detection
- No metric occupies the top-right (high accuracy + high noise detection) quadrant

**Finding 2 — Grad norm's "accuracy improvement" is a different mechanism**

Grad norm at 50% budget slightly beats Phase 0 noisy accuracy (96.69% vs 96.39%). This is NOT noise filtering — it's curriculum learning (focusing on hard samples). This is a confound that will affect all high-score-accept metrics. Needs to be isolated in analysis.

**Finding 3 — Combined scorer's failure points to Phase 5**

The combined score fails because the reference (running mean of all gradients) is uninformative. The cosine term approximates 0.5 for most samples in high-dimensional space (random vectors are near-orthogonal). The method reduces to a scaled grad norm with extra computation overhead.

The fix is not in the scoring formula — it's in the **reference direction** (Phase 5). A better reference that truly represents "useful gradient direction" (not a blurred average of everything) is what's needed for the combined score to work.

**Finding 4 — Direction alone (alignment) collapses, but has better noise signal than grad_norm**

Alignment got 30.0% recovery despite catastrophic accuracy collapse. This means directional information does contain noise signal — the problem is stability and scale. Combined (direction + magnitude) is the right design; the reference is the broken component.

---

### Phase 4 Conclusion

**Winner for noise detection:** loss_reject / el2n_reject (49.8%) — but at unacceptable accuracy cost.

**Winner for accuracy:** grad_norm (96.69%) — via curriculum effect, not noise filtering.

**Combined score (thesis method):** requires a better reference direction to work. Phase 4 proves the reference is the bottleneck, not the combined score formula itself.

**Motivation for Phase 5:** The running mean reference is too diluted and contaminated. Phase 5 will test: recent gradients (last K, less diluted), Adam 1st moment (optimizer's own momentum), parameter updates (Δw direction, what the model actually changed), and TracIn-inspired (probe set comparison). One of these should give the combined score the discriminative reference it needs.

**Target for Phase 5:** combined + better_reference > 50% noise recovery, with accuracy ≥ 96.39% (Phase 0 noisy floor).

**Fix for Phase 5 setup:** do NOT use warmup-period gradients to seed the reference (those include noisy samples). Instead: initialize reference from zero and only update from accepted gradients starting at step 1. This prevents early contamination.

---

## Phase 4 Re-run: Raw Formula Correction

After Phase 5 identified the formula bug (rescaling `(1+cos)/2` floors scores at 0 → noisy samples escape to top 80% → undetected), combined and alignment were re-run with the raw cosine formula: `‖g‖ × cosine(g, ref)`.

### Formula Change

| Scorer | Old formula | New formula |
|--------|------------|-------------|
| combined | `‖g‖ × (1+cosine)/2` | `‖g‖ × cosine(g, ref)` |
| alignment | `(1+cosine)/2` | `cosine(g, ref)` |

Raw formula: noisy samples → large negative scores → bottom of ranking → detected.
Rescaled formula: floors negative scores at 0 → noisy samples get large positive combined score (large norm × ~0 cosine rescaled) → escape to top 80% → 0% detection.

### Corrected Results (warmup=2000, same reference: running mean avg_grads)

| Metric | Acc | Sel% | NoiseRec@20% | Time | vs original |
|--------|-----|------|--------------|------|-------------|
| combined (raw) | 76.35% | 49.2% | **46.0%** | 174s | +45.9% rec, -19.5% acc |
| alignment (raw) | 49.41% | 47.0% | **29.9%** | 162s | -0.1% rec, +2.7% acc |

**combined (raw):** 46.0% noise recovery — confirms formula was breaking detection. Same result as avg_grads raw in Phase 5 (identical setup). Accuracy collapses (76% vs 95.82%) because global average reference still causes class imbalance in accepted stream.

**alignment (raw):** 29.9% recovery — nearly identical to old rescaled (30.0%) because the alignment-only scorer lacks magnitude amplification. Raw cosine values cluster near 0 in high-dim space either way; the rescaling's floor-at-zero effect was less damaging when there's no norm multiplication. Accuracy improves slightly (49% vs 47%) but still catastrophically collapses — direction-only signal without magnitude is inherently unstable.

### Interpretation

Raw formula is the correct formula for noise detection. The rescaled version introduced in Phase 4 to stabilize the budget approximation was counterproductive — it broke the core signal that makes combined score work.

The combined (raw) result (46% recovery, 76% acc) is consistent with the Phase 5 avg_grads raw result, confirming both observations are the same phenomenon: the formula fix works, but global avg reference is too unstable to achieve both goals. Fix: class-conditional references (SCAFFOLD) with pretrained model to break cold-start.
