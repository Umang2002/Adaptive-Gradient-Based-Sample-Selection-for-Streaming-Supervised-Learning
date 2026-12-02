# PHASE1.md — Phase 1: Minimal Prototype

---

## Plain-English Summary (Read This First)

### What This Phase Does

Phase 0 answered: "If we train on everything, what accuracy do we get?" (98.20% clean, 96.39% noisy).

Phase 1 answers: "If we start filtering samples — only training on the ones that look useful — can we match or beat the noisy baseline while using fewer samples?"

This is the first time the accept/reject decision loop is actually live. Every incoming sample gets scored. Only samples that score high enough trigger a weight update. The rest are seen but discarded.

### The Four Components We Plugged In

**1. Gradient extraction (Phase 3 decision: last-layer only)**
When a sample arrives, we do a forward + backward pass to compute what change the sample wants to make to the model. We only look at the last layer's gradient — a vector of 5,120 numbers (10 classes × 512 features). This is cheap and is what TracIn uses.

**2. Reference direction (Phase 5 decision: running mean of accepted gradients)**
We maintain a running average of all the gradients from samples we've accepted. This represents "the average direction training has been moving." A new sample's gradient is compared against this reference to ask: "Is this sample pushing the model in roughly the same direction as everything useful we've seen so far?"

**3. Scoring (Phase 4 decision: combined score = ‖g‖ × cosine(g, ref))**
This is the main method. Score = gradient norm × cosine similarity with reference.
- Norm alone (GraNd) catches large gradients but misses direction — a mislabelled sample often has a huge gradient pointing the wrong way.
- Cosine alone catches direction but ignores magnitude — a well-labelled but trivial sample has a tiny aligned gradient.
- Combined = both signals at once. A good sample has a sizeable gradient pointing in a useful direction.

**4. Threshold (Phase 7 decision: online budget)**
We use an online approximation: accept if score > running mean of all scores seen so far. For a symmetric score distribution, this accepts roughly 50% of samples (the "top half"). For 70% and 90% budgets, we shift the threshold lower using the standard deviation.

### Why Three Budgets (50%, 70%, 90%)?

This is critical for interpreting results. If budget=50% gives worse accuracy than Phase 0, we don't know if:
- (A) The filtering is smart and good, but 50% of data is just not enough to learn well
- (B) The filtering is dumb and rejecting good samples

Running all three budgets reveals the curve: if accuracy rises smoothly from 50%→70%→90% and approaches 98.20%, then (A). If accuracy is flat or jumps between budgets, then the filtering decisions matter more than the data volume.

### Warmup Period (first 1,000 samples)

At step 0, the reference is a zero vector. Cosine similarity with zero = undefined. We run the first 1,000 samples in "warmup mode": accept all, use grad norm as the score (not combined score), and build up the reference from those accepted gradients. After step 1,000, the full combined scorer turns on.

1,000 samples = 1.67% of 60,000. Small cost, gives the reference enough data to be meaningful.

---

## Implementation Plan

### Decisions Made (one fixed choice per component)

| Component | Choice | Reason |
|-----------|--------|--------|
| Gradient repr | Last-layer only | Cheapest, TracIn-proven, 5120-dim for MNIST CNN |
| Reference | Running mean (avg grads) | Simplest online update, O(1) memory |
| Scoring | Combined = ‖g‖ × cosine(g, ref) | Your main method — beats grad norm alone |
| Similarity | Cosine | Direction-only, scale-invariant |
| Threshold | Online budget (score > mean + z*std) | Approximates fixed % without full-stream knowledge |
| Warmup | 1,000 samples | Seeds reference before filtering; < 2% of stream |

### Key Loop Change from Phase 0

Phase 0: `if accept → zero_grad → forward → backward → step`
Phase 1: `zero_grad → forward → backward → extract gi → score → if accept: step + update_ref`

The loop always computes the gradient now (needed for scoring). `optimizer.step()` only called if accepted. Reference updated only on accept (thesis spec: "Reference updated ONLY after accept").

### Online Budget Threshold

Uses Welford's online algorithm for mean and variance. Budget percentile approximated via normal distribution z-scores:
- 50% → threshold = μ (mean, z=0)
- 70% → threshold = μ − 0.524σ
- 90% → threshold = μ − 1.282σ

Decision: score > threshold → accept. Stats updated AFTER the decision (not before — prevents self-referential bias).

### Runs

| Run | Noise | Budget | Purpose |
|-----|-------|--------|---------|
| noisy_10pct_budget50 | 10% | 50% | Primary — tightest filter |
| noisy_10pct_budget70 | 10% | 70% | Budget effect curve |
| noisy_10pct_budget90 | 10% | 90% | Budget effect curve |
| clean_budget50 | 0% | 50% | Sanity — does filtering hurt on clean data? |

### New Files

| File | Purpose |
|------|---------|
| `src/methods/gradient.py` | `last_layer_grad(model)` → flattened last-layer weight grad |
| `src/methods/gradient_norm.py` | `grad_norm_score(gi)` → ‖g‖ (GraNd baseline, used in ablation) |
| `src/methods/combined_score.py` | `combined_score(gi, ref)` → ‖g‖ × cosine(g, ref) |
| `src/reference/average_grads.py` | `RunningMeanRef` — online running mean of accepted gradients |
| `src/similarity/cosine.py` | `cosine_sim(a, b)` → cosine similarity scalar |
| `src/threshold/budget.py` | `OnlineBudget` — Welford's mean/std + z-score threshold |
| `experiments/phase1_prototype.py` | 4 runs: 3 budgets noisy + 1 sanity clean |

**Modified files:**
- `src/streaming/loop.py` — new signature: always backward, scorer gets gi, on_accept callback
- `experiments/phase0_baseline.py` — scorer lambda updated to new signature (one line)

### Fixed Config (from Phase 0)

SGD lr=0.001, momentum=0.9, no BatchNorm, batch=1, seed=42, MNIST, 60k samples, 1 epoch.

### What Success Looks Like

| Metric | Phase 0 noisy | Phase 1 target |
|--------|--------------|----------------|
| Test accuracy (budget=50%) | 96.39% | > 96.39% (filtering recovers some loss) |
| Test accuracy (budget=90%) | 96.39% | ~ 97.5%+ (near ceiling with small rejection) |
| Noise recovery @ top 20% | ~10% (random) | > 50% (ideally > 80%) |
| Clean sanity (budget=50%) | 98.20% | > 96% (filtering on clean shouldn't collapse) |

If noise recovery > 50%: direction-based scorer is detecting bad samples.
If noise recovery > 80%: beats GraNd baseline — thesis claim supported.

---

## Results

### Run Results

| Run | Test Acc | Selection Rate | Noise Recovery @top20% | Train Time |
|-----|----------|----------------|------------------------|------------|
| noisy_10pct budget=50% | 91.73% | 52.2% | 37.8% | 190s |
| noisy_10pct budget=70% | 96.74% | **95.2%** ← wrong | 46.3% | 202s |
| noisy_10pct budget=90% | 96.42% | **100.0%** ← wrong | 46.2% | 188s |
| clean budget=50% (sanity) | **10.28%** ← COLLAPSE | 39.6% | N/A | 147s |

Phase 0 reference: clean=98.20%, noisy(no filter)=96.39%

---

### What Went Right

- **Noise recovery > random**: 37-46% vs 10% (Phase 0 degenerate baseline). The combined scorer IS detecting noise signal — mislabelled samples cluster in the bottom of the score distribution. Not random.
- **budget=70% matched Phase 0 noisy** (96.74% vs 96.39%) with similar data. Not a win, but not a catastrophic loss either.

---

### What Went Wrong — Three Distinct Problems

#### Problem 1: Budget approximation completely broken

Budget=70% gave 95.2% actual selection (intended: 70%). Budget=90% gave 100% selection (intended: 90%).

Root cause: The z-score approximation assumes the combined score is normally distributed. It is not. Combined score = ‖g‖ × cosine(g, ref) produces NEGATIVE values whenever cosine(g, ref) < 0. This creates a bimodal distribution (positive cluster for aligned samples, negative cluster for opposed samples). The mean of this distribution is close to zero, and the variance is large. Z-score threshold (mean ± z*std) ends up so low that almost everything passes for budget > 50%.

Evidence: budget=50% (z=0, threshold=mean) DID achieve ~52% actual selection, which is close. But for z<0 (budget=70%, 90%), threshold = mean + negative_z*std drops to very negative values, accepting essentially everything.

#### Problem 2: Budget=50% causes catastrophic forgetting oscillations

Accuracy curve for budget=50%: flat at 87.9% (steps 1k-17k) → drops to 16% (step 24k) → recovers to 91% (step 44k) → drops to 22% (step 39k) → recovers to 91.73%. This saw-tooth pattern is catastrophic forgetting.

Root cause: Self-reinforcing feedback loop.
1. Reference builds in some direction from first accepted samples.
2. Tighter filter (50%) means only samples ALIGNED with that reference are accepted.
3. Model becomes specialized in what the current reference points toward.
4. Reference keeps reinforcing this direction (only accepted samples update it).
5. When a new class cluster arrives in the stream, those samples OPPOSE the reference → rejected.
6. Model starts forgetting that class → accuracy drops.
7. Eventually enough samples from the forgotten class accumulate enough gradient variation to pass → partial recovery.
8. Cycle repeats.

This is a fundamental stability problem with tight online filtering + a running reference that only updates on accepts.

#### Problem 3: Clean data collapse at budget=50%

Accuracy = 10.28% (random chance) on clean data with 50% budget. This is the most alarming result.

Root cause: Multi-class training means gradients from different classes point in DIFFERENT directions. The running mean reference is the average of those directions — a kind of "center of mass" that no individual class update strongly aligns with. Each sample's gradient has cosine similarity < 0 with the average of other classes' gradients. When the budget is tight (50%), the scorer systematically rejects samples that push in minority directions. Over time, the model loses access to diverse class signals and collapses.

This reveals a deeper flaw: the combined score `‖g‖ × cosine(g, ref)` was designed to reject NOISY samples that OPPOSE the "useful" reference direction. But in multi-class classification, "useful" gradients legitimately oppose each other (class 0 updates and class 9 updates push weights in opposite directions). The reference averages these, and individual class updates get penalized for being "different from average."

---

### What This Phase Taught Us

1. **The scorer detects noise (37-46% recovery)** — the combined score signal is real. Bad labels DO produce gradient patterns that score lower. The direction matters.

2. **The budget approximation needs a real empirical method** — z-score assumption completely fails for this score distribution. Need either: reservoir sampling median, or a fundamentally different threshold strategy (score > 0 as binary filter, or adaptive thresholding per-class).

3. **The reference direction problem at multi-class level** — a single global reference averaging gradients from all classes creates a "tyranny of the average." Class-specific references or cosine rescaling to [0,1] may fix this.

4. **Online filtering with high reject rate → catastrophic forgetting** — at 50% selection, the stream is too biased. Need either: weaker filter (reject less) or replay-free mechanisms to maintain diversity.

---

### Fixes for Next Iteration (Phase 1 v2 or Phase 4/5 design)

1. **Fix combined score**: Replace cosine ∈ [-1,1] with `(1 + cosine)/2 ∈ [0,1]`. Score is always non-negative. Aligned = high score, opposed = low (but not negative). Distribution becomes unimodal and better-behaved for budget estimation.

2. **Fix budget approximation**: Use reservoir sampling (maintain last K=2000 scores, threshold at true percentile). Or: just use `score > 0` as a binary filter and report selection rate as an outcome, not a control variable.

3. **Investigate reference representation**: Try class-conditional references (one per class, compared against the same-class gradient). Or gradient normalization before reference update (unit vectors only).

4. **Warmup duration**: 1000 samples may not be enough for stable reference. Try warmup=5000 (8% of stream).

---

### Phase 1 Status: MIXED

Prototype loop works end-to-end. Noise detection signal exists. But combined scorer + online budget both have fundamental issues that need addressing before Phase 4/5 ablations are meaningful.

The Phase 1 "prototype" goal is achieved: the pipeline runs, bugs surfaced, we know what to fix. That was the point of Phase 1.

**Fix for Phase 4**: When testing scoring metrics, use `score > 0` binary filter (not budget approximation) OR use a fixed empirical threshold from warmup data. Keep budget=70% as the operating point (closest to stable behavior).

**Ceiling (clean, no filter):** 98.20%
**Floor (noisy, no filter):** 96.39%
**Phase 1 best (noisy, budget≈95%):** 96.74% — marginal improvement (+0.35%)
**Noise recovery best:** 46.3% (vs 10% random, vs 80% target)
