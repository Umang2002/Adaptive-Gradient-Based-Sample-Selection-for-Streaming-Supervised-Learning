# SCAFFOLD_RESULTS.md — SCAFFOLD Prototype Track (Phase 5 Extension)

Companion to `PHASE5.md`. Covers the 6 SCAFFOLD prototype variants currently in the repo (`step_thesis/experiments/phase5_reference.py`, `SCAFFOLD_PROTO_REFS`). An earlier batch of 5 variants was deleted for misusing SCAFFOLD as a plain per-class/global running-mean reference — see the correction note in `PHASE5.md`. Everything below is grounded in real reruns, not estimates.

**Setup (same for all 6):** MNIST, 2-layer CNN, no norm, SGD lr=0.001 momentum=0.9, batch_size=1 (true streaming), seed=42, 60000 steps, 10% adversarial label noise (TracIn protocol — relabeled to the model's highest-scoring *wrong* class, not random), budget=50% via `ReservoirBudget`.

---

## 1. Shared mechanics (read this first)

### Control variate (`ScaffoldRef`, `src/reference/scaffold.py`)

Per-class running mean of accepted gradients:
```
c[k] <- c[k] + (gi - c[k]) / n[k]      # online mean, n[k] = accepts seen for class k so far
c_global = mean(c[k] for all k with n[k] > 0)
corrected(gi, k) = gi - c[k] + c_global    # SCAFFOLD drift-correction term
```
`c[k]` is "where class k's gradients usually point." `c_global` is "where gradients in general point." `corrected()` is the literal Karimireddy et al. (ICML 2020) control-variate correction, adapted from federated clients to streaming classes.

### Accept/reject decision (`ReservoirBudget`, `src/threshold/budget.py`)

Every step computes one scalar `score`. Decision:
```
if step < WARMUP: accept = True                 # force-accept, seeds the references
else:
    tau = percentile(last K=2000 scores seen, (1 - BUDGET) * 100)   # BUDGET=0.50 -> 50th percentile
    accept = score > tau
```
Higher score = more likely to be accepted. This is a *relative* threshold (top 50% of a rolling window), not a fixed cutoff — it adapts as the score distribution shifts over training.

### Noise recovery metric (`recovery_at_top_k`, `src/eval/noise_filtering.py`)

```
bottom_k = argsort(all_scores)[: 0.20 * len(all_scores)]     # bottom 20% over the WHOLE stream, warmup included
noise_recovery_at_top_20pct = mean(is_mislabelled[bottom_k])
```
This is "if you inspected only the 20% of samples the method ranked worst, what fraction would actually be mislabelled?" Random guessing gets ~10% (the noise rate). The metric includes warmup-phase scores too — during warmup, score is just raw `‖gi‖` since no reference exists yet.

### Why these numbers below are trustworthy

`final_test_acc` / `selection_rate` / `noise_recovery_at_top_20pct` reproduce the official `metrics.json` results exactly. `clean_score_mean/std`, `noisy_score_mean/std`, and `clean/noisy_accept_rate` are new — extracted by rerunning each variant with score logging enabled (not saved by the original `EvalRunner`), computed only on the **post-warmup (active)** phase, so they isolate what the score formula itself is doing once references exist.

---

## 2. Headline table

| Variant | Acc | Sel% | Rec@20% | clean_mean | noisy_mean | clean_accept | noisy_accept | ordering |
|---|---|---|---|---|---|---|---|---|
| `scaffold_corrmag` | 78.6% | 55.2% | 40.7% | -16.49 (σ32.0) | -83.11 (σ23.0) | 61.2% | 1.4% | clean > noisy ✓ |
| **`scaffold_driftconflict`** | **93.3%** | 49.0% | **48.6%** | -4.42 (σ13.3) | -45.99 (σ14.7) | 54.2% | 1.6% | clean > noisy ✓ |
| `scaffold_optionII` | 88.8% | 50.6% | 43.8% | -3.80 (σ8.4) | -23.38 (σ7.3) | 56.0% | 1.5% | clean > noisy ✓ |
| `scaffold_ema` | 11.4% | 50.7% | 2.9% | -4.26 (σ5.7) | **-1.27** (σ4.0) | 48.0% | **75.3%** | **noisy > clean ✗** |
| `scaffold_rowk_corrected` | 89.5% | 47.6% | 0.8% | 1.39 (σ1.27) | **2.85** (σ1.58) | 43.1% | **88.0%** | **noisy > clean ✗** |
| `scaffold_round` | 89.9% | 47.1% | 2.2% | 1.26 (σ1.17) | **2.34** (σ1.64) | 43.2% | **82.5%** | **noisy > clean ✗** |

`clean_accept`/`noisy_accept` = fraction of clean / noisy samples accepted in the active phase. "ordering" = does the average clean score beat the average noisy score (good — clean should win, since the budget accepts high scores).

**The single thing that determines success here: score ordering.** Every method where clean scores beat noisy scores on average gets real noise recovery (40-49%) and usable accuracy (79-93%). Every method where the ordering inverts — noisy scoring *higher* than clean — gets near-zero recovery and accepts noisy samples at 75-88% (vs 43-48% for clean), actively preferring garbage over signal. This wasn't obvious going in; it falls out of the numbers.

---

## 3. Per-method deep dive

### `scaffold_corrmag` — corrected-magnitude score

**Formula:** `score = -‖gi - c[k] + c_global‖` (no cosine, no direction — magnitude only, negated so large correction lands at the bottom of the budget).

**Decision meaning:** accept samples whose gradient, after removing class-k's typical drift, is *small*. Reject samples whose corrected gradient is large.

**Why it catches noise (40.7% rec):** adversarial mislabeling forces a big loss (wrong class confidently predicted wrong) → big raw gradient → big corrected gradient, almost regardless of correction. noisy_mean (-83.1) is far past clean_mean (-16.5), a ~2.4σ gap.

**Why accuracy drops anyway (78.6%, worst of the 3 working methods):** this is the GraNd failure mode applied to a corrected gradient instead of a raw one — clean_score_std is huge (32.0). Genuinely hard-but-correctly-labelled samples also produce large gradients and large corrections, so they compete with real noise for the bottom slots. clean_accept_rate is only 61.2% — over a third of clean samples get rejected too, including useful hard examples, which is why accuracy lags the other two working methods despite similar noise recovery.

---

### `scaffold_driftconflict` — drift-conflict score (best result)

**Formula:** `score = ‖gi‖ × cosine(gi - c[k], c_global - c[k])`.

**Decision meaning:** `gi - c[k]` is how this sample's gradient deviates from its own class's usual gradient. `c_global - c[k]` is how class k itself is drifting relative to the overall trend. The score asks: does this sample push its class in the same direction the class is already naturally drifting, or does it fight that drift? TracIn's adversarial noise (relabeled to the *highest-scoring wrong class*) pushes `gi` toward the wrong class's territory — which conflicts with class k's own natural drift, producing a negative cosine.

**Why it wins both axes:** best separation of all 6 (gap/pooled-σ ≈ 2.96, vs corrmag's 2.39 and optionII's 2.49) — narrower overlap between clean and noisy than the others, so fewer clean samples get caught in noisy's tail. Note clean_accept_rate (54.2%) is actually *lower* than corrmag's (61.2%) — driftconflict is pickier about which clean samples it keeps, but the ones it keeps are more informative (their deviation aligns with constructive class drift, not just "small magnitude"), which is why accuracy (93.3%) is far higher than corrmag's despite accepting fewer clean samples. Quality of selection beats quantity here.

**Not yet done:** single seed, single noise rate. Needs the 3-seed + noise-sweep treatment before it's a citable headline result (see Section 5).

---

### `scaffold_optionII` — Karimireddy "Option II" param-drift control variate

**Formula:** `c[k]` built from `Δθ/η` (the actual parameter movement attributable to class-k's accepted steps) instead of the raw accepted gradient. `score = ‖gi‖ × cosine(gi, c[k])`, plain cosine, no drift-conflict term.

**Decision meaning:** same accept logic as the old (deleted) `classcond` variant, but the reference itself is built the paper's actual cheap way — from how much the weights actually moved, not from averaging raw gradients (which the paper calls "Option I" and explicitly avoids because it requires an extra gradient pass).

**Why it breaks the 0%-recovery floor the old gradient-averaged variants hit (43.8% rec):** `Δθ/η` for an accepted class-k step is the gradient *as it actually affected training*, already implicitly shaped by momentum and the optimizer's own smoothing — much tighter (σ=8.4 / 7.3) than corrmag's raw-gradient-based correction (σ=32.0 / 23.0). Tighter clustering on both sides = cleaner separation per unit of noise.

**Why it doesn't beat driftconflict:** no drift-conflict term — it's just "does this look like class k," not "does this fight class k's own trend." Confirms the win in `driftconflict` comes from the extra structure (subtracting class mean before comparing to drift), not just from a better-conditioned reference.

---

### `scaffold_ema` — EMA-damped global variate (failed)

**Formula:** single global (no per-class split) `c <- c + α(g/η - c)`, α=0.1. `score = ‖gi‖ × cosine(gi, c)`.

**Decision meaning:** intended as a damped version of an undamped global running mean (which separately diverged to chance accuracy in earlier testing). The damping was meant to fix instability.

**Why it failed worse, not better — and differently:** clean_mean (-4.26) is *below* noisy_mean (-1.27) — inverted. noisy_accept_rate (75.3%) is triple clean's (48.0%). Mechanism: with no per-class split, `c` is one direction shared across 10 classes. Whichever class dominates the recent accepted stream pulls `c` toward it; samples from *other* classes — including correctly-labelled ones — then look "misaligned" and get rejected, while a same-direction noisy sample (TracIn noise is class-confusable by construction, so its gradient often resembles *some* class's typical direction) can look "aligned." This creates a feedback loop: whichever subset gets accepted next further drags `c`, which changes who looks aligned next. The learning curve (in `scaffold_ema_warmup500/metrics.json`) shows exactly this — violent oscillation between ~95% and ~11% (chance) accuracy throughout training, never converging, unlike the other two failures below which converge to a stable (if wrong) ~89%. This is a structural failure of having no class split at all, not a tuning problem — re-tuning α is unlikely to fix it; the fix is splitting by class (which is what every other variant here does).

---

### `scaffold_rowk_corrected` — row-k slice + training-time correction (failed)

**Formula:** per-class reference on the 512-dim row-k slice of the last-layer gradient (cheap, isolates the class-k portion). `score = ‖gk‖ × cosine(gk, c[k])` — plain cosine, **no correction in the score**. On accept, *before* `optimizer.step()`, the row-k gradient is replaced by `corrected(gk, k)` — the paper's literal training-time correction, applied only to training, never to the decision.

**Decision meaning:** decide using "does this look like a typical class-k sample," then train using "this, drift-corrected."

**Why it's the worst recoverer of all 6 (0.8% rec) and inverted:** clean_mean (1.39) < noisy_mean (2.85), noisy_accept_rate (88.0%) more than double clean's (43.1%) — actively prefers noise. Mechanism: TracIn's adversarial protocol picks the wrong label the model *already half-believes* (highest-scoring wrong class at init) — so the noisy gradient under that wrong label isn't incoherent garbage, it's a confident, well-formed gradient that looks like genuine class-k signal in the row-k cosine sense, sometimes more so than a messy/ambiguous genuinely-clean class-k digit. Plain class-mean cosine has no defense against this; it has no concept of "is this typical of class k *relative to where class k is generally drifting*," which is exactly the extra term `driftconflict` adds. Applying the correction only at training time doesn't touch this at all, since the score never sees it.

---

### `scaffold_round` — discrete round-sync (failed, same mechanism as rowk_corrected)

**Formula:** identical structure to the original training-time-correction approach, except `c_global` is frozen and refreshed only every 200 accepted samples (discrete "communication round," matching the paper's federated cadence) instead of recomputed continuously. `score = ‖gi‖ × cosine(gi, c[k])` — again no correction in the score.

**Why discrete sync didn't fix anything (2.2% rec, same inversion: clean_mean 1.26 < noisy_mean 2.34, noisy_accept 82.5% vs clean 43.2%):** the instability this was meant to fix (continuous global recompute) was never the actual problem — the problem is the same as `rowk_corrected`: the score is plain class-mean cosine, which adversarial noise is specifically constructed to fool. Discrete sync changes *how often* `c_global` updates, not *what the score measures*. Same failure, same magnitude, confirming the diagnosis rather than fixing it.

---

## 4. The big picture

Three independent design choices were tested for "where does the SCAFFOLD correction go":

1. **In the score, per-class** (`corrmag`, `driftconflict`, `optionII`) → correctly ordered (clean > noisy), 40-49% recovery, 79-93% accuracy.
2. **Only in training, per-class, score stays plain class-mean cosine** (`rowk_corrected`, `round`) → inverted (noisy > clean), <3% recovery, but *stable* ~89-90% accuracy (the budget mechanism alone still does useful filtering even with a bad score, just not noise-aware filtering).
3. **In the score, but no per-class split at all** (`ema`) → inverted, ~3% recovery, and *unstable* — accuracy oscillates wildly rather than converging, because a single shared reference has no defense against momentary class-distribution skew in the streaming order.

The training-only-correction variants (group 2) prove that SCAFFOLD's literal mechanism — apply the correction to the gradient that trains the model — is, by itself, *inert* for the accept/reject decision, because the decision never looks at the corrected value. The no-per-class-split variant (`ema`, group 3) proves per-class structure isn't optional — losing it breaks more than just noise detection, it breaks training stability outright.

`driftconflict`'s edge over the other two working methods (`corrmag`, `optionII`) isn't from a better-built reference — `optionII`'s reference (Δθ/η) is arguably more paper-faithful and tighter (lower σ) than `driftconflict`'s plain per-class gradient mean. The edge comes from the *comparison structure*: checking a sample's deviation from its class against that class's own drift from the global trend, rather than checking the sample against the class mean directly. That extra relative structure is what catches TracIn's adversarial noise — noise specifically constructed to look like a plausible class member, but not necessarily plausible as "pulling the class the direction it's already going."

---

## 5. Not yet done

- 3 seeds (42, 7, 123) for `driftconflict` — single-seed numbers aren't a citable thesis result yet, per the statistical standards in `research_forward_plan.md`.
- Noise-rate sweep (0.05 / 0.10 / 0.20 / 0.30) and budget sweep for `driftconflict`.
- Paired t-test vs best non-scaffold reference (`avg_grads_warmup2000`, 76.4% acc / 46.0% rec).
- Methods 1, 7, 8 from the interactive notebook (`notebooks/phase5_reference/scaffold.ipynb`) — paper-literal training correction, Mahalanobis-whitened correction, frequency-weighted global — only smoke-tested at 1500 steps so far, not run at full scale. Worth a full 60k run given the inversion finding above: method 1 is structurally identical to the failed `rowk_corrected`/`round` pattern (training-only correction, plain-cosine score) and should be expected to show the same inversion; methods 7 and 8 modify the score itself and are more likely candidates to beat `driftconflict`.

---

## 6. drift_conflict_improved — MNIST sweep (2026-07-03)

**Notebook:** `step_thesis/notebooks/phase5_reference/drift_conflict_improved.ipynb` (28 cells)

After establishing `scaffold_driftconflict` as best result, three improved variants were designed to address suspected failure modes when scaling to CIFAR-10 (high within-class gradient variance, and `c_global ≈ c[k]` collapse early in deep net training forcing fallback to raw `‖gi‖`).

**Setup:** MNIST, 3-layer CNN, no norm, Adam lr=0.001, batch_size=1, seed=42, 60k steps, 10% TracIn adversarial noise, budget=50%.

**Baseline (plain running_mean reference = original drift_conflict mechanism):**  
93.29% acc / 48.8% rec@20% / gap=+41.574 / gap/σ=+3.082

### Variants

**V1 — EMA reference** (`make_scorer_ema_m(m)`)  
Replaces the running_mean update with exponential moving average: `r ← m*gi + (1-m)*r`.  
Intended to track distribution drift more responsively than a uniform mean.  
- V1 original (m=0.02): **collapsed** — 63.13% acc / 16.6% rec@20% / gap=+8.032 / gap/σ=+0.784
- Hyperparameter sweep (20k steps, relative comparison only):

| m | acc | rec@20% | gap/σ |
|---|---|---|---|
| 0.001 | 64.94% | 26.1% | +1.176 |
| **0.005** | **91.38%** | **45.2%** | **+2.436** |
| 0.01 | 72.34% | 16.9% | +0.597 |

Non-monotonic in `m` — both slower and faster than 0.005 collapse. Narrow stability window: needs to track regime shifts without becoming reactive to noise. V1 m=0.005 confirmed at full 60k: **91.01% acc / 45.9% rec@20% / gap/σ=+2.137** — below baseline on all three axes. **V1 dropped.**

---

**V2 — Whitened gradient** (`make_scorer_whitened`)  
Applies coordinate-wise whitening to `gi` before the cosine comparison (divides each dimension by its running std over accepted gradients). Designed for CIFAR's high within-class coordinate variance problem, where a few large-variance dimensions dominate the cosine inner product regardless of direction.

MNIST result: **92.80% acc / 48.6% rec@20% / gap=+31.647 / gap/σ=+2.656** — near parity with baseline, slightly below. Expected outcome: MNIST doesn't have the within-class coordinate-variance problem V2 is designed to fix. **Carries to CIFAR-10.**

---

**V3 — Two-timescale** (`make_scorer_two_timescale(mf, ms)`)  
Separates per-class (`c[k]`, fast timescale `mf`) and global (`c_global`, slow timescale `ms`) EMA references. Score uses `c[k]` for class-specific alignment and `c_global` as the drift anchor separately, rather than computing `c_global - c[k]` from the same running means (which collapse when the deep net's per-class means converge early).

V3 retune: both mf=0.15/ms=0.0005 (92.47% / 30.7% / +1.099) and mf=0.2/ms=0.0002 (92.34% / 38.8% / +1.489) worse than original — original config mf=0.1, ms=0.002 stands.

MNIST result (mf=0.1, ms=0.002): **95.02% acc / 43.8% rec@20% / gap=+9.376 / gap/σ=+2.801** — accuracy wins (+1.7pp, only variant to beat baseline on any axis), but rec@20% and gap both worse. **Carries to CIFAR-10.**

---

### MNIST verdict

| Variant | Acc | Rec@20% | Gap/σ | Carry forward? |
|---|---|---|---|---|
| baseline (running_mean) | 93.29% | 48.8% | +3.082 | — |
| V1 EMA (m=0.005) | 91.01% | 45.9% | +2.137 | NO — dropped |
| V2 whitened | 92.80% | 48.6% | +2.656 | YES |
| V3 two_timescale | 95.02% | 43.8% | +2.801 | YES |

**No variant cleanly beats baseline on MNIST.** Real negative result — MNIST is baseline's strongest setting (gap/σ=3.082, near-ceiling accuracy). The failure modes V2 and V3 target (CIFAR's within-class coordinate variance, deep-net `c_global ≈ c[k]` collapse) are absent on MNIST. MNIST parity = mechanism preserved before testing on the actual target.

---

### Next: V2 + V3 on CIFAR-10

Fair baseline (3-layer CNN, same protocol): **46.32% acc / 11.2% rec@20% / gap/σ ≈ 1.028**  
This is the actual diagnosed failure mode — gap/σ ≈ 1.0 from high within-class gradient variance on deeper net. Success signal: gap/σ > 1.028 and rec@20% clearly above 10% chance floor.  
Experiment section to be added to `drift_conflict_improved.ipynb` once run.
