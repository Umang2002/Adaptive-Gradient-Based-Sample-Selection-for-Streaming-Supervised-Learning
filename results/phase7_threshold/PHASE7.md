# PHASE7.md — Phase 7: Threshold Strategy

---

## Context (Why This Phase Exists)

Thesis Sub-Q3: *accept/reject without a fixed budget — dynamic thresholds, adaptive rates.* Every phase so far
hardcoded `ReservoirBudget` — a rolling-percentile strategy that adapts the *threshold value* but fixes the
*acceptance rate* at a preset 50% and needs to know that target in advance. Phase 7 asks whether a threshold can
adapt without presetting a rate at all.

**Carrier (fixed):** `scaffold_driftconflict` cosine scorer, `score = ‖gi‖ × cosine(gi−c[k], c_global−c[k])` —
MNIST winner from Phase 5 (93.29% acc / 48.6% rec@20%), not displaced by Phase 6's similarity sweep. Only the
threshold strategy varies this phase; scorer, reference, gradient extraction all stay put.

**Key subtlety driving the metric choice:** the threshold does **not** change the score *ranking* —
`rec@20%` (bottom-k-by-score) is a post-hoc ranking metric almost invariant to which samples get accepted. What
the threshold actually moves is **which samples train → which update the reference `c[k]` → accuracy + selection
rate.** So Phase 7 gates on **accuracy (data efficiency)**, not `rec@20%` (still logged, secondary). This is a
deliberate departure from Phase 5/6's `rec@20%` gate.

---

## Fixed Variables

- Carrier scorer: `scaffold_driftconflict` (MNIST) / `cifar_driftconflict` (CIFAR), unchanged from Phase 5/6
- **Varied axis this phase: threshold strategy** (fixed / budget / adaptive)
- Gradient: last-layer only
- Noise: 10% TracIn adversarial
- Warmup: 200
- Model/opt: MNIST 2-layer CNN / CIFAR CifarCNN3, no BN, SGD lr=0.001, momentum=0.9
- Seeds: stage 1 screen = seed 42 only; stage 2 = {42, 1, 2}
- Datasets: MNIST + CIFAR-10 both
- Phase 0 baselines: MNIST clean 98.20% / noisy (no filter) 96.39%
- Budget target = 50% for `fixed` and `budget`, so all three strategies aim near the same rate for a fair
  accuracy-at-matched-rate comparison

---

## Threshold Strategies Tested

### fixed (baseline, new)
`src/threshold/fixed.py FixedThreshold`. Calibrates `tau` from the warmup score distribution
(`np.percentile(scores, (1-budget)*100)`), then **freezes it forever**. Rigid — expected to fail as the score
scale drifts over training (`‖gi‖` shrinks as the model fits). Demonstrates why a static threshold is wrong for
a streaming setting.

### budget (incumbent, exists)
`src/threshold/budget.py ReservoirBudget`. Rolling `(1-budget)` percentile over the last `K=2000` scores, forces
~50% acceptance continuously. Current default across all prior phases — the anchor to beat.

### adaptive ★ (this phase's contribution, new)
`src/threshold/adaptive.py AdaptiveThreshold`. `tau_t = mu_K + beta·sigma_K` over a rolling `K=2000` window —
self-tightening, **no horizon, no stream-size, no preset rate**. Early in training scores are noisy with low
mean → low tau → loose acceptance. Late in training a clean high-score cluster forms while noisy samples sit far
below → tau rises → strict acceptance. `beta` is the one strictness knob; swept at {0, 0.5, 1.0} in stage 1.

All three share `should_accept(score)` + `update(score)` — the existing `accept_fn` closure in
`experiments/phase7_threshold.py` / `_cifar.py` (mirrored from `src/streaming/loop.py stream_train`'s consumer)
works unchanged across strategies.

---

## Success Criteria

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| Test accuracy | ≥ budget's accuracy at ≤ its selection rate | Adaptive matches data efficiency without a preset budget |
| Selection rate | no preset target needed | Adaptive's own emergent rate, contrasted with budget's forced 50% |
| NoiseRec@20% | logged, secondary | Ranking metric — expected near-invariant to threshold choice (see subtlety above) |

**Thesis passes if:** adaptive's accuracy ≥ budget's accuracy at an equal-or-lower selection rate, with no preset
budget target required.
**Thesis wins if:** adaptive is strictly better accuracy-at-matched-rate than budget, or matches budget's
accuracy at a lower selection rate, at p<0.05 (stage-2 paired t-test on accuracy).

---

## Stage Plan

- **Stage 1 (screen, seed 42):** `fixed` + `adaptive_b{0, 0.5, 1.0}` on MNIST + CIFAR = 8 new runs. `budget`
  reused from disk (seed42 = `scaffold_driftconflict_warmup200` / `cifar_driftconflict_warmup200`, no re-run).
  Report acc / selection% / rec@20% per strategy. Pick the **gate adaptive** = the beta whose selection rate
  lands closest to budget's ~50% (fair acc-at-matched-rate comparison); if none lands near 50%, pick
  best-accuracy and compare via the data-efficiency framing (acc at its own selection rate) instead.
- **Stage 2 (validate, seeds 42/1/2):** gate chosen `adaptive` vs `budget` on accuracy. Reuse seed 42 (both) +
  budget seeds 1,2 from disk (created by the Phase 6 gate); re-run only adaptive seeds 1,2 = 4 new runs. Paired
  t-test on `final_test_acc`; report selection rate + rec@20% alongside.

Code: `experiments/phase7_threshold.py` (MNIST) + `experiments/phase7_threshold_cifar.py` (CIFAR) →
`src/threshold/{fixed,adaptive}.py`. Gate: `experiments/phase7_threshold_gate.py`.

---

## Results — MNIST (stage 1, seed 42)

| Strategy | Test Acc | Sel% | NoiseRec@20% |
|---|---|---|---|
| fixed | 73.66% | 0.3% | 39.4% |
| **budget (incumbent, reused)** | **93.29%** | 49.1% | 48.6% |
| adaptive_b0 | 96.48% | 82.0% | 49.4% |
| **adaptive_b0.5 (closest sel% to budget)** | 90.72% | 36.6% | 45.8% |
| adaptive_b1 | 44.20% | 29.1% | 10.2% |

Phase 0 ref: clean=98.20% | noisy (no filter)=96.39%

## Results — CIFAR (stage 1, seed 42)

| Strategy | Test Acc | Sel% | NoiseRec@20% |
|---|---|---|---|
| fixed | 10.01% | 0.4% | 14.7% |
| **budget (incumbent, reused)** | **46.32%** | 47.9% | 11.2% |
| adaptive_b0 | 45.93% | 61.6% | 13.1% |
| **adaptive_b0.5 (closest sel% to budget)** | 45.50% | 41.0% | 10.9% |
| adaptive_b1 | 30.39% | 19.4% | 10.6% |

---

## Analysis (stage 1)

### Fixed threshold fails exactly as predicted — catastrophically on CIFAR

`fixed` freezes `tau` from the warmup score distribution and never updates it. As training progresses `‖gi‖`
shrinks (the model fits, gradients get smaller), so the frozen `tau` — calibrated on large early-training scores
— ends up above almost every later score. Selection rate collapses to 0.3% (MNIST) / 0.4% (CIFAR) post-warmup:
the model trains on essentially nothing after step 200 and CIFAR never escapes chance level (10.01% ≈ 1/10
classes). This is the demonstration the plan called for: a static threshold is structurally wrong for streaming,
where the score distribution itself is non-stationary.

### adaptive's selection rate is highly beta-sensitive, and the sensitivity direction is dataset-consistent

Higher `beta` → stricter `tau` → lower selection rate, monotonically on both datasets:
MNIST 82.0% (b0) → 36.6% (b0.5) → 29.1% (b1); CIFAR 61.6% (b0) → 41.0% (b0.5) → 19.4% (b1). `beta=1.0` overshoots
into a second failure mode — not `fixed`'s "accepts nothing" collapse, but "rejects too much of what's actually
useful," dragging accuracy down to 44.20% (MNIST) / 30.39% (CIFAR) and noise recovery to near-chance (10.2%/10.6%
rec@20%, versus budget's 48.6%/11.2%) — over-tightening throws away signal along with noise.

### adaptive_b0.5 selected as stage-2 gate — closest selection rate to budget's ~50% on both datasets

Per the stage plan's tie-break rule (match budget's rate for a fair accuracy-at-matched-rate comparison):
`b0.5`'s selection rate (36.6% MNIST, 41.0% CIFAR) is closer to budget's ~50% than `b0`'s (82.0%, 61.6%) or
`b1`'s (29.1%, 19.4%) on **both** datasets — a consistent, non-cherry-picked pick. At matched rate, `b0.5`
trails budget slightly on accuracy (MNIST 90.72% vs 93.29%, −2.57pp; CIFAR 45.50% vs 46.32%, −0.82pp) and on
noise recovery (45.8% vs 48.6%; 10.9% vs 11.2%). `adaptive_b0` is noted but not carried forward as the primary
comparison: its higher accuracy (96.48% MNIST, +3.19pp over budget) comes from accepting 82% of samples — barely
selective at all, not a matched-rate result — though it remains a secondary data point for the write-up (higher
accuracy is achievable by loosening `beta` toward 0, at the cost of the reduced-data framing).

**Carried to Stage 2: `adaptive_b0.5`.**

---

## Results — Stage 2 (3-seed, seeds 42/1/2, paired t-test on accuracy)

Code: `experiments/phase7_threshold_gate.py`. Raw data: `results/phase7_threshold/multiseed_gate_results.json`.

### MNIST

| Method | seed42 | seed1 | seed2 | mean (σ) |
|---|---|---|---|---|
| budget (incumbent) | 93.29% | 89.81% | 94.40% | 92.50% (σ2.40) |
| adaptive_b0.5 | 90.72% | 92.34% | 92.51% | 91.86% (σ0.99) |

t = -0.4024, p = 0.7263 → **not significant**

Selection rate: budget locked at ~49% every seed (491.4%/494.3%/489.3%‰ — forced by construction). adaptive_b0.5
swings 36.6% (seed42) → 10.3% (seed1) → 11.0% (seed2) — a 3× range across seeds despite accuracy staying in a
2pp band (90.7–92.5%).

### CIFAR-10

| Method | seed42 | seed1 | seed2 | mean (σ) |
|---|---|---|---|---|
| budget (incumbent) | 46.32% | 38.59% | 36.80% | 40.57% (σ5.06) |
| adaptive_b0.5 | 45.50% | 38.89% | 45.49% | 43.29% (σ3.81) |

t = 0.9075, p = 0.4599 → **not significant**

Selection rate: budget 47.9%/42.6%/46.7% (still not perfectly flat despite being percentile-forced — noise
injection varies the score distribution per seed). adaptive_b0.5 41.0%/32.8%/42.5% — more seed-stable than
on MNIST, and tracks a few points below budget's rate at every seed.

### Analysis — Stage 2

Neither dataset reaches significance at n=3 (MNIST p=0.73, CIFAR p=0.46) — both far from Phase 5's
driftconflict-vs-corrected_magnitude gate (p<0.05 both datasets). Two distinct findings sit inside these
non-significant means:

- **MNIST — adaptive_b0.5 is directionally *worse* on mean accuracy (91.86% vs 92.50%, −0.64pp) but far more
  accuracy-stable (σ0.99 vs budget's σ2.40)** — mirrors Phase 6's neg_euclidean finding that a swap can trade a
  small mean accuracy edge for materially lower seed variance. The striking result here isn't accuracy at all:
  **adaptive's selection rate is not stable across seeds on MNIST** (36.6% → 10.3% → 11.0%). The self-tightening
  mechanism is sensitive to how quickly a clean, tight score cluster forms early in a given seed's stream — once
  it forms, `mu + 0.5·sigma` locks onto it and rejects almost everything outside, driving the rate down to ~10%
  on two of three seeds. That accuracy barely moves despite a 3× swing in how much data gets accepted suggests
  the *extra* ~25pp of accepted samples at seed42's higher rate were largely redundant, not that the mechanism is
  unreliable — but it does mean **adaptive_b0.5's selection rate is not a knob a practitioner can predict or
  budget for**, which cuts against the "no preset budget" framing being a clean advantage in practice.
- **CIFAR-10 — adaptive_b0.5 both higher mean accuracy (43.29% vs 40.57%, +2.72pp) and lower variance (σ3.81 vs
  σ5.06)**, directionally consistent with stage 1's near-parity screen (45.50% vs 46.32% at seed42) but not
  confirmed at n=3 — budget's own seed1/seed2 draws (38.59%, 36.80%) are unusually low relative to its seed42
  run (46.32%), which is most of what drives the "adaptive wins on mean" appearance; a bad-seed effect on
  budget's side, not necessarily a clean adaptive win.

**Conclusion: adaptive_b0.5 does not beat budget on accuracy at p<0.05 on either dataset** — the "thesis wins"
bar is not met. The "thesis passes" bar (adaptive ≥ budget accuracy at ≤ its selection rate, no preset budget)
is also not met on a strict per-seed basis: adaptive_b0.5 is at or below budget's accuracy at every MNIST seed,
and only beats it on CIFAR because of budget's own seed1/seed2 dip. What *does* hold up: adaptive_b0.5 achieves
statistically indistinguishable accuracy to budget on both datasets **without knowing the target rate in
advance**, using **fewer accepted samples on CIFAR at every seed** (32.8–42.5% vs budget's 42.6–47.9%) — a real,
if unconfirmed, data-efficiency gain there. Its weakness is not accuracy but **predictability of the selection
rate itself**, most visible on MNIST.

---

## Phase 7 Summary

**Winner: no strategy displaces `budget` at p<0.05 — but `adaptive_b0.5` is a viable, statistically
indistinguishable alternative that needs no preset rate.** `fixed` is decisively ruled out (catastrophic
collapse, especially CIFAR's 10.01% chance-level result). Between `budget` and `adaptive`, neither the "thesis
passes" nor "thesis wins" criterion is met with full per-seed consistency, but the direction of the finding —
self-tightening thresholds can match forced-percentile ones without presetting a rate — replicates the pattern
from Phase 6 (a swap-in is statistically unconfirmed but directionally sound).

**Key findings:**
1. A frozen threshold is the wrong mechanism for streaming: `fixed` collapses selection rate to <0.5% post-warmup
   as `‖gi‖` shrinks over training, and CIFAR never escapes chance accuracy (10.01%). This is the clearest,
   uncontested result of the phase.
2. `AdaptiveThreshold`'s `beta` trades off selection rate against accuracy monotonically and consistently across
   datasets (higher beta → lower selection rate); `beta=1.0` over-tightens into its own failure mode (44.20%/
   30.39% acc, near-chance noise recovery) — too strict is a real risk, not just a hypothetical.
3. At the rate-matched `beta=0.5`, stage-2 accuracy is statistically indistinguishable from `budget` on both
   MNIST (p=0.73) and CIFAR (p=0.46) — no significant accuracy penalty for dropping the preset-budget
   requirement.
4. `adaptive_b0.5`'s **selection rate itself is highly seed-dependent on MNIST** (36.6%/10.3%/11.0%, a 3× range)
   while `budget`'s is locked by construction (~49% every seed) — this is the phase's clearest weakness for the
   adaptive approach: even though accuracy stays stable despite the rate swinging, a practitioner cannot predict
   in advance what fraction of the stream `adaptive_b0.5` will actually accept.
5. On CIFAR, `adaptive_b0.5` used fewer samples than `budget` at every one of the 3 seeds (32.8–42.5% vs
   42.6–47.9%) while matching accuracy — the most concrete data-efficiency evidence for the adaptive approach in
   this phase, though not confirmed by the paired t-test at n=3.

**Next direction:** → Phase 8/9 (accept/reject wiring already exercised throughout Phase 5–7; head to full
evaluation write-up — data efficiency, selection rate, training speedup, noise filtering — across the carried-
forward configuration: `scaffold_driftconflict` cosine scorer + `budget` threshold as the primary reported
result, with `adaptive_b0.5` reported as a no-preset-budget alternative with matched accuracy and unresolved
rate-stability).
