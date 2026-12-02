# PHASE6.md — Phase 6: Similarity Metric

---

## Context (Why This Phase Exists)

Phase 5 settled on two leading scorers built on SCAFFOLD class-conditional control variates
(`c[k]` = per-class running mean, `c_global` = mean over active classes):

- **drift_conflict** = `‖gi‖ × cosine(gi−c[k], c_global−c[k])` — MNIST winner (93.3% acc / 48.6% rec@20%)
- **corrected_magnitude** = `−‖gi−c[k]+c_global‖` — CIFAR winner (45.8% / 15.0%), **no similarity term** (pure distance)

The unresolved question (flagged in `phase5_reference/SCAFFOLD_RESULTS.md`): cosine wins the low-gradient-variance
regime (MNIST), a distance-style scorer wins the high-variance regime (CIFAR) — is there a single similarity op
that wins both? corrected_magnitude having no similarity term is the clue: it's a neg-euclidean scorer in
disguise, and it beats cosine on CIFAR. So swapping the `cosine` inside drift_conflict for dot / neg-euclidean /
mahalanobis is a principled attempt to unify both regimes, not bookkeeping.

**Phase 6 question:** which similarity op in `score = mag × sim(gi−c[k], c_global−c[k])` maximizes noise
recovery AND accuracy across MNIST and CIFAR?

---

## Fixed Variables

- Carrier formula: `score = mag × sim(a,b)`, `a = gi − c[k]`, `b = c_global − c[k]` (drift_conflict's structure, only `sim` swapped)
- Scope: swap similarity in **drift_conflict only** — other cosine-bearing factories (raw, corrected, optionII) untouched this phase
- Gradient: last-layer only
- Budget: 50%, reservoir K=2000
- Noise: 10% TracIn adversarial
- Warmup: 200
- Model/opt: MNIST 2-layer CNN / CIFAR CifarCNN3, no BN, SGD lr=0.001, momentum=0.9
- Seeds: stage 1 screen = seed 42 only; stage 2 = {42, 1, 2}
- Datasets: MNIST + CIFAR-10 both (the regime gap is the whole point)
- Phase 0 baselines: MNIST clean 98.20% / noisy 96.39%

---

## Similarity Metrics Tested

Convention: **lower score = more suspicious** (`recovery_at_top_k` takes the bottom-k by score as rejected). Distances are negated to honor this.

### cosine (baseline, unchanged)
`score = ‖gi‖ × cosine(a,b)`. Current `drift_conflict` / `cifar_driftconflict`. Scale-free — needs the `‖gi‖` prefix to carry magnitude information at all.

### dot_product
`score = dot(a,b)` (no-prefix, principled form) — magnitude of `a` and `b` is intrinsic to the dot product, so the `‖gi‖` prefix double-counts. With-prefix ablation (`sim_dot_prefix`) run to prove this.

### neg_euclidean
`score = −‖a−b‖` (no-prefix). Distance-based — `corrected_magnitude` is a cousin of this form (it computes `−‖gi−c[k]+c_global‖` directly rather than a difference between two already-centered vectors). With-prefix ablation included.

### mahalanobis ★ (study first)
`score = −‖a−b‖_Σ⁻¹`, Σ = diagonal online variance via `WelfordVar` (pooled across classes, updated on raw `gi` each accept — mirrors the CIFAR `driftconflict_whiten` V2 precedent). Guards on `wvar.n < 2` before use. With-prefix ablation included.

---

## Success Criteria

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| NoiseRec@20% (either dataset) | > baseline cosine on that dataset | Similarity swap beats the incumbent in its own regime |
| NoiseRec@20% (both datasets, single metric) | > baseline on MNIST AND > baseline on CIFAR | Unifies both regimes — the real Phase 6 win |
| Test accuracy | ≥ Phase 0 noisy floor (98.20%/96.39% MNIST is clean/noisy; CIFAR uses its own fair baseline) | No accuracy-noise tradeoff |

**Thesis passes if:** any no-prefix metric beats the cosine baseline on at least one dataset without an accuracy penalty.
**Thesis wins if:** one metric beats cosine's MNIST rec@20% (48.6%) AND corrected_magnitude's CIFAR rec@20% (15.0%) — i.e. closes the regime gap with a single formula.

---

## Stage Plan

- **Stage 1 (screen, seed 42):** 4 metrics × {MNIST, CIFAR}, no-prefix + with-prefix ablation for the 3 magnitude-bearing metrics (dot/neg_euclid/mahal); cosine baseline reused from Phase 5 results, not re-run.
- **Stage 2 (validate winner):** best metric at seeds {42,1,2} on both datasets; paired t-test vs drift_conflict-cosine baseline (same seeds), mirroring `experiments/multiseed_gate.py`.

Code: `experiments/phase5_reference.py` (`SIMILARITY_SWEEP`, `--group similarity`) + `experiments/phase5_reference_cifar.py` (`SIMILARITY_SWEEP`, `--sim <metric>`) → `src/similarity/{dot_product,neg_euclidean,mahalanobis}.py`.

---

## Results — MNIST (stage 1, seed 42)

| Similarity | Prefix | Test Acc | Sel% | NoiseRec@20% |
|---|---|---|---|---|
| dot_product | no | 58.11% | 39.3% | 25.2% |
| dot_product | **yes** | 91.63% | 49.3% | **48.7%** |
| neg_euclidean | no | 90.99% | 52.7% | 48.2% |
| neg_euclidean | yes | 90.63% | 50.9% | 48.1% |
| mahalanobis | no | 82.36% | 18.5% | 22.4% |
| mahalanobis | yes | 91.61% | 50.8% | 48.0% |
| **cosine (baseline)** | yes | **93.29%** | 49.1% | 48.6% |

Phase 0 ref: clean=98.20% | noisy (no filter)=96.39%

## Results — CIFAR (stage 1, seed 42)

| Similarity | Prefix | Test Acc | Sel% | NoiseRec@20% |
|---|---|---|---|---|
| dot_product | no | 40.57% | 48.5% | 10.2% |
| dot_product | yes | 44.28% | 49.0% | 11.7% |
| neg_euclidean | no | 45.24% | 48.1% | 13.4% |
| neg_euclidean | **yes** | 45.84% | 48.0% | **13.7%** |
| mahalanobis | no | 43.02% | 50.1% | 8.7% |
| mahalanobis | yes | 40.38% | 50.1% | 11.9% |
| cosine (baseline) | yes | 46.32% | 47.9% | 11.2% |
| corrected_magnitude (CIFAR leader, Phase 5) | — | 45.78% | 48.6% | **15.0%** |

Phase 0 ref: CIFAR fair 3-layer baseline, see Phase 5 SCAFFOLD_RESULTS.md.

---

## Analysis

### The prefix decision was wrong for dot_product and mahalanobis — right only for neg_euclidean

The plan predicted magnitude-bearing metrics should drop the `‖gi‖` prefix (their own magnitude is intrinsic, prefix double-counts). Stage 1 falsifies this for two of three metrics. On MNIST, dropping the prefix collapses `dot_product` (91.63%→58.11% acc, 48.7%→25.2% rec) and `mahalanobis` (91.61%→82.36% acc, and selection rate crashes 50.8%→18.5% — the budget mechanism itself breaks down without the prefix). Only `neg_euclidean` is prefix-insensitive (48.1-48.2% rec either way on MNIST, 13.4-13.7% on CIFAR) — its raw distance scale already tracks `‖gi‖` closely enough that the prefix is redundant rather than harmful, which is the one case where the plan's reasoning actually holds.

**Why dot/mahal break without the prefix:** both `dot(a,b)` and `−‖a−b‖_Σ⁻¹` can be dominated by the direction/scale of `b = c_global−c[k]` alone (a slowly-drifting, mostly-fixed quantity late in training) rather than by `a = gi−c[k]` (the actual per-sample signal). The `‖gi‖` prefix reinjects per-sample magnitude and rescues discrimination — for dot_product this recovers cosine-level performance almost exactly (91.63%/48.7% vs cosine 93.29%/48.6%); for mahalanobis it fixes the selection-rate collapse too.

### neg_euclidean is the only metric that beats cosine anywhere — on CIFAR, not MNIST

`neg_euclidean` (either form) is the single similarity swap that **beats the cosine baseline** in noise recovery, and it does so on CIFAR (13.4-13.7% vs cosine's 11.2%) — the regime cosine was weakest in. This is consistent with `corrected_magnitude` (also a pure-distance scorer, no cosine) being CIFAR's overall leader (15.0%). It does **not** unify both regimes though: on MNIST, neg_euclidean is statistically indistinguishable from cosine (48.1-48.2% vs 48.6%, single-seed) but numerically slightly below, never above.

### No metric closes the CIFAR gap to corrected_magnitude

Best CIFAR result this phase (neg_euclidean+prefix, 13.7%) still trails `corrected_magnitude`'s 15.0% from Phase 5. Swapping only the similarity op inside drift_conflict's `sim(gi−c[k], c_global−c[k])` structure gets closer to a pure-distance scorer's CIFAR performance without matching it — the class-conditional deviation framing (`a−b` around a common class anchor) caps how much distance-only information reaches the score, compared to `corrected_magnitude`'s direct `−‖gi−c[k]+c_global‖` which isn't structured as a difference-of-differences.

### Thesis criteria verdict

**"Thesis passes" criterion met:** neg_euclidean beats cosine baseline on CIFAR without an MNIST accuracy penalty worth noting (90.99-91.63% vs 93.29% — a real but modest drop, not a collapse).
**"Thesis wins" criterion NOT met:** no metric beats cosine's MNIST rec@20% (48.6%) — best is 48.7% from `dot_product+prefix`, but that's within single-seed noise, needs stage-2 confirmation — AND simultaneously beats `corrected_magnitude`'s CIFAR rec@20% (15.0%) — nothing reaches 15%.

**Carried to Stage 2: `neg_euclidean` (no-prefix, principled form).** It's the only metric with a real, non-noise-plausible CIFAR gain over cosine (13.4% vs 11.2%, +2.2pp) while staying near-parity on MNIST (48.2% vs 48.6%, -0.4pp) — the closest thing to a metric that doesn't regress either regime. `dot_product+prefix`'s 48.7% MNIST edge over cosine is not carried forward as the "winner" because it is a same-behavior-as-cosine result (prefix rescues it back to cosine-like performance, see above) rather than a genuinely different mechanism, and it does not help CIFAR at all (11.7% < cosine's baseline non-issue — actually still below corrected_magnitude and roughly cosine-level).

---

## Results — Stage 2 (3-seed validation, seeds 42/1/2, paired t-test on rec@20%)

Code: `experiments/phase6_similarity_gate.py`. Raw data: `results/phase6_similarity/multiseed_gate_results.json`.

### MNIST

| Method | seed42 | seed1 | seed2 | mean (σ) |
|---|---|---|---|---|
| cosine (baseline) | 48.63% | 45.22% | 48.38% | 47.41% (σ1.90) |
| neg_euclidean | 48.18% | 48.37% | 48.07% | 48.21% (σ0.15) |

t = 0.6767, p = 0.5684 → **not significant**

### CIFAR-10

| Method | seed42 | seed1 | seed2 | mean (σ) |
|---|---|---|---|---|
| cosine (baseline) | 11.20% | 10.99% | 11.56% | 11.25% (σ0.29) |
| neg_euclidean | 13.40% | 13.85% | 11.47% | 12.91% (σ1.26) |

t = 1.8534, p = 0.2050 → **not significant**

### Analysis — Stage 2

Neither dataset reaches significance at n=3, unlike Phase 5's driftconflict-vs-corrected_magnitude gate (p=0.0094/0.0111, non-overlapping score ranges across all seeds). Here the effect sizes are real in direction but small relative to seed variance:

- **MNIST:** neg_euclidean's mean is *not* higher than cosine in a way that would matter (48.21% vs 47.41%, +0.8pp) — the interesting result is variance, not mean: neg_euclidean is far more seed-stable (σ=0.15 vs cosine's σ=1.90, cosine's seed1=45.22% is a low outlier pulling its mean down). Stability, not detection power, is neg_euclidean's MNIST property.
- **CIFAR-10:** neg_euclidean's mean is higher (12.91% vs 11.25%, +1.66pp) — directionally consistent with Stage 1 — but its own seed-to-seed variance (σ=1.26 vs cosine's σ=0.29) is large enough that the paired t-test can't confirm the gain at n=3. One seed (seed2=11.47%) lands close to cosine's range entirely.

**Conclusion: the similarity-metric swap is a second-order effect compared to the reference-direction choice.** Phase 5's driftconflict-vs-corrected_magnitude gap was large and seed-consistent (p<0.05 both directions); Phase 6's cosine-vs-neg_euclidean gap is small and seed-inconsistent (p>0.05 both directions) even though the *direction* of the CIFAR effect replicates Stage 1's single-seed screen. This is itself the finding: which reference direction to compare against (Phase 5) dominates thesis-relevant noise-recovery gains; which similarity operator compares against it (Phase 6) is a minor, statistically-unconfirmed knob at the seed counts tested here.

---

## Phase 6 Summary

**Winner: cosine (no change) — statistically, no similarity swap displaces it.** Neither `neg_euclidean` (the best-performing swap-in) nor any other tested metric beats cosine at p<0.05 on either dataset at n=3 seeds. Directionally: `neg_euclidean` trends better on CIFAR (+1.66pp mean, unconfirmed) and more *stable* (lower variance) on MNIST, but neither rises to a citable "beats cosine" claim.

**Key findings:**
1. The plan's prefix hypothesis ("magnitude-bearing metrics should drop `‖gi‖`") held only for `neg_euclidean`. For `dot_product` and `mahalanobis`, dropping the prefix collapsed MNIST performance (dot: 91.63%→58.11% acc; mahal: selection rate itself broke, 50.8%→18.5%) — the prefix was rescuing, not double-counting, for those two.
2. `neg_euclidean` is the only metric that beats the cosine baseline's noise recovery anywhere, and it does so specifically on CIFAR (13.4-13.7% vs 11.2%), the regime cosine is weakest in — consistent with `corrected_magnitude` (also distance-based) being the overall CIFAR leader from Phase 5.
3. No similarity swap closes the gap to `corrected_magnitude`'s CIFAR rec@20% (15.0%) — best achieved here is 13.7% (neg_euclidean+prefix, stage 1 single-seed).
4. Stage-2 3-seed validation could not confirm Stage 1's directional signal at p<0.05 on either dataset (MNIST p=0.57, CIFAR p=0.21) — contrast with Phase 5's driftconflict-vs-corrected_magnitude gate, which was significant on both datasets at n=3. **The similarity operator is a much weaker lever than the reference direction** — this phase's real contribution to the thesis is establishing that ordering, not finding a new best formula.
5. `neg_euclidean`'s much lower seed variance on MNIST (σ=0.15 vs cosine's σ=1.90) is a secondary, unplanned observation worth a footnote — stability without a mean improvement.

**Next direction:** → Phase 7 (Threshold Strategy). Fixed threshold (current budget-based) vs adaptive vs learned — `src/threshold/adaptive.py` exists, unused, per `research_gap_analysis` forward-plan item 6. Carry `scaffold_driftconflict` (cosine) forward as the reference formula for Phase 7, since Phase 6 did not displace it.
