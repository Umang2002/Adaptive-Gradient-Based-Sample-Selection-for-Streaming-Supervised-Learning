# PHASE9.md — Phase 9: Evaluate Results

---

## Context (Why This Phase Exists)

Phases 0–7 are complete; every experiment already logs the 4 proposal metrics (data efficiency, selection rate,
training speedup, noise filtering) into a per-run `metrics.json`. Nothing had aggregated those scattered results
into one final answer, and the 2026-07-19 gap review's breadth findings had not been written down anywhere
citable. Phase 9 is synthesis + writing, **not** a new method search — it reads existing files and computes two
ratios, no retraining.

---

## What's Synthesized

- `experiments/phase9_evaluate.py` — walks every `results/phase{0,1,4,5,6,7}*/**/metrics.json` on disk (83 runs
  found, all with complete `final_test_acc`/`dataset`/`train_time_sec`/`noise_recovery_at_top_20pct` — no missing
  data). Writes `results/phase9_evaluate/all_results.{json,csv}`.
- `experiments/phase9_figures.py` — Fig A + Fig B below.
- Source docs cross-referenced: `results/phase4_scoring/PHASE4.md`, `results/phase5_reference/PHASE5.md`
  (+ `memory/scaffold_investigation.md` for the SCAFFOLD track's regime-dependent resolution),
  `results/phase6_similarity/PHASE6.md`, `results/phase7_threshold/PHASE7.md`.

Run counts by phase: phase0=2, phase1=4, phase4=11, phase5=38, phase6=16, phase7=12.

---

## Results

### Fig A — Data efficiency (accuracy vs selection rate)

![Fig A](fig_a_data_efficiency.png)

All 77 non-baseline runs (phases 4–7, both datasets). MNIST clusters tightly near its full-data floor (96.4%)
across a wide selection-rate range; CIFAR sits 45–55pp lower in absolute accuracy at every selection rate — the
model-capacity gap dominates over anything the selection method changes. Most runs land at or near the 50%
selection-rate line by design (all phases target `budget=0.5`).

### Fig B — Noise filtering (best method per phase vs TracIn)

![Fig B](fig_b_noise_filtering.png)

Best-per-phase values sourced from each phase's own `PHASE{4,5,6,7}.md` verdict, not re-derived:

| Phase | MNIST best method | Rec@20% | CIFAR best method | Rec@20% |
|---|---|---|---|---|
| 0 (no filter) | — | 9.9% (chance) | — (no CIFAR Phase 0 run) | — |
| 4 (scoring) | loss_reject / el2n_reject | 49.8% | not run (Phase 4 is MNIST-only) | — |
| 5 (reference) | drift_conflict | 48.6% | corrected_magnitude | 15.0% |
| 6 (similarity) | cosine (unchanged — no swap wins) | 48.6% | cosine carrier (unchanged) | 11.2% |
| 7 (threshold) | budget (incumbent, unbeaten) | 48.6% | budget, **carrier not confirmed** — see Limitations | 11.2% |

Both datasets fall well short of the TracIn target (93% MNIST / 80% CIFAR) at every phase — see Benchmark
Comparison.

### Winning-pipeline table

Two canonical configs — Sub-Q2 (Phase 5) has no universal winner, so the pipeline is regime-dependent by dataset:

**MNIST: `drift_conflict` (cosine) + `budget` threshold** — `results/phase5_reference/scaffold_mnist/scaffold_driftconflict_warmup200/`

| Metric | Value | Benchmark | Verdict |
|---|---|---|---|
| Final test acc | 93.29% | full-data floor 96.39% (noisy) / 98.20% (clean) | −3.10pp vs noisy floor for ~51% less data |
| Selection rate | 49.14% | GraNd 50% reduction | met |
| Training speedup | **0.49x (2.05x SLOWER)** — 215.16s vs 105.18s floor | GRAD-MATCH 2–3x | **failed, badly** |
| Noise rec@20% | 48.63% | TracIn 93% | **failed** — 44pp short |

Alternative (statistically tied, Phase 7 stage 2, n=3, p=0.73): `adaptive_b0.5` — mean acc 91.86% (σ0.99, vs
budget's σ2.40), no preset rate needed, but own selection rate swings 36.6%/10.3%/11.0% across seeds
(unpredictable — see Phase 7 doc). Its train_time (211.57s) is equally slow (0.50x, 2.01x slower than floor).

**CIFAR: `corrected_magnitude` + `budget` threshold** — `results/phase5_reference/scaffold_cifar/cifar_corrmag_warmup200/`

| Metric | Value | Benchmark | Verdict |
|---|---|---|---|
| Final test acc | 45.78% | no CIFAR full-data floor exists (gap, see Limitations) | not comparable |
| Selection rate | 48.63% | GraNd 50% reduction | met |
| Training speedup | **N/A** — no Phase 0 CIFAR baseline to divide by | GRAD-MATCH 2–3x | **not computable** |
| Noise rec@20% | 15.04% | TracIn 80% | **failed** — 65pp short |

---

## Benchmark Comparison — Summary

| Method | Target | MNIST result | CIFAR result |
|---|---|---|---|
| GraNd (50% data reduction) | ≤50% data, competitive acc | met (49.1% sel, −3.1pp acc) | met (48.6% sel), acc not comparable (no floor) |
| GRAD-MATCH (2–3x speedup) | wall-clock speedup | **failed — 2.05x slower**, every filtered run (n=53) is slower than the no-filter floor | not computable, no baseline |
| TracIn (80%/93% @ top 20%) | mislabelled-sample precision | 48.6% (44pp short) | 15.0% (65pp short) |

The training-speedup result is the phase's most important negative finding: per-sample scoring (gradient
computation on every streamed sample, including rejected ones) costs more wall-clock time than it saves by
training on fewer samples. Data efficiency (fewer samples to reach comparable accuracy) and wall-clock speedup
are not the same claim, and only the first is supported by this pipeline as implemented — see [[project_thesis]]
for how this reframes the "training speedup" evaluation axis going forward.

---

## Consolidated Sub-Question Answers

**Sub-Q1 (best single-sample value metric):** No universal winner. `grad_norm` maximizes accuracy (96.69%) via a
curriculum effect, not noise filtering (0% rec@20% — GraNd's own failure mode, reproducing the
CGPA/salary sanity-check example). `loss_reject`/`el2n_reject` maximize noise detection (49.8%) at an accuracy
cost (93.8–93.9%). The **combined score** (`‖gi‖ × sim`, this thesis's proposed method) is the only family that
does reasonably on both axes at once (Phase 5's drift_conflict: 93.3% acc / 48.6% rec@20%). Full detail:
`results/phase4_scoring/PHASE4.md`.

**Sub-Q2 (best reference direction):** **Regime-dependent, not universal** — the phase's central finding.
`drift_conflict` (cosine-based, direction-sensitive) wins MNIST's low-gradient-variance regime; `corrected_magnitude`
(norm-based, no cosine term) wins CIFAR's high-gradient-variance regime; both confirmed p<0.05 over 3 seeds
(`memory/scaffold_investigation.md`, resolved 2026-07-13). Phase 6's similarity-metric sweep (cosine vs dot/
neg_euclidean/mahalanobis) found no swap displaces cosine at p<0.05 on either dataset — similarity operator choice
is second-order compared to the reference-direction choice. Full detail: `results/phase5_reference/PHASE5.md`,
`results/phase6_similarity/PHASE6.md`.

**Sub-Q3 (accept/reject without fixed budget):** Not resolved in favor of the no-preset-budget approach.
`fixed` threshold collapses catastrophically (selection rate <0.5% post-warmup, CIFAR never escapes chance
accuracy) — a static threshold is structurally wrong for a non-stationary streaming score distribution.
`adaptive` (self-tightening, `tau = mu + beta*sigma`) is statistically indistinguishable from `budget` at the
rate-matched `beta=0.5` (p=0.73 MNIST, p=0.46 CIFAR, n=3) but its own selection rate is unpredictable across
seeds on MNIST (10–37% range) — the practical advantage of "no preset rate" is undercut by not being able to
predict what rate you'll actually get. `budget` remains the safer default. Full detail:
`results/phase7_threshold/PHASE7.md`.

---

## Limitations & Future Work

1. **Phase 7's CIFAR threshold comparison used the superseded carrier scorer.** `experiments/phase7_threshold_cifar.py`
   line 34 comment says "cifar_driftconflict, CIFAR winner" and calls `make_driftconflict` — but the SCAFFOLD
   track resolved 2026-07-13 (before Phase 7 ran, 2026-07-18) that `corrected_magnitude`, not `drift_conflict`,
   is CIFAR's actual winner (p=0.011, 3-seed paired t-test). Phase 7's CIFAR `budget` vs `adaptive` comparison is
   therefore validated on the wrong carrier for CIFAR; its qualitative conclusion (fixed collapses, adaptive ties
   budget) is plausible but not confirmed on the pipeline this doc reports as CIFAR's winning config. **Future
   work: rerun Phase 7's CIFAR threshold sweep with `corrected_magnitude` as the carrier.**
2. **No CIFAR Phase 0 (full-data, no-filter) baseline exists.** Blocks a CIFAR training-speedup ratio and a CIFAR
   accuracy-floor comparison in the winning-pipeline table above. Cheapest unblock for future work.
3. **ResNet architecture stub** — `src/models/resnet.py` is 0 bytes, never wired into any experiment. All results
   are 2–3 layer plain CNNs (no BatchNorm, per the streaming batch-size=1 constraint).
4. **Norm variants never swept** — `CNN(norm=...)` supports `'ln'`/`'gn'` in the model code, but every experiment
   config hardcodes `norm: 'none'`. The Phase 1 norm-architecture track (BatchNorm/LayerNorm/GroupNorm) from the
   original proposal was never run.
5. **Pretrained-vs-scratch track never run** — no `pretrained` flag exists anywhere in `experiments/` or `src/`;
   every run trains from scratch. The proposal's "pretrained model" track (Phase 1) is unexercised.
6. **CIFAR-100 untouched** — no reference to it anywhere in the repo; only MNIST and CIFAR-10 have been run.
7. **Full-gradient ablation (Phase 3) deferred** — all experiments use last-layer-only gradients (the practical
   default); the full-gradient and projected-gradient ablations from the proposal grid were never run.
8. **Determinantal / RHO-LOSS scoring are 0-byte stubs** — `src/methods/determinantal.py`,
   `src/methods/rho_loss.py` — Phase 4's scoring-metric grid never covered these two proposed options.
9. **GRAD-MATCH baseline absent from `step_thesis/` scope** — it lives only in the off-limits `streaming_thesis/`
   repo ([[feedback_folder_scope]]), so this thesis has no in-scope GRAD-MATCH comparison run, only the literature
   benchmark number used as a target line.
10. **Oja's-rule streaming-PCA warmup is dead code** — `src/reference/ojas_warmup.py` exists (31 lines) but is
    never imported by any experiment script. The proposal's "streaming PCA warmup" phase-2 feature was written
    but never wired in.
11. **Training-speedup framing needs to change** (see Benchmark Comparison) — every filtered MNIST run (n=53) is
    wall-clock *slower* than the unfiltered baseline, because per-sample scoring overhead (a gradient computation
    on every streamed sample, accepted or not) outweighs the savings from training on fewer samples. The proposal's
    "training speedup" claim should be reframed as "data efficiency" (fewer samples for comparable accuracy) —
    the two are not the same claim, and only the first holds up here.
12. **Professor update overdue since 2026-05-06** — 2.5 months of SCAFFOLD-through-Phase-9 work unreported
    ([[professor_updates]]), not a Phase 9 technical gap but a real outstanding action item.

---

## Phase 9 Summary

**No universal winner on any of the three sub-questions — the thesis's central finding is that the right method
is regime-dependent (dataset/gradient-variance-dependent) rather than a single fixed formula.** The pipeline
meets the GraNd data-reduction benchmark on both datasets (≈49% selection rate) but falls well short of the
TracIn noise-detection benchmark on both (48.6%/15.0% vs 93%/80% targets), and **fails the GRAD-MATCH speedup
benchmark outright on MNIST** (2.05x slower, not faster) because per-sample scoring overhead is not free in this
implementation — CIFAR's speedup number is simply missing (no baseline run). The most actionable regressions for
future work are, in order of cost to fix: (a) the Phase 7 CIFAR carrier-scorer mismatch (rerun, cheap), (b) the
missing CIFAR Phase 0 baseline (one training run, cheap), (c) the breadth gaps (ResNet/norm-variants/pretrained/
CIFAR-100/full-gradient/determinantal/RHO-LOSS — all genuinely unrun, not just undocumented).

**Next direction:** breadth experiments per the Limitations list, prioritized by (a)/(b) above since they're
cheap and directly strengthen this phase's own reported numbers; then thesis-manuscript prose via the
`section_writing` skill, using this doc as source of truth.
