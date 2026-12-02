# CIFAR100.md — CIFAR-100 breadth run (Phase 9 Limitation #6)

Date: 2026-08-04 · seed 42 · single pass · `notebooks/phase5_reference/drift_conflict/improve_noise_detection.ipynb`

---

## Why This Run Exists

Phase 9 closed with CIFAR-10 at 45.78% acc / 15.04% rec@20% against MNIST's 93.29% / 48.63%, and no explanation
for the gap — only the label "regime-dependent". Two competing readings:

- **(A) method failure** — the score stops separating mislabelled samples once gradient signal degrades
- **(B) capacity failure** — the 3-layer CNN is simply too weak on CIFAR, and selection is incidental

CIFAR-100 discriminates: same architecture, same optimiser, same 50 000-sample stream, 10x the classes,
500 samples/class instead of 5 000. Under (A) detection must degrade further; under (B) it need not.

---

## Config — Frozen Transplant, Nothing Tuned

Copied verbatim from the Phase 9 CIFAR winning config (`experiments/phase5_reference_cifar.py`). Only
`num_classes: 10 → 100` differs, because the dataset forces it.

| Knob | Value |
|---|---|
| Model | `CifarCNN3`, `norm='none'`, fc 2048→100 (grad dim 204 800) |
| Gradient | last-layer weight (Phase 3 default) |
| Optimiser | SGD lr=0.001 momentum=0.9, batch size 1, single pass, 50 000 samples |
| Noise | 10% adversarial highest-wrong-class (TracIn protocol), 5 000 mislabelled |
| Threshold | `ReservoirBudget(budget=0.50, K=2000)` |
| Warmup | 200 |

New files: `src/datasets/cifar100.py`, `configs/cifar100.yaml`, `data/cifar-100-python/`.

---

## Results

| Run | Score | Acc | Sel | Speedup | prec@20% | of ceiling | AP | AUROC | Time |
|---|---|---|---|---|---|---|---|---|---|
| `no_filter` | 1.0 (accept all) | **19.69%** | 100.0% | 1.00x | — | — | — | — | 106s |
| `corrmag` | `-‖gi − c[k] + c_global‖` | 10.50% | 46.1% | 0.60x | **6.91%** | 13.8% | 0.080 | **0.400** | 175s |
| `driftconflict` | `‖gi‖·cos(gi − c[k], c_global − c[k])` | 11.43% | 47.1% | 0.41x | **6.06%** | 12.1% | 0.086 | 0.467 | 258s |
| `grad_norm` | `‖gi‖` | 14.60% | 51.5% | 0.73x | 10.45% | 20.9% | 0.103 | 0.513 | 145s |

Chance prec@20% = 10% (the noise rate). Ceiling = 50% (0.10·N mislabelled cannot fill more than half of a
0.20·N bucket). Chance accuracy = 1%.

**Every evaluation axis is negative.** Filtering costs 5.1–9.2pp of accuracy versus training on everything,
runs 1.4–2.4x slower, and detects mislabelled samples at or below chance.

### Finding 1 — `corrmag` is inverted, not merely uninformative

AUROC 0.400 < 0.5 means mislabelled samples score systematically *higher* than clean ones: the Phase 9 CIFAR
winner preferentially **accepts** the noise it is designed to reject. `driftconflict` is also below 0.5 (0.467).
`grad_norm` sits at chance (0.513), consistent with GraNd having no direction signal to lose in the first place.
An inverted ranker is a stronger negative result than a random one — it means the sign of the assumed
relationship between the score and label correctness does not hold in this regime.

### Finding 2 — the collapse is monotone in model competence

| Dataset | Final model acc | prec@20% | of ceiling | Ranking |
|---|---|---|---|---|
| MNIST | 93.29% | 48.63% | 97.3% | strong |
| CIFAR-10 | 45.78% | 15.04% | 30.1% | weak |
| CIFAR-100 | 10.50% | 6.91% | 13.8% | inverted |

The score is a *model-derived* quantity: `gi = (p − e_y) ⊗ h(x)`. Detection requires (i) `h(x)` clustered by
class, so `c[k]` is a meaningful consensus direction, and (ii) the model confident on the *true* class, so the
residual `p − e_y` of a mislabelled sample is distinctive. Both fail as accuracy falls. Timing compounds it:
MNIST reaches 93% by step 8 000 (13% of the stream) and scores the rest with a competent model; CIFAR-10
plateaus near 40%; CIFAR-100 is still under 20% at the end, so the entire stream is ranked by a model that has
not learned the classes, and the final pooled sort mixes those uninformative early scores into the ranking.

Reading: the method has a **precondition**, not a defect — it needs a model competent enough that gradient
direction encodes class consensus. This is a sharper answer to Sub-Q2 than "regime-dependent".

### Finding 3 — CIFAR-100 confounds two variables, and this run does not separate them

CIFAR-100 lowers model competence *and* raises class count to 100. Both predict collapse:
`c[k]` is estimated from ~500 samples instead of ~5 000, and warmup 200 over 100 classes seeds only ~2
samples/class (a 300-step smoke run had 211 steps fall back to `‖gi‖` because `c[k]` was unseeded).
Not separated here. To separate:

- rerun CIFAR-100 with warmup scaled to class count (~2 000) — isolates the warmup/estimation effect
- **cleaner**: cripple the CIFAR-10 model to ~10% accuracy with class count held at 10 — isolates competence

---

## Correction to `PHASE9.md` — precision compared against a recall benchmark

Phase 9 records MNIST as "**failed** — 44pp short" of TracIn's 93%. That comparison is invalid.
`recovery_at_top_k` (`src/eval/noise_filtering.py`) is **precision** in the bottom 20% of the stream; TracIn's
93%/80% figures are **recall**. At 10% noise and k=20% they convert exactly, `recall = 2 × prec@20%`, and
precision's ceiling is 50%:

| | prec@20% | recall | TracIn target | corrected verdict |
|---|---|---|---|---|
| MNIST | 48.63% | **97.3%** | 93% | **exceeds the benchmark** |
| CIFAR-10 | 15.04% | 30.1% | 80% | fails |
| CIFAR-100 | 6.91% | 13.8% | 80% | fails (inverted) |

MNIST is 2.7pp from a mathematically perfect ranking, not 44pp short of anything. `PHASE9.md`'s Fig B
table, benchmark-comparison table and summary paragraph all need this fix, and it changes the thesis's headline:
the method **beats TracIn where its precondition holds**.

---

## Harness Bug Found (and its blast radius)

The notebook's first `no_filter` run reported 1.00% accuracy at 0.4% selection. Cause: a constant score routed
through `ReservoirBudget`, where acceptance is `score > tau` and `tau` is a percentile of a buffer of identical
values — so `1.0 > 1.0` is False and everything after warmup was rejected. Fixed with a `use_budget=False` path
for the Phase 0 protocol; the number in the table above comes from that fixed run.

**Blast radius: none outside this notebook.** `experiments/phase0_baseline.py` uses
`accept_fn = lambda score, step: True` and never touches `ReservoirBudget`; every other experiment uses a
non-constant scorer, where the percentile threshold behaves normally. No previously reported result is affected.

---

## Status / Next

- `metrics.json`, `per_sample.npz`, `fig_cifar100_transplant.png`, `fig_cifar100_diagnostics.png` written here.
- `corrmag` / `driftconflict` / `grad_norm` rows are seed 42 only — a 3-seed gate (42/1/2) is required before
  any of this enters the thesis, same bar as every other phase. The direction of the result (all axes negative,
  AUROC inverted) is far outside the seed-to-seed spread seen on CIFAR-10 (acc σ ≈ 6pp, rec@20% σ ≈ 0.5pp), so
  the conclusion is unlikely to move, but the numbers are not yet citable.
- The competence-vs-class-count experiment in Finding 3 is the highest-value follow-up: it converts a negative
  breadth result into a stated precondition for the method, which is a thesis contribution rather than a gap.
