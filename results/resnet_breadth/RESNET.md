# RESNET.md — ResNet-18 breadth run (CIFAR-10)

Date: 2026-08-06 · seed 42 · `experiments/resnet_cifar.py`, `experiments/resnet_figures.py`

---

## Why This Run Exists

Every result up to Phase 9 used the 2/3-layer CNN. The proposal's Phase 1 lists ResNet as a future extension
and it was never run. `CIFAR100.md` Finding 2 then claimed detection collapse is **monotone in model
competence** (MNIST 93% acc → 48.6% prec@20; CIFAR-10 45.8% → 15.0%; CIFAR-100 10.5% → 6.9%, inverted).
A stronger architecture at fixed class count is the direct test: if competence is what the score needs,
a better CIFAR-10 model should detect better.

---

## Config — Frozen Transplant

Copied from `experiments/phase5_reference_cifar.py`. Only the model differs.

| Knob | Value |
|---|---|
| Model | `ResNet` (`src/models/resnet.py`), 18-layer CIFAR variant, 3×3 stem, no maxpool, 11.17M params |
| Norm | **GroupNorm(8)** — BatchNorm is invalid at bs=1, `norm='bn'` exists as ablation only |
| Last layer | `fc` 512→10, grad dim **5120** (CNN3: 2048→10, dim 20480) |
| Gradient | last-layer weight (Phase 3 default) |
| Optimiser | SGD lr=0.001 momentum=0.9, bs=1, single pass, 50 000 samples |
| Noise | 10% adversarial highest-wrong-class (TracIn protocol), 5 000 mislabelled |
| Threshold | `ReservoirBudget(budget=0.50, K=2000)`, warmup 200 |

New files: `src/models/resnet.py` (was empty), `experiments/resnet_cifar.py`, `experiments/resnet_figures.py`.
`resnet_cifar.py` also logs AUROC / AP / recall and `per_sample.npz` — the Phase 5 CIFAR runs did not.

---

## Results — seed 42

Chance prec@20% = 10% (the noise rate). Ceiling = 50%. `recall = 2 × prec@20%`.

| Run | Acc | Sel% | prec@20% | recall | AUROC | AP | Time | Speedup |
|---|---|---|---|---|---|---|---|---|
| `no_filter` | **41.14%** | 100.0% | 9.97% (chance) | — | — | — | 1277s | 1.00x |
| `corrmag` (Phase 9 CIFAR winner) | 26.41% | 41.3% | **7.25%** | 14.5% | **0.443** | 0.086 | 1178s | 1.08x |
| `driftconflict` (MNIST winner) | 25.12% | 43.9% | 10.62% | 21.1% | 0.549 | 0.107 | 1251s | 1.02x |
| `grad_norm` (GraNd) | 26.84% | 32.5% | 10.09% | 20.1% | 0.506 | 0.103 | 1282s | 1.00x |

CNN3 bars for the same pipeline: `corrmag` 45.78% / 15.04%, `driftconflict` 46.32% / 11.2%
(`results/phase5_reference/scaffold_cifar/`).

![fig](fig_resnet18_cifar10.png)

---

## Finding 1 — ResNet is *less* competent here, so the hypothesis is not refuted, it is untested

ResNet-18 no-filter reaches 41.14%, **below** CNN3's 45.78% filtered result. At bs=1, single pass, lr=0.001,
11.17M params get ~50 000 updates — the network underfits; the left panel shows it still climbing at the end
of the stream. Competence did not go up, so the CIFAR-100 prediction (detection tracks competence) is
consistent with what happened: detection did not go up either. This run does **not** provide the
higher-competence point the precondition claim needs.

## Finding 2 — `corrmag` inverts again (AUROC 0.443)

The Phase 9 CIFAR winner scores mislabelled samples *higher* than clean ones on ResNet, the same failure seen on
CIFAR-100 (0.400). Its 7.25% prec@20 is below chance and far outside the CNN3 seed spread (15.0/14.4/13.9 over
seeds 42/123/7, σ≈0.5pp), so this is a real regime change, not seed noise. Per-segment AUROC (right panel) shows
it stays inverted for the whole stream (0.423 → 0.442 → 0.450) — it never recovers as the model improves.

`corrmag`'s score is `-‖gi − c[k] + c_global‖`, i.e. purely magnitude of the drift-corrected gradient. Under
GlobalAvgPool the last-layer gradient is `(p − e_y) ⊗ h(x)` with `h(x)` a 512-d pooled feature whose norm varies
much less across samples than CNN3's 2048-d flattened conv map. That compresses the magnitude signal the score
depends on, and any remaining variation tracks residual size, which is *large* for hard-but-clean samples too.

## Finding 3 — `driftconflict` is the only score above chance, and it improves late

Segment AUROC 0.546 → 0.520 → **0.591**: the direction-based score gets better as the model gets better, over
the exact stretch where accuracy climbs 25%→41%. `grad_norm` moves the opposite way (0.527 → 0.505, decaying to
chance). This is the first CIFAR evidence *in the direction of* the competence precondition — same architecture,
same stream, competence rising with step index, ranking quality rising with it — but the effect is small
(0.591 AUROC, 10.6% prec@20 is still chance-level in the pooled ranking) and it is one seed.

Note this reverses the Phase 9 CIFAR ordering: on ResNet `driftconflict` (the MNIST winner) beats `corrmag`
on every ranking metric. Sub-Q2's "regime-dependent by dataset" verdict is really "regime-dependent by
gradient geometry", and architecture moves it as much as dataset does.

## Finding 4 — filtering costs 14–16pp of accuracy and buys no speedup

All three filtered runs land at 25–27% versus 41.14% no-filter, at 32–44% selection. Speedup 1.00–1.08x: the
per-sample scoring pass costs back everything saved by skipping optimiser steps, exactly the Phase 9 MNIST
negative result, now confirmed on CIFAR-10 with a real Phase-0 denominator (Phase 9 could not compute CIFAR
speedup at all — no CIFAR baseline existed. This run supplies one, for the ResNet arch).

---

## Status / Next

- seed 42 only. Repo bar is 3 seeds; do not cite the numbers in the thesis until seeds 1/2 are run
  (`--seed 1`, `--seed 2`, ~85 min per seed on MPS).
- The competence confound is the thing to fix, not the architecture. Cheapest clean test: give ResNet-18
  a **multi-epoch or pretrained** start so it actually exceeds CNN3 accuracy at bs=1 streaming time, then rerun
  the same four scorers. Phase 1's `pretrained` track already exists for exactly this.
- `resnet9` (1.23M params, 6.5 ms/sample vs ResNet-18's 13.7) is the practical arch for seed sweeps —
  ResNet-18 is 16x the wall-clock of CNN3 per run.
