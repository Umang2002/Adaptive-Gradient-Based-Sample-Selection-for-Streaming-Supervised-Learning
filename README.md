# Adaptive Gradient-Based Sample Selection for Streaming Supervised Learning

Master's thesis — Umang Ashokbhai Dobariya, Technical University of Applied Sciences Würzburg-Schweinfurt (THWS).
LaTeX source: `thesis/main.tex`.

## Problem

Labelled samples arrive one at a time. For each one the learner must decide, online and without
replay, checkpoints or future data, whether to train on it (accept) or skip it (reject). Scoring
is gradient-based; the stream carries 10% label noise injected under the TracIn protocol.

## Research Questions

1. **Scoring metric** — which single-sample measure works best for streaming accept/reject:
   gradient norm, loss, EL2N, or magnitude × alignment?
2. **Reference direction** — which online reference best identifies useful samples: running
   average, last-K gradients, momentum buffer, last parameter update, probe set (TracIn-style),
   or per-class SCAFFOLD control variates?
3. **Threshold strategy** — fixed, adaptive, or budget threshold when stream length is unknown?

Similarity metric (cosine, dot product, negative Euclidean, Mahalanobis) is compared as part of
the alignment machinery, not as a separate question.

## Main Results

- `grad_norm`: highest accuracy, detects none of the corrupted samples. `loss`/`EL2N` reject:
  catch most corruption, at an accuracy cost. No single-sample quantity does both.
- A single all-class reference direction is near-orthogonal to arriving gradients → similarity
  term collapses to a narrow band.
- **Per-class drift correction** (SCAFFOLD control variates moved from clients to classes,
  `drift_conflict`): 93.29% accuracy, 97.3% recall of mislabelled MNIST samples in top 20%,
  training on ~50% of the stream. 71.8% recall under trained-scorer noise.
- Does not transfer as one formula: on CIFAR-10 a magnitude-based corrected score detects
  better; on CIFAR-100 the ranking inverts.

## Benchmarks

| Method | Target | Outcome |
|--------|--------|---------|
| GraNd (NeurIPS 2021) | 50% data reduction | met (both pipelines) |
| TracIn MNIST | 93% mislabelled @ top 20% | met numerically (easier noise form, left open) |
| TracIn CIFAR-10 | 80% mislabelled @ top 20% | not met |
| GRAD-MATCH (ICML 2021) | 2–3× training speedup | not met (structural, batch size 1) |

## Pipeline

```
Phase 0 → end-to-end baseline (train all, no filter, log 4 metrics)
Phase 1 → minimal prototype: 2-layer CNN, MNIST, no BN, batch=1
Phase 2 → streaming loop (sample-by-sample)
Phase 3 → gradient computation (last-layer)
Phase 4 → scoring metric
Phase 5 → reference direction ★ core contribution
Phase 6 → similarity metric
Phase 7 → threshold strategy
Phase 8 → accept or reject
Phase 9 → evaluate (data efficiency, selection rate, speedup, noise filtering)
Breadth  → ResNet on CIFAR-10, CIFAR-100, noise-protocol check
```

## Setup

```bash
cd step_thesis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running Experiments

```bash
python experiments/phase0_baseline.py            # baseline, MNIST (phase0_baseline_cifar.py for CIFAR-10)
python experiments/phase1_prototype.py           # streaming prototype
python experiments/phase4_scoring.py --metric loss_reject
python experiments/phase5_reference.py --ref <name>   # phase5_reference_cifar.py for CIFAR-10
python experiments/phase6_similarity_gate.py
python experiments/phase7_threshold.py --strategy all # phase7_threshold_cifar.py for CIFAR-10
python experiments/multiseed_gate.py             # 3-seed gate
python experiments/phase9_evaluate.py            # aggregate all metrics.json
python experiments/resnet_cifar.py --arch resnet18
python experiments/noise_protocol_check.py
python experiments/thesis_figures.py             # figures → thesis/Figures/
```

Add `--wandb` to log to Weights & Biases.

## Project Structure

```
src/
├── models/        CNN, ResNet
├── datasets/      MNIST, CIFAR-10, CIFAR-100 loaders
├── streaming/     stream loop, noise injector
├── methods/       scoring metrics (Phase 4)
├── reference/     reference directions incl. per-class SCAFFOLD (Phase 5)
├── similarity/    cosine, dot, neg-Euclidean, Mahalanobis (Phase 6)
├── threshold/     fixed, adaptive, budget (Phase 7)
└── eval/          4 evaluation metrics (Phase 9)

experiments/       runnable scripts
configs/           YAML experiment configs
notebooks/         Phase 4–5 analysis notebooks
results/           per-phase outputs (metrics.json, figures, PHASE*.md write-ups)
thesis/            LaTeX source, chapters, figures, bibliography
presentation/      defense slides and prep material
tests/             unit tests
```
