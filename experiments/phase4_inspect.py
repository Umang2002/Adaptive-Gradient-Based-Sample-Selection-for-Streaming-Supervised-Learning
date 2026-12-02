import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, random, csv
import numpy as np
import torch
import torch.nn as nn
import yaml

from src.models.cnn import CNN
from src.datasets.mnist import get_mnist
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.methods.gradient import last_layer_grad
from src.methods.gradient_norm import grad_norm_score
from src.methods.loss_based import loss_score
from src.methods.el2n import el2n_score
from src.methods.combined_score import combined_score, alignment_score
from src.similarity.cosine import cosine_sim
from src.reference.average_grads import RunningMeanRef
from src.threshold.budget import ReservoirBudget

WARMUP  = 2000
BUDGET  = 0.50
K_BUF   = 2000
NOISE   = 0.10
N_STEPS = 10000   # how many steps to inspect (covers warmup + 8k active scoring)

OUT_DIR = 'results/phase4_inspect'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def inspect_metric(name, scorer_fn, needs_ref, device, train_dataset, cfg, n_steps):
    seed = cfg['training']['seed']
    set_seed(seed)

    model     = CNN(num_classes=cfg['model']['num_classes'], norm=cfg['model']['norm']).to(device)
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=cfg['training']['lr'],
                                momentum=cfg['training']['momentum'])
    criterion = nn.CrossEntropyLoss()

    injector  = NoiseInjector(
        rate=NOISE, model=model, dataset=train_dataset,
        device=device, num_classes=cfg['model']['num_classes'], seed=seed,
    )

    ref       = RunningMeanRef(dim=model.fc.weight.numel()) if needs_ref else None
    budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)

    rows = []  # (step, label, score, is_mislabelled, accepted, phase)

    data_iter = stream(train_dataset, noise_injector=injector, shuffle_seed=seed)

    for step, (x, y, is_mis, idx) in enumerate(data_iter):
        if step >= n_steps:
            break

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()

        gi    = last_layer_grad(model)
        score = scorer_fn(gi, out.detach(), y, loss.detach().item(), step, ref)

        accept = (step < WARMUP) or budget_fn.should_accept(score)
        budget_fn.update(score)

        if accept:
            optimizer.step()
            if ref is not None:
                ref.update(gi)

        phase = 'warmup' if step < WARMUP else 'active'
        rows.append((step, y.item(), score, int(is_mis), int(accept), phase))

    return rows


def summarise(name, rows):
    active = [(s, mis, acc) for _, _, s, mis, acc, ph in rows if ph == 'active']
    if not active:
        print(f"  {name}: no active-phase rows")
        return

    scores      = np.array([s   for s, _, _ in active])
    is_mis      = np.array([mis for _, mis, _ in active])
    is_accepted = np.array([acc for _, _, acc in active])

    clean_scores = scores[is_mis == 0]
    noisy_scores = scores[is_mis == 1]

    print(f"\n  {'='*60}")
    print(f"  {name}  (active steps: {len(active)})")
    print(f"  {'='*60}")
    print(f"  clean samples : {len(clean_scores):5d}  mean={clean_scores.mean():+.4f}  "
          f"std={clean_scores.std():.4f}  min={clean_scores.min():+.4f}  max={clean_scores.max():+.4f}")
    print(f"  noisy samples : {len(noisy_scores):5d}  mean={noisy_scores.mean():+.4f}  "
          f"std={noisy_scores.std():.4f}  min={noisy_scores.min():+.4f}  max={noisy_scores.max():+.4f}")

    # fraction of noisy samples in bottom 20% by score (= noise recovery metric)
    k = max(1, int(len(scores) * 0.20))
    sorted_idx = np.argsort(scores)
    bottom_k   = is_mis[sorted_idx[:k]]
    rec_20     = bottom_k.mean()
    print(f"  noise rec @20%: {rec_20:.1%}  (bottom {k} samples, {bottom_k.sum()} noisy)")

    # score overlap: fraction of noisy scores that fall ABOVE median clean score
    med_clean  = np.median(clean_scores)
    overlap    = (noisy_scores > med_clean).mean()
    print(f"  noisy > median_clean: {overlap:.1%}  (overlap = failure mode if high)")

    # percentile of each noisy sample in the full score distribution
    pctiles    = np.array([np.searchsorted(np.sort(scores), s) / len(scores)
                           for s in noisy_scores])
    print(f"  noisy percentile: mean={pctiles.mean():.2f}  "
          f"median={np.median(pctiles):.2f}  "
          f"(0=bottom, 1=top — want < 0.20 for detection)")

    # acceptance rate for clean vs noisy in active phase
    acc_rate_clean = is_accepted[is_mis == 0].mean()
    acc_rate_noisy = is_accepted[is_mis == 1].mean()
    print(f"  accept rate: clean={acc_rate_clean:.1%}  noisy={acc_rate_noisy:.1%}")

    # score distribution by decile
    deciles = np.percentile(scores, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    print(f"  deciles: {' '.join(f'{d:+.3f}' for d in deciles)}")

    return {
        'n_active': len(active),
        'clean_mean': clean_scores.mean(), 'noisy_mean': noisy_scores.mean(),
        'rec_20': rec_20, 'overlap': overlap,
        'noisy_pctile_mean': pctiles.mean(),
        'acc_clean': acc_rate_clean, 'acc_noisy': acc_rate_noisy,
    }


def write_csv(name, rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f'{OUT_DIR}/{name}_scores.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'label', 'score', 'is_mislabelled', 'accepted', 'phase'])
        w.writerows(rows)
    print(f"  -> saved {path}")


# ── scorer functions ─────────────────────────────────────────────────────────

def _grad_norm(gi, out, y, loss_val, step, ref):
    return grad_norm_score(gi)

def _loss_reject(gi, out, y, loss_val, step, ref):
    return loss_score(loss_val, reject_high=True)

def _loss_accept(gi, out, y, loss_val, step, ref):
    return loss_score(loss_val, reject_high=False)

def _el2n_reject(gi, out, y, loss_val, step, ref):
    return el2n_score(out, y, reject_high=True)

def _combined_rescaled(gi, out, y, loss_val, step, ref):
    # original Phase 4 formula (broken for noise detection)
    if step < WARMUP or ref is None or not ref.ready:
        return gi.norm().item()
    return combined_score(gi, ref.direction)   # (1+cos)/2 rescaled

def _combined_raw(gi, out, y, loss_val, step, ref):
    if step < WARMUP or ref is None or not ref.ready:
        return gi.norm().item()
    d = ref.direction
    if d is None or d.norm().item() < 1e-8:
        return gi.norm().item()
    return gi.norm().item() * cosine_sim(gi, d.to(gi.device))

def _alignment_rescaled(gi, out, y, loss_val, step, ref):
    if step < WARMUP or ref is None or not ref.ready:
        return 0.5
    return alignment_score(gi, ref.direction)  # (1+cos)/2

def _alignment_raw(gi, out, y, loss_val, step, ref):
    if step < WARMUP or ref is None or not ref.ready:
        return 0.0
    d = ref.direction
    if d is None or d.norm().item() < 1e-8:
        return 0.0
    return cosine_sim(gi, d.to(gi.device))


METRICS = [
    ('grad_norm',          _grad_norm,          False),
    ('loss_reject',        _loss_reject,         False),
    ('loss_accept',        _loss_accept,         False),
    ('el2n_reject',        _el2n_reject,         False),
    ('combined_rescaled',  _combined_rescaled,   True),
    ('combined_raw',       _combined_raw,        True),
    ('alignment_rescaled', _alignment_rescaled,  True),
    ('alignment_raw',      _alignment_raw,       True),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric', default=None)
    parser.add_argument('--steps', type=int, default=N_STEPS,
                        help=f'steps to inspect (default {N_STEPS})')
    parser.add_argument('--no-csv', action='store_true',
                        help='skip CSV write (just print stats)')
    args = parser.parse_args()

    cfg    = yaml.safe_load(open('configs/base.yaml'))
    device = get_device()
    train_dataset, _ = get_mnist(data_dir=cfg['data_dir'])

    print(f"device: {device} | steps: {args.steps} | warmup: {WARMUP} | noise: {NOISE:.0%}")

    to_run = [(n, fn, ref) for n, fn, ref in METRICS
              if args.metric is None or n == args.metric]

    summaries = {}
    for name, fn, needs_ref in to_run:
        print(f"\nRunning inspection: {name} ...")
        rows = inspect_metric(name, fn, needs_ref, device, train_dataset, cfg, args.steps)
        if not args.no_csv:
            write_csv(name, rows)
        summaries[name] = summarise(name, rows)

    # comparison table
    print(f"\n\n{'='*80}")
    print(f"  Inspection Summary  ({args.steps} steps, warmup={WARMUP}, noise={NOISE:.0%})")
    print(f"{'='*80}")
    print(f"  {'Metric':<22} {'clean_mean':>11} {'noisy_mean':>11} "
          f"{'rec@20%':>9} {'noisy_pctile':>13} {'acc_noisy':>10}")
    print(f"  {'-'*78}")
    for name, _, _ in METRICS:
        if name not in summaries or summaries[name] is None:
            continue
        s = summaries[name]
        print(f"  {name:<22} {s['clean_mean']:>+11.4f} {s['noisy_mean']:>+11.4f}"
              f" {s['rec_20']:>9.1%} {s['noisy_pctile_mean']:>13.2f}"
              f" {s['acc_noisy']:>10.1%}")
    print(f"{'='*80}")
    print(f"\n  clean_mean vs noisy_mean: want noisy < clean (noisy at bottom of ranking)")
    print(f"  noisy_pctile: 0=bottom, 1=top — want < 0.20 for detection")
    print(f"  rec@20%: % mislabelled in bottom 20% — want > 80% (TracIn benchmark)")


if __name__ == '__main__':
    main()
