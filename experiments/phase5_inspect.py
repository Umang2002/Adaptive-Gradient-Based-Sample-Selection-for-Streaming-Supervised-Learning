import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import numpy as np
import torch
import torch.nn as nn
import yaml
import matplotlib.pyplot as plt

from src.models.cnn import CNN
from src.datasets.mnist import get_mnist
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.methods.gradient import last_layer_grad
from src.threshold.budget import ReservoirBudget
from experiments.phase5_reference import make_scaffold_driftconflict, set_seed, get_device

WARMUP  = 200
BUDGET  = 0.50
K_BUF   = 2000
NOISE   = 0.10
N_STEPS = 60000   # matches SCAFFOLD_RESULTS.md single-seed protocol (93.3% acc / 48.6% rec@20%)
SEED    = 42

CSV_DIR = 'results/phase5_reference/inspect'
FIG_DIR = 'results/phase5_reference/figures'

CLEAN_COL = '#4C8BB5'
NOISY_COL = '#D94F3D'
ACCEPT_ALPHA = 0.85
REJECT_ALPHA = 0.35


def run():
    set_seed(SEED)
    cfg    = yaml.safe_load(open('configs/base.yaml'))
    device = get_device()
    train_dataset, _ = get_mnist(data_dir=cfg['data_dir'])

    model     = CNN(num_classes=10, norm='none').to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    injector  = NoiseInjector(rate=NOISE, model=model, dataset=train_dataset,
                               device=device, num_classes=10, seed=SEED)

    ref, _, on_acc, make_scorer = make_scaffold_driftconflict(model, optimizer, None, device)
    scorer    = make_scorer(WARMUP)
    budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)

    rows = []  # (step, label, score, is_mislabelled, accepted, phase)
    data_iter = stream(train_dataset, noise_injector=injector, shuffle_seed=SEED)

    for step, (x, y, is_mis, idx) in enumerate(data_iter):
        if step >= N_STEPS:
            break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()

        gi    = last_layer_grad(model)
        score = scorer(gi, out.detach(), y, loss.detach().item(), step)

        accept = (step < WARMUP) or budget_fn.should_accept(score)
        budget_fn.update(score)

        if accept:
            optimizer.step()
            on_acc(gi)

        phase = 'warmup' if step < WARMUP else 'active'
        rows.append((step, y.item(), score, int(is_mis), int(accept), phase))

        if (step + 1) % 10000 == 0:
            print(f'  step {step+1}/{N_STEPS}')

    return rows


def write_csv(rows):
    os.makedirs(CSV_DIR, exist_ok=True)
    path = f'{CSV_DIR}/drift_conflict_scores.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'label', 'score', 'is_mislabelled', 'accepted', 'phase'])
        w.writerows(rows)
    print(f'saved {path}')


def active_arrays(rows):
    active = [r for r in rows if r[5] == 'active']
    steps    = np.array([r[0] for r in active])
    scores   = np.array([r[2] for r in active])
    is_mis   = np.array([r[3] for r in active])
    accepted = np.array([r[4] for r in active])
    return steps, scores, is_mis, accepted


def noise_recovery(scores, is_mis, frac=0.20):
    k = max(1, int(len(scores) * frac))
    bottom_k = is_mis[np.argsort(scores)[:k]]
    return bottom_k.mean(), bottom_k.sum(), k


def plot_method(name, rows):
    steps, scores, is_mis, accepted = active_arrays(rows)

    clean_mask = is_mis == 0
    noisy_mask = is_mis == 1
    clean_s = scores[clean_mask]
    noisy_s = scores[noisy_mask]

    rec, n_noisy_detected, k = noise_recovery(scores, is_mis)
    n_noisy_accepted = accepted[noisy_mask].sum()
    n_noisy_rejected = (~accepted[noisy_mask].astype(bool)).sum()
    n_clean_accepted = accepted[clean_mask].sum()
    n_clean_rejected = (~accepted[clean_mask].astype(bool)).sum()

    final_acc = accepted.sum() / len(accepted)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f'{name}  (MNIST, 60k steps, seed=42, 10% TracIn noise, budget=50%)\n'
        f'noise rec @20% = {rec:.1%}   |   '
        f'noisy accepted = {n_noisy_accepted}/{noisy_mask.sum()} ({n_noisy_accepted/max(1,noisy_mask.sum()):.1%})   |   '
        f'active steps = {len(scores)}   |   selection rate = {final_acc:.1%}',
        fontsize=13, fontweight='bold'
    )
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35)

    # 1. Score distribution histogram
    ax1 = fig.add_subplot(gs[0, 0])
    lo, hi = min(scores.min(), -0.01), scores.max()
    bins = np.linspace(lo, hi, 55)
    ax1.hist(clean_s, bins=bins, alpha=0.65, color=CLEAN_COL, label=f'clean (n={clean_mask.sum()})')
    ax1.hist(noisy_s, bins=bins, alpha=0.65, color=NOISY_COL, label=f'noisy (n={noisy_mask.sum()})')
    thresh = np.percentile(scores, 20)
    ax1.axvline(thresh, color='black', ls='--', lw=1.2, label=f'20th pct = {thresh:.3f}')
    ax1.set_xlabel('score'); ax1.set_ylabel('count')
    ax1.set_title('Score Distribution')
    ax1.legend(fontsize=8)

    # 2. Ranked score plot
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_idx = np.argsort(scores)
    ranks = np.arange(len(scores))
    sorted_mis = is_mis[sorted_idx]
    sorted_sc  = scores[sorted_idx]
    clean_r = ranks[sorted_mis == 0]
    noisy_r = ranks[sorted_mis == 1]
    ax2.scatter(clean_r, sorted_sc[sorted_mis == 0], s=2, c=CLEAN_COL, alpha=0.3, label='clean', rasterized=True)
    ax2.scatter(noisy_r, sorted_sc[sorted_mis == 1], s=8, c=NOISY_COL, alpha=0.7, label='noisy', rasterized=True)
    ax2.axvline(k, color='black', ls='--', lw=1.2, label=f'reject boundary (bottom {k})')
    ax2.set_xlabel('rank (ascending score)'); ax2.set_ylabel('score')
    ax2.set_title('Ranked Score: noisy vs clean')
    ax2.legend(fontsize=8, markerscale=3)

    # 3. Accept/reject breakdown
    ax3 = fig.add_subplot(gs[0, 2])
    categories = ['clean\naccepted', 'clean\nrejected', 'noisy\naccepted', 'noisy\nrejected']
    counts     = [n_clean_accepted, n_clean_rejected, n_noisy_accepted, n_noisy_rejected]
    colors     = [CLEAN_COL, CLEAN_COL, NOISY_COL, NOISY_COL]
    alphas     = [ACCEPT_ALPHA, REJECT_ALPHA, ACCEPT_ALPHA, REJECT_ALPHA]
    bars = ax3.bar(categories, counts, color=colors)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    for bar, count in zip(bars, counts):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                  str(count), ha='center', va='bottom', fontsize=9)
    ax3.set_ylabel('count')
    ax3.set_title('Accept / Reject Breakdown')
    ax3.set_ylim(0, max(counts) * 1.15)

    # 4. Score over time
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.scatter(steps[clean_mask], scores[clean_mask], s=2, c=CLEAN_COL, alpha=0.15, label='clean', rasterized=True)
    ax4.scatter(steps[noisy_mask], scores[noisy_mask], s=6, c=NOISY_COL, alpha=0.5, label='noisy', rasterized=True)
    win = 500
    step_sort = np.argsort(steps)
    c_steps  = steps[step_sort][is_mis[step_sort] == 0]
    c_scores = scores[step_sort][is_mis[step_sort] == 0]
    if len(c_steps) > win:
        roll = np.convolve(c_scores, np.ones(win)/win, mode='valid')
        ax4.plot(c_steps[:len(roll)], roll, color='navy', lw=1.5, label='clean roll mean')
    ax4.axhline(thresh, color='black', ls='--', lw=0.8, label='20th pct')
    ax4.set_xlabel('training step'); ax4.set_ylabel('score')
    ax4.set_title('Score Over Training (active phase)')
    ax4.legend(fontsize=8, markerscale=3)

    # 5. Noisy sample percentile CDF
    ax5 = fig.add_subplot(gs[1, 2])
    sorted_all = np.sort(scores)
    noisy_pctiles = np.array([np.searchsorted(sorted_all, s) / len(scores) for s in noisy_s])
    cdf_x = np.sort(noisy_pctiles)
    cdf_y = np.arange(1, len(cdf_x) + 1) / len(cdf_x)
    ax5.plot(cdf_x, cdf_y, color=NOISY_COL, lw=2)
    ax5.axvline(0.20, color='black', ls='--', lw=1.2, label='20th pct boundary')
    ax5.fill_betweenx([0, 1], 0, 0.20, alpha=0.08, color='black')
    frac_below_20 = (noisy_pctiles <= 0.20).mean()
    ax5.text(0.10, 0.5, f'{frac_below_20:.1%}\nin reject\nzone',
              ha='center', va='center', fontsize=10, color='black',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax5.set_xlabel('percentile in full score distribution')
    ax5.set_ylabel('CDF of noisy samples')
    ax5.set_title('Noisy Sample Percentile CDF\n(left = low score = detected)')
    ax5.legend(fontsize=8)
    ax5.set_xlim(0, 1); ax5.set_ylim(0, 1)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(FIG_DIR, exist_ok=True)
    out = f'{FIG_DIR}/{name}.png'
    fig.savefig(out, dpi=130, bbox_inches='tight')
    print(f'saved {out}')
    plt.close(fig)

    print(f'\nrec@20% = {rec:.1%}  |  noisy_accepted = {n_noisy_accepted}/{noisy_mask.sum()}  |  '
          f'clean_mean={clean_s.mean():+.4f}  noisy_mean={noisy_s.mean():+.4f}  |  selection_rate={final_acc:.1%}')


def main():
    print(f'Running drift_conflict inspect: {N_STEPS} steps, warmup={WARMUP}, seed={SEED}, noise={NOISE:.0%}')
    rows = run()
    write_csv(rows)
    plot_method('drift_conflict_mnist', rows)


if __name__ == '__main__':
    main()
