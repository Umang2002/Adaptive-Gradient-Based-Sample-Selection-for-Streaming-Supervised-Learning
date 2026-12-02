"""
Read phase4_inspect CSVs → generate one figure per method + summary comparison.
Outputs to results/phase4_inspect/figures/
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

CSV_DIR = Path('results/phase4_inspect')
OUT_DIR = CSV_DIR / 'figures'
OUT_DIR.mkdir(exist_ok=True)

CLEAN_COL = '#4C8BB5'
NOISY_COL = '#D94F3D'
ACCEPT_ALPHA = 0.85
REJECT_ALPHA = 0.35


def load_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({
                'step':           int(r['step']),
                'label':          int(r['label']),
                'score':          float(r['score']),
                'is_mislabelled': int(r['is_mislabelled']),
                'accepted':       int(r['accepted']),
                'phase':          r['phase'],
            })
    return rows


def active_arrays(rows):
    active = [r for r in rows if r['phase'] == 'active']
    steps   = np.array([r['step']           for r in active])
    scores  = np.array([r['score']          for r in active])
    is_mis  = np.array([r['is_mislabelled'] for r in active])
    accepted= np.array([r['accepted']       for r in active])
    labels  = np.array([r['label']          for r in active])
    return steps, scores, is_mis, accepted, labels


def noise_recovery(scores, is_mis, frac=0.20):
    k = max(1, int(len(scores) * frac))
    bottom_k = is_mis[np.argsort(scores)[:k]]
    return bottom_k.mean(), bottom_k.sum(), k


def plot_method(name, rows, save=True):
    steps, scores, is_mis, accepted, labels = active_arrays(rows)

    clean_mask = is_mis == 0
    noisy_mask = is_mis == 1
    clean_s = scores[clean_mask]
    noisy_s = scores[noisy_mask]

    rec, n_noisy_detected, k = noise_recovery(scores, is_mis)
    n_noisy_accepted  = accepted[noisy_mask].sum()
    n_noisy_rejected  = (~accepted[noisy_mask].astype(bool)).sum()
    n_clean_accepted  = accepted[clean_mask].sum()
    n_clean_rejected  = (~accepted[clean_mask].astype(bool)).sum()

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f'{name}\n'
        f'noise rec @20% = {rec:.1%}   |   '
        f'noisy accepted = {n_noisy_accepted}/{noisy_mask.sum()} ({n_noisy_accepted/max(1,noisy_mask.sum()):.1%})   |   '
        f'active steps = {len(scores)}',
        fontsize=13, fontweight='bold'
    )
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35)

    # ── 1. Score distribution histogram ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    lo  = min(scores.min(), -0.01)
    hi  = scores.max()
    bins = np.linspace(lo, hi, 55)
    ax1.hist(clean_s, bins=bins, alpha=0.65, color=CLEAN_COL, label=f'clean (n={clean_mask.sum()})')
    ax1.hist(noisy_s, bins=bins, alpha=0.65, color=NOISY_COL, label=f'noisy (n={noisy_mask.sum()})')
    thresh = np.percentile(scores, 20)
    ax1.axvline(thresh, color='black', ls='--', lw=1.2, label=f'20th pct = {thresh:.3f}')
    ax1.set_xlabel('score'); ax1.set_ylabel('count')
    ax1.set_title('Score Distribution')
    ax1.legend(fontsize=8)

    # ── 2. Ranked score plot — every sample, sorted ascending ───────────────
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_idx = np.argsort(scores)
    ranks = np.arange(len(scores))
    sorted_mis = is_mis[sorted_idx]
    sorted_acc = accepted[sorted_idx]
    sorted_sc  = scores[sorted_idx]

    # plot clean first (background), then noisy on top
    clean_r = ranks[sorted_mis == 0]
    noisy_r = ranks[sorted_mis == 1]
    ax2.scatter(clean_r, sorted_sc[sorted_mis == 0], s=2, c=CLEAN_COL,
                alpha=0.3, label='clean', rasterized=True)
    ax2.scatter(noisy_r, sorted_sc[sorted_mis == 1], s=8, c=NOISY_COL,
                alpha=0.7, label='noisy', rasterized=True)
    ax2.axvline(k, color='black', ls='--', lw=1.2, label=f'reject boundary (bottom {k})')
    ax2.set_xlabel('rank (ascending score)'); ax2.set_ylabel('score')
    ax2.set_title('Ranked Score: noisy vs clean')
    ax2.legend(fontsize=8, markerscale=3)

    # ── 3. Accept/reject breakdown (4-bar stacked) ───────────────────────────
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
    total = len(scores)
    ax3.set_ylim(0, max(counts) * 1.15)

    # ── 4. Score over time (scatter, active phase) ───────────────────────────
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.scatter(steps[clean_mask], scores[clean_mask], s=2, c=CLEAN_COL,
                alpha=0.15, label='clean', rasterized=True)
    ax4.scatter(steps[noisy_mask], scores[noisy_mask], s=6, c=NOISY_COL,
                alpha=0.5,  label='noisy', rasterized=True)
    # rolling median of clean (window 200)
    win = 200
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

    # ── 5. Noisy sample score CDF ─────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    # for each noisy sample, what percentile does its score sit in overall distribution?
    sorted_all = np.sort(scores)
    noisy_pctiles = np.array([np.searchsorted(sorted_all, s) / len(scores) for s in noisy_s])
    cdf_x = np.sort(noisy_pctiles)
    cdf_y = np.arange(1, len(cdf_x)+1) / len(cdf_x)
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
    if save:
        out = OUT_DIR / f'{name}.png'
        fig.savefig(out, dpi=130, bbox_inches='tight')
        print(f'  saved {out}')
    plt.close(fig)
    return {'rec': rec, 'n_noisy_acc': n_noisy_accepted,
            'n_noisy': noisy_mask.sum(), 'n_active': len(scores),
            'clean_mean': clean_s.mean(), 'noisy_mean': noisy_s.mean()}


def plot_summary(all_stats):
    names  = list(all_stats.keys())
    recs   = [all_stats[n]['rec']    for n in names]
    n_acc  = [all_stats[n]['n_noisy_acc'] for n in names]
    n_tot  = [all_stats[n]['n_noisy']     for n in names]
    pct_acc= [a/max(1,t) for a, t in zip(n_acc, n_tot)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Phase 4 Scoring Methods — Summary Comparison', fontsize=13, fontweight='bold')
    colors = [NOISY_COL if r > 0.30 else ('#F5A623' if r > 0.10 else '#AAAAAA') for r in recs]

    # ── noise recovery bar ──────────────────────────────────────────────────
    ax = axes[0]
    bars = ax.barh(names, [r*100 for r in recs], color=colors)
    ax.axvline(20, color='gray', ls='--', lw=1, label='random baseline (20%)')
    ax.axvline(80, color='black', ls='--', lw=1, label='TracIn benchmark (80%)')
    for bar, r in zip(bars, recs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{r:.1%}', va='center', fontsize=9)
    ax.set_xlabel('noise recovery @top 20% (%)')
    ax.set_title('Noise Recovery @20%\n(higher = better)')
    ax.legend(fontsize=7)
    ax.set_xlim(0, 105)

    # ── % noisy samples accepted ─────────────────────────────────────────────
    ax = axes[1]
    bars = ax.barh(names, [p*100 for p in pct_acc], color=colors)
    ax.axvline(10, color='gray', ls='--', lw=1, label='target ≤ 10%')
    for bar, p, n, t in zip(bars, pct_acc, n_acc, n_tot):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{n}/{t}', va='center', fontsize=9)
    ax.set_xlabel('% mislabelled samples accepted')
    ax.set_title('Noisy Sample Acceptance Rate\n(lower = better)')
    ax.legend(fontsize=7)
    ax.set_xlim(0, 110)

    # ── clean mean vs noisy mean scatter ─────────────────────────────────────
    ax = axes[2]
    clean_means = [all_stats[n]['clean_mean'] for n in names]
    noisy_means = [all_stats[n]['noisy_mean'] for n in names]
    ax.scatter(clean_means, noisy_means, s=80, c=colors, zorder=3)
    for i, name in enumerate(names):
        ax.annotate(name, (clean_means[i], noisy_means[i]),
                    textcoords='offset points', xytext=(5, 3), fontsize=7)
    lim_lo = min(min(clean_means), min(noisy_means)) * 1.1
    lim_hi = max(max(clean_means), max(noisy_means)) * 1.1
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], 'k--', lw=0.8, label='y=x (no separation)')
    ax.set_xlabel('mean score (clean)')
    ax.set_ylabel('mean score (noisy)')
    ax.set_title('Score Means: clean vs noisy\n(want noisy BELOW diagonal)')
    ax.legend(fontsize=7)

    red_p   = mpatches.Patch(color=NOISY_COL, label='rec > 30%')
    orange_p= mpatches.Patch(color='#F5A623', label='rec 10-30%')
    gray_p  = mpatches.Patch(color='#AAAAAA', label='rec < 10%')
    fig.legend(handles=[red_p, orange_p, gray_p], loc='lower center',
               ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    out = OUT_DIR / 'summary_comparison.png'
    fig.savefig(out, dpi=130, bbox_inches='tight')
    print(f'  saved {out}')
    plt.close(fig)


def main():
    csvs = sorted(CSV_DIR.glob('*_scores.csv'))
    if not csvs:
        print(f'No CSVs found in {CSV_DIR}. Run phase4_inspect.py first.')
        return

    print(f'Found {len(csvs)} CSV files. Generating figures...\n')
    all_stats = {}
    for csv_path in csvs:
        name = csv_path.stem.replace('_scores', '')
        print(f'  [{name}]')
        rows = load_csv(csv_path)
        stats = plot_method(name, rows)
        all_stats[name] = stats
        rec = stats['rec']
        n_acc = stats['n_noisy_acc']
        n_tot = stats['n_noisy']
        print(f'    noise rec@20%={rec:.1%}  noisy accepted={n_acc}/{n_tot}  '
              f'clean_mean={stats["clean_mean"]:+.3f}  noisy_mean={stats["noisy_mean"]:+.3f}')

    print(f'\nGenerating summary comparison...')
    plot_summary(all_stats)

    print(f'\nAll figures saved to {OUT_DIR}/')
    print(f'  - One PNG per method (5-panel figure)')
    print(f'  - summary_comparison.png (cross-method overview)')


if __name__ == '__main__':
    main()
