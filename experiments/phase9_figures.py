import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(HERE), 'results')
OUT_DIR = os.path.join(RESULTS_DIR, 'phase9_evaluate')

MNIST_FLOOR = 0.9639   # phase0 noisy_10pct, no filter
GRAND_TARGET = 0.5     # GraNd 50% data reduction
TRACIN_MNIST = 0.93
TRACIN_CIFAR = 0.80


def fig_a(rows):
    fig, ax = plt.subplots(figsize=(8, 5))
    for ds, color, marker in [('mnist', 'tab:blue', 'o'), ('cifar10', 'tab:orange', '^')]:
        pts = [r for r in rows if r['dataset'] == ds and r['phase'] not in ('phase0', 'phase1')]
        xs = [r['selection_rate'] for r in pts]
        ys = [r['final_test_acc'] * 100 for r in pts]
        ax.scatter(xs, ys, c=color, marker=marker, alpha=0.6, label=ds, s=30)

    ax.axhline(MNIST_FLOOR * 100, color='tab:blue', ls='--', lw=1, alpha=0.7,
               label=f'MNIST full-data floor ({MNIST_FLOOR*100:.1f}%)')
    ax.axvline(GRAND_TARGET, color='gray', ls=':', lw=1.2, label='GraNd 50% reduction target')

    ax.set(xlabel='Selection rate (fraction accepted)', ylabel='Final test accuracy (%)',
           title='Phase 9 — Data efficiency: accuracy vs selection rate')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_a_data_efficiency.png'), dpi=150)
    plt.close()


def fig_b():
    # best method per phase, per dataset (values sourced from PHASE{4,5,6,7}.md verdicts)
    mnist = [
        ('Phase 0\n(no filter)', 9.87),
        ('Phase 4\n(loss/el2n_reject)', 49.79),
        ('Phase 5\n(drift_conflict)', 48.63),
        ('Phase 6\n(cosine, unchanged)', 48.63),
        ('Phase 7\n(budget, incumbent)', 48.60),
    ]
    cifar = [
        ('Phase 5\n(corrected_magnitude)', 15.04),
        ('Phase 6\n(cosine carrier, unchanged)', 11.20),
        ('Phase 7\n(budget, unconfirmed carrier)', 11.20),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

    ax = axes[0]
    labels, vals = zip(*mnist)
    ax.bar(labels, vals, color='tab:blue', alpha=0.75)
    ax.axhline(TRACIN_MNIST * 100, color='red', ls='--', lw=1.2, label=f'TracIn MNIST target ({TRACIN_MNIST*100:.0f}%)')
    ax.set(ylabel='Noise recovery @ top 20% (%)', title='MNIST')
    ax.tick_params(axis='x', labelsize=7)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1]
    labels, vals = zip(*cifar)
    ax.bar(labels, vals, color='tab:orange', alpha=0.75)
    ax.axhline(TRACIN_CIFAR * 100, color='red', ls='--', lw=1.2, label=f'TracIn CIFAR target ({TRACIN_CIFAR*100:.0f}%)')
    ax.set(title='CIFAR-10')
    ax.tick_params(axis='x', labelsize=7)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Phase 9 — Noise filtering: best method per phase vs TracIn benchmark')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_b_noise_filtering.png'), dpi=150)
    plt.close()


def main():
    rows = json.load(open(os.path.join(OUT_DIR, 'all_results.json')))
    os.makedirs(OUT_DIR, exist_ok=True)
    fig_a(rows)
    fig_b()
    print(f"wrote fig_a_data_efficiency.png + fig_b_noise_filtering.png -> {OUT_DIR}")


if __name__ == '__main__':
    main()
