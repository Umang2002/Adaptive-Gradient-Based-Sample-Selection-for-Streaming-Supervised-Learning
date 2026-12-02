import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

OUT  = 'results/resnet_breadth'
RUNS = ['no_filter', 'corrmag', 'driftconflict', 'grad_norm']
SEGS = [(0, 10000, '0–10k'), (10000, 25000, '10–25k'), (25000, 50000, '25–50k')]

fig, ax = plt.subplots(1, 3, figsize=(15, 4))

for n in RUNS:
    m = json.load(open(f'{OUT}/resnet18_{n}_seed42/metrics.json'))
    c = np.array(m['test_acc_curve'])
    ax[0].plot(c[:, 0], c[:, 1] * 100, label=n, lw=1.4)
ax[0].axhline(45.78, ls='--', c='k', lw=1, label='CNN3 corrmag (Phase 9)')
ax[0].set(xlabel='samples seen', ylabel='test acc (%)', title='ResNet-18 (GN) CIFAR-10, bs=1 single pass')
ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)

# prec@20% vs the chance floor (= noise rate) and the 50% ceiling
prec  = [json.load(open(f'{OUT}/resnet18_{n}_seed42/metrics.json'))['noise_recovery_at_top_20pct'] * 100
         for n in RUNS[1:]]
cnn3  = [15.04, 11.2, None]   # Phase 9 CIFAR CNN3 bars; grad_norm not run there
x = np.arange(3)
ax[1].bar(x - .2, prec, .4, label='ResNet-18')
ax[1].bar(x + .2, [c if c else 0 for c in cnn3], .4, label='CNN3 (Phase 9)')
ax[1].axhline(10, ls='--', c='r', lw=1, label='chance (=noise rate)')
ax[1].axhline(50, ls=':', c='g', lw=1, label='ceiling')
ax[1].set_xticks(x); ax[1].set_xticklabels(RUNS[1:], fontsize=8)
ax[1].set(ylabel='prec@20% (%)', title='Mislabelled detection', ylim=(0, 55))
ax[1].legend(fontsize=7); ax[1].grid(alpha=.3, axis='y')

for n in RUNS[1:]:
    d = np.load(f'{OUT}/resnet18_{n}_seed42/per_sample.npz')
    s, mis = d['scores'], d['is_mislabelled'].astype(bool)
    ax[2].plot(range(3), [roc_auc_score(mis[a:b], -s[a:b]) for a, b, _ in SEGS], marker='o', label=n)
ax[2].axhline(.5, ls='--', c='r', lw=1, label='chance')
ax[2].set_xticks(range(3)); ax[2].set_xticklabels([t for _, _, t in SEGS])
ax[2].set(xlabel='stream segment', ylabel='AUROC', title='Ranking quality vs model competence')
ax[2].legend(fontsize=7); ax[2].grid(alpha=.3)

plt.tight_layout()
plt.savefig(f'{OUT}/fig_resnet18_cifar10.png', dpi=150)
print(f'wrote {OUT}/fig_resnet18_cifar10.png')
