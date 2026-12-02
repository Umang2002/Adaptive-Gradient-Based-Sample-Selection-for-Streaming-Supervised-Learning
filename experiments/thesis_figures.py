import sys, os, json, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, 'results')
OUT = os.path.join(ROOT, 'thesis', 'figures')
os.makedirs(OUT, exist_ok=True)

# palette — dataviz skill reference palette, categorical slots in fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = \
    '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948'
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
GOOD, CRITICAL = '#0ca30c', '#d03b3b'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.axisbelow': True, 'font.size': 10,
})


def savefig(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=220, bbox_inches='tight')
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def load(path):
    return json.load(open(os.path.join(RESULTS, path)))


# recovery_at_top_k is PRECISION inside the inspected bucket. At 10% noise with
# k=20% the bucket holds 0.2N samples and 0.1N are corrupted, so recall = 2*prec
# and precision cannot exceed 0.5. Every figure reports recall, matching TracIn.
def rec(prec):
    return 2.0 * prec


CHANCE_RECALL = 20.0  # an uninformative ranking catches k=20% of the corruption


def bar_group(ax, labels, series, colors, ylabel, fmt='{:.1f}'):
    # series: list of (name, means, stds)
    n = len(series)
    x = np.arange(len(labels))
    w = 0.8 / n
    for i, (name, means, stds) in enumerate(series):
        xi = x - 0.4 + w * (i + 0.5)
        bars = ax.bar(xi, means, width=w * 0.9, yerr=stds, color=colors[i], label=name,
                       capsize=3, error_kw={'elinewidth': 1, 'ecolor': INK2})
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (max(means) * 0.02),
                    fmt.format(m), ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis='x', visible=False)


# ---------------------------------------------------------------------------
# Fig 1 — reference-direction regime split (Phase 5 / SCAFFOLD, headline finding)
# ---------------------------------------------------------------------------
def fig1():
    d = load('phase5_reference/multiseed_gate/multiseed_gate_results.json')
    raw, summ = d['raw'], d['summary']
    datasets = [('mnist', 'MNIST'), ('cifar10', 'CIFAR-10')]
    methods = [('drift_conflict', 'drift_conflict', BLUE), ('corrected_magnitude', 'corrected_magnitude', ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for ax, (dkey, dname) in zip(axes, datasets):
        for i, (mkey, mname, color) in enumerate(methods):
            vals = [rec(r['rec20'] * 100) for r in raw[dkey][mkey]]
            ax.bar(i, np.mean(vals), width=0.55, color=color,
                   yerr=np.std(vals), capsize=4, error_kw={'elinewidth': 1, 'ecolor': INK2})
            ax.text(i, np.mean(vals) + np.std(vals) + 3.5, f'{np.mean(vals):.1f}%',
                    ha='center', fontsize=9)
            for v in vals:  # show the three seeds, so "no overlap" is visible not asserted
                ax.plot(i, v, marker='_', ms=14, color=INK, mew=1.4, zorder=4)
        ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1.1)
        ax.set_xticks([0, 1]); ax.set_xticklabels([m[1] for m in methods], fontsize=9)
        ax.set_ylim(0, 112)
        p = summ[dkey]['p_value']
        win = methods[0][1] if np.mean([r['rec20'] for r in raw[dkey]['drift_conflict']]) > \
            np.mean([r['rec20'] for r in raw[dkey]['corrected_magnitude']]) else methods[1][1]
        ax.set_title(f'{dname}: {win} wins,  $p$ = {p:.4f}', fontsize=10)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Mislabelled recall @ top 20% (%)')
    axes[0].text(0.5, CHANCE_RECALL + 2.5, 'chance (20%)', fontsize=7.5, color=MUTED, ha='center')
    fig.tight_layout()
    savefig(fig, 'fig1_reference_direction_regime_split')


# ---------------------------------------------------------------------------
# Fig 2 — similarity-metric robustness check (Phase 6, null result)
# ---------------------------------------------------------------------------
def fig2():
    d = load('phase6_similarity/multiseed_gate_results.json')
    raw, summ = d['raw'], d['summary']
    datasets = [('mnist', 'MNIST'), ('cifar10', 'CIFAR-10')]
    methods = [('cosine', 'cosine\n(incumbent)', BLUE), ('neg_euclidean', 'neg_euclidean', AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for ax, (dkey, dname) in zip(axes, datasets):
        for i, (mkey, mname, color) in enumerate(methods):
            vals = [rec(r['rec20'] * 100) for r in raw[dkey][mkey]]
            ax.bar(i, np.mean(vals), width=0.55, color=color,
                   yerr=np.std(vals), capsize=4, error_kw={'elinewidth': 1, 'ecolor': INK2})
            ax.text(i, np.mean(vals) + np.std(vals) + 3.5, f'{np.mean(vals):.1f}%',
                    ha='center', fontsize=9)
            for v in vals:  # per-seed spread overlaps, which is the whole result
                ax.plot(i, v, marker='_', ms=14, color=INK, mew=1.4, zorder=4)
        ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1.1)
        ax.set_xticks([0, 1]); ax.set_xticklabels([m[1] for m in methods], fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_title(f'{dname}: $p$ = {summ[dkey]["p_value"]:.2f}, not significant', fontsize=10)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Mislabelled recall @ top 20% (%)')
    axes[0].text(0.5, CHANCE_RECALL + 2.5, 'chance (20%)', fontsize=7.5, color=MUTED, ha='center')
    fig.tight_layout()
    savefig(fig, 'fig2_similarity_metric_robustness')


# ---------------------------------------------------------------------------
# Fig 3a — threshold strategy, stage-1 screen (fixed collapse + beta sweep)
# ---------------------------------------------------------------------------
def fig3a():
    # stage-1 screen values, seed 42 only — sourced from results/phase7_threshold/PHASE7.md
    strategies = ['fixed', 'budget', 'adaptive\n(beta=0)', 'adaptive\n(beta=0.5)*', 'adaptive\n(beta=1)']
    mnist_acc = [73.66, 93.29, 96.48, 90.72, 44.20]
    mnist_sel = [0.3, 49.1, 82.0, 36.6, 29.1]
    cifar_acc = [10.01, 46.32, 45.93, 45.50, 30.39]
    cifar_sel = [0.4, 47.9, 61.6, 41.0, 19.4]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(strategies))
    w = 0.35

    ax = axes[0]
    ax.bar(x - w / 2, mnist_acc, width=w, color=BLUE, label='MNIST')
    ax.bar(x + w / 2, cifar_acc, width=w, color=ORANGE, label='CIFAR-10')
    ax.axhline(10, color=MUTED, ls=':', lw=1)
    ax.set_ylim(0, 118)
    ax.text(-0.42, 12.0, 'chance (10%)', fontsize=7.5, color=MUTED, ha='left')
    ax.set_xticks(x); ax.set_xticklabels(strategies, fontsize=8)
    ax.set_ylabel('Final test accuracy (%)')
    ax.set_title('(a) Accuracy by threshold strategy', fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc='upper right')

    ax = axes[1]
    ax.bar(x - w / 2, mnist_sel, width=w, color=BLUE, label='MNIST')
    ax.bar(x + w / 2, cifar_sel, width=w, color=ORANGE, label='CIFAR-10')
    ax.set_ylim(0, 98)
    ax.set_xticks(x); ax.set_xticklabels(strategies, fontsize=8)
    ax.set_ylabel('Selection rate (%)')
    ax.set_title('(b) Selection rate by threshold strategy', fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc='upper right')

    # the frozen threshold's two bars are near zero; print the values rather than
    # running an arrow across the other groups
    for dx, v in [(-w / 2, mnist_sel[0]), (w / 2, cifar_sel[0])]:
        ax.text(dx, 2.5, f'{v:.1f}%', ha='center', fontsize=7.5, color=CRITICAL)

    fig.tight_layout()
    savefig(fig, 'fig3a_threshold_stage1_screen')


# ---------------------------------------------------------------------------
# Fig 3b — adaptive threshold's selection-rate instability (Phase 7 stage 2, MNIST)
# ---------------------------------------------------------------------------
def fig3b():
    d = load('phase7_threshold/multiseed_gate_results.json')
    raw = d['raw']['mnist']
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.set_xlim(-0.5, 2.3)
    ax.set_ylim(4, 56)
    for i, (mkey, color) in enumerate([('budget', BLUE), ('adaptive', ORANGE)]):
        seeds = sorted(raw[mkey], key=lambda r: r['sel'])
        sels = [r['sel'] * 100 for r in seeds]
        xs = np.full(len(sels), float(i))
        ax.scatter(xs, sels, s=70, color=color, zorder=3, edgecolor='white', linewidth=0.6)
        # stack text labels on an even ladder around the cluster mean, not around each
        # point's own y — tight clusters (budget: 48.9-49.4) would otherwise push a
        # label past the axis into the title
        mean_s = np.mean(sels)
        n = len(sels)
        for k, (s_, sd) in enumerate(zip(sels, [r['seed'] for r in seeds])):
            ty = mean_s + (k - (n - 1) / 2) * 3.2
            ax.annotate(f'seed {sd}: {s_:.1f}%', xy=(i, s_), xytext=(i + 0.55, ty),
                        fontsize=8, color=INK2, va='center',
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
        ax.plot([i - 0.17, i + 0.17], [mean_s] * 2, color=color, lw=2.4, zorder=2)
        ax.text(i - 0.20, mean_s, 'mean', fontsize=7.5, color=color, ha='right', va='center')
        spread = max(sels) / min(sels)
        accs = [r['acc'] * 100 for r in raw[mkey]]
        ax.text(i, 2.0, f'rate spread {spread:.1f}$\\times$\naccuracy {min(accs):.1f}–{max(accs):.1f}%',
                fontsize=8, color=INK2, ha='center', va='bottom')
    ax.set_ylim(0, 56)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['budget', 'adaptive\n(beta=0.5)'])
    ax.set_ylabel('Selection rate (%)')
    ax.grid(axis='x', visible=False)
    savefig(fig, 'fig3b_adaptive_selection_rate_instability')


# ---------------------------------------------------------------------------
# Fig 4 — Phase 4 scoring-metric tradeoff frontier (motivates Phase 5)
# ---------------------------------------------------------------------------
def fig4():
    entries = [
        ('grad_norm', 'grad_norm', False),
        ('loss_accept', 'loss_accept', False),
        ('loss_reject', 'loss_reject', False),
        ('el2n_reject', 'el2n_reject', False),
        ('combined\n(rescaled)', 'combined', True),
        ('combined\n(raw formula)', 'combined_warmup2000', True),
        ('alignment\n(rescaled)', 'alignment', True),
        ('alignment\n(raw formula)', 'alignment_warmup2000', True),
    ]
    # label anchors in data coords, chosen so no leader line crosses another and no
    # text overlaps the legend; points sit in two tight clusters
    # loss_reject and el2n_reject differ by 0.02 recall points and plot on top of one
    # another, so they share one label rather than crossing two leader lines
    label_xy = {
        'grad_norm':            (74, 14),
        'loss_accept':          (74, 5),
        'combined':             (88, 26),
        'el2n_reject':          None,
        'loss_reject':          (74, 88),
        'alignment':            (39, 76),
        'alignment_warmup2000': (39, 64),
        'combined_warmup2000':  (58, 88),
    }
    label_txt = {'loss_reject': 'loss_reject and el2n_reject\n(overlapping)'}
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.set_xlim(30, 104)
    ax.set_ylim(-4, 108)
    ax.axhspan(80, 108, xmin=(90 - 30) / 74., color=GOOD, alpha=0.06, zorder=0)
    ax.text(97, 84, 'both objectives\n(empty)', fontsize=8, color=GOOD, ha='center', va='bottom')
    for label, subdir, ref_based in entries:
        m = load(f'phase4_scoring/{subdir}/metrics.json')
        acc = m['final_test_acc'] * 100
        r = rec(m['noise_recovery_at_top_20pct'] * 100)
        color = VIOLET if ref_based else BLUE
        ax.scatter(acc, r, s=90, color=color, zorder=3, edgecolor='white', linewidth=0.6)
        if label_xy[subdir] is None:
            continue
        tx, ty = label_xy[subdir]
        ax.annotate(label_txt.get(subdir, label), xy=(acc, r), xytext=(tx, ty), fontsize=8, color=INK,
                    ha='center', va='center',
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8, shrinkA=2, shrinkB=6))

    noisy_floor = load('phase0_baseline/noisy_10pct/metrics.json')['final_test_acc'] * 100
    ax.axvline(noisy_floor, color=MUTED, ls=':', lw=1)
    ax.text(noisy_floor - 0.8, 44, f'no-filter accuracy ({noisy_floor:.1f}%)', fontsize=7.5,
            color=MUTED, rotation=90, va='center', ha='right')
    ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1)
    ax.text(31, CHANCE_RECALL + 2, 'chance recall (20%)', fontsize=7.5, color=MUTED)

    handles = [mpatches.Patch(color=BLUE, label='reference-free metric'),
               mpatches.Patch(color=VIOLET, label='reference-based metric')]
    ax.legend(handles=handles, fontsize=8.5, frameon=False, loc='center left', bbox_to_anchor=(0.02, 0.42))
    ax.set_xlabel('Final test accuracy (%)')
    ax.set_ylabel('Mislabelled recall @ top 20% (%)')
    savefig(fig, 'fig4_scoring_metric_tradeoff')


# ---------------------------------------------------------------------------
# Fig 5 — Phase 9 benchmark synthesis (data efficiency / noise filtering / speed)
# ---------------------------------------------------------------------------
def fig5():
    rows = json.load(open(os.path.join(RESULTS, 'phase9_evaluate', 'all_results.json')))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # (a) data efficiency
    ax = axes[0]
    for ds, color, marker in [('mnist', BLUE, 'o'), ('cifar10', ORANGE, '^')]:
        pts = [r for r in rows if r['dataset'] == ds and r['phase'] not in ('phase0',)]
        ax.scatter([r['selection_rate'] * 100 for r in pts], [r['final_test_acc'] * 100 for r in pts],
                   c=color, marker=marker, alpha=0.55, s=28, label=ds.upper() if ds == 'mnist' else 'CIFAR-10')
    mnist_floor = [r for r in rows if r['dataset'] == 'mnist' and r['method'] == 'noisy_10pct'][0]['final_test_acc'] * 100
    ax.axhline(mnist_floor, color=BLUE, ls='--', lw=1, alpha=0.8)
    ax.text(2, mnist_floor + 1.5, f'MNIST no-filter ({mnist_floor:.1f}%)', fontsize=7.5, color=BLUE)
    ax.axvline(50, color=MUTED, ls=':', lw=1.2)
    ax.set_ylim(top=112)
    ax.text(50, 101, 'GraNd 50% target', fontsize=7.5, color=MUTED, ha='center', va='bottom')
    for ds, color, m in [('mnist', BLUE, 'o'), ('cifar10', ORANGE, '^')]:  # mark the winner
        w = [r for r in rows if r['dataset'] == ds and r['run_id'].endswith(
            'scaffold_driftconflict_warmup200' if ds == 'mnist' else 'cifar_corrmag_warmup200')]
        if w:
            ax.scatter(w[0]['selection_rate'] * 100, w[0]['final_test_acc'] * 100, s=130,
                       facecolor='none', edgecolor=color, linewidth=1.8, zorder=5)
    ax.set_xlabel('Selection rate (%)'); ax.set_ylabel('Final test accuracy (%)')
    ax.set_title('(a) Data efficiency: all 83 runs, winners circled', fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc='lower right')

    # (b) noise filtering vs TracIn targets, winning pipelines only.
    # recovery_at_top_k is PRECISION in the bottom-k; TracIn's 93/80 are RECALL.
    # At 10% noise, k=20%: recall = 2 x prec@20% (precision ceiling 50%).
    ax = axes[1]
    winners = [('MNIST\ndrift_conflict+budget', 48.63, 93, BLUE),
               ('CIFAR-10\ncorrected_mag+budget', 15.04, 80, ORANGE)]
    xs = np.arange(len(winners))
    for i, (name, prec, target, color) in enumerate(winners):
        recall = rec(prec)
        ax.bar(i, recall, width=0.5, color=color)
        ax.plot([i - 0.32, i + 0.32], [target, target], color=CRITICAL, lw=2)
        # MNIST clears the line numerically but on differently-injected noise, see 7.7
        over = recall >= target
        verdict = '(see Sec. 7.8)' if over else 'missed'
        ax.text(i, recall + 2.5, f'{recall:.1f}%\n{verdict}', ha='center', fontsize=8.5,
                color=INK2 if over else CRITICAL)
        ax.text(i + 0.36, target, f'TracIn target {target}%', color=CRITICAL, fontsize=7.5,
                ha='left', va='center')
    ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1)
    ax.text(-0.42, CHANCE_RECALL + 2, 'chance (20%)', fontsize=7.5, color=MUTED)
    ax.set_xticks(xs); ax.set_xticklabels([w[0] for w in winners], fontsize=8)
    ax.set_ylabel('Mislabelled recall @ top 20% (%)')
    ax.set_ylim(0, 112)
    ax.grid(axis='x', visible=False)
    ax.set_title('(b) Noise filtering vs TracIn target', fontsize=10.5)

    # (c) wall-clock: data efficiency != speedup (MNIST only — no CIFAR full-data baseline exists)
    ax = axes[2]
    mnist_base = [r for r in rows if r['dataset'] == 'mnist' and r['method'] == 'noisy_10pct'][0]['train_time_sec']
    mnist_win = [r for r in rows if r['dataset'] == 'mnist' and r['run_id'].endswith('scaffold_driftconflict_warmup200')][0]['train_time_sec']
    ax.bar(['full-data\n(no filter)', 'filtered\nwinning pipeline'], [mnist_base, mnist_win],
           width=0.55, color=[MUTED, BLUE])
    for i, v in enumerate([mnist_base, mnist_win]):
        ax.text(i, v + 4, f'{v:.0f} s', ha='center', fontsize=9)
    # the target band GRAD-MATCH reports, on the same axis: 2-3x faster than full data
    ax.axhspan(mnist_base / 3, mnist_base / 2, color=GOOD, alpha=0.12)
    ax.text(0.5, mnist_base / 2 + 6, 'GRAD-MATCH target band (2–3$\\times$ faster)', fontsize=7.5,
            color=GOOD, ha='center', va='bottom')
    ax.set_ylabel('Wall-clock train time (s)')
    ax.set_ylim(0, 245)
    ax.grid(axis='x', visible=False)
    ratio = mnist_win / mnist_base
    ax.set_title(f'(c) Wall clock, MNIST: {ratio:.2f}$\\times$ slower, not faster', fontsize=10.5)

    fig.tight_layout()
    savefig(fig, 'fig5_benchmark_synthesis')


# ---------------------------------------------------------------------------
# Fig 6 — SCAFFOLD mechanism: why 3 of 6 variants invert clean/noisy scores
# ---------------------------------------------------------------------------
def fig6():
    d = load('phase5_reference/legacy_notebook_json/scaffold_score_analysis.json')
    order = ['scaffold_driftconflict', 'scaffold_corrmag', 'scaffold_optionII',
             'scaffold_ema', 'scaffold_rowk_corrected', 'scaffold_round']
    nice = {'scaffold_driftconflict': 'drift_conflict', 'scaffold_corrmag': 'corrected_magnitude',
            'scaffold_optionII': 'option_II', 'scaffold_ema': 'ema',
            'scaffold_rowk_corrected': 'rowk_corrected', 'scaffold_round': 'round'}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) score separation gap, in pooled-std units — positive = correctly
    # ordered (clean scores above noisy), negative = inverted
    ax = axes[0]
    gaps, colors, labels = [], [], []
    for k in order:
        v = d[k]
        sigma = (v['clean_score_std'] + v['noisy_score_std']) / 2
        gap = (v['clean_score_mean'] - v['noisy_score_mean']) / sigma
        gaps.append(gap)
        colors.append(GOOD if gap > 0 else CRITICAL)
        labels.append(nice[k])
    y = np.arange(len(order))
    ax.barh(y, gaps, color=colors)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(-1.7, 3.6)
    for yi, g in zip(y, gaps):
        ax.text(g + (0.12 if g > 0 else -0.12), yi, f'{g:+.2f}', va='center',
                ha='left' if g > 0 else 'right', fontsize=8.5)
    ax.set_xlabel('Score separation gap (clean − noisy, pooled-σ units)')
    ax.set_title('(a) Does the score order clean above corrupted?', fontsize=10.5)
    ax.text(1.8, -0.95, 'correction inside the score', fontsize=8.5, color=GOOD, ha='center')
    ax.text(-0.85, -0.95, 'training update only', fontsize=8.5, color=CRITICAL, ha='center')
    ax.grid(axis='y', visible=False)
    ax.invert_yaxis()
    ax.set_ylim(5.6, -1.3)

    # (b) consequence: accept rate by group — inverted methods actively
    # prefer noise (rowk/round accept 75-88% of noisy samples)
    ax = axes[1]
    w = 0.35
    clean_r = [d[k]['clean_accept_rate'] * 100 for k in order]
    noisy_r = [d[k]['noisy_accept_rate'] * 100 for k in order]
    ax.barh(y - w / 2, clean_r, height=w, color=BLUE, label='clean samples accepted')
    ax.barh(y + w / 2, noisy_r, height=w, color=RED, label='corrupted samples accepted')
    for yi, (cv, nv) in enumerate(zip(clean_r, noisy_r)):
        ax.text(cv + 1.5, yi - w / 2, f'{cv:.0f}', va='center', fontsize=7.5, color=INK2)
        ax.text(nv + 1.5, yi + w / 2, f'{nv:.0f}', va='center', fontsize=7.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 104)
    ax.set_xlabel('Accept rate within group (%)')
    ax.set_title('(b) Which samples the rule actually trains on', fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.30), ncol=2)
    ax.grid(axis='y', visible=False)
    ax.invert_yaxis()

    fig.tight_layout()
    savefig(fig, 'fig6_scaffold_score_mechanism')


# ---------------------------------------------------------------------------
# Fig 7 — per-sample decomposition: magnitude vs direction (real 600-sample replay)
# ---------------------------------------------------------------------------
def auroc(x, m, high_is_positive=True):
    # rank-based AUROC, no scipy dependency
    o = np.argsort(x)
    r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    n1, n0 = m.sum(), (~m).sum()
    a = (r[m].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return a if high_is_positive else 1 - a


def fig7():
    # the random200 group is an unbiased mid-stream draw. The clean_top / noisy_bottom
    # groups are selected BY the score under test, so they cannot be used to argue that
    # the score works — that is circular. Only the unbiased draw is plotted.
    rows = list(csv.DictReader(open(os.path.join(
        ROOT, 'notebooks', 'phase5_reference', 'drift_conflict', 'mnist_baseline_score_detail.csv'))))
    pts = [r for r in rows if r['group'] == 'random200']
    gn = np.array([float(r['gi_norm']) for r in pts])
    sim = np.array([float(r['similarity']) for r in pts])
    mis = np.array([int(r['is_mislabelled']) for r in pts]).astype(bool)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={'width_ratios': [1.35, 1]})

    ax = axes[0]
    ax.scatter(gn[~mis], sim[~mis], s=26, color=BLUE, alpha=0.6, edgecolor='none',
               label=f'clean (n={(~mis).sum()})')
    ax.scatter(gn[mis], sim[mis], s=42, color=RED, alpha=0.85, edgecolor='white', linewidth=0.5,
               label=f'mislabelled (n={mis.sum()})')
    ax.axhline(0, color=MUTED, lw=0.9, ls=':')
    ax.set_xlabel('Gradient magnitude $\\|g_i\\|$   (the GraNd term)')
    ax.set_ylabel('$\\cos(g_i - c[k],\\; c_{global} - c[k])$   (the direction term)')
    ax.set_title(f'(a) Unbiased mid-stream draw: both axes carry signal\n'
                 f'AUROC magnitude {auroc(gn, mis):.3f}, direction {auroc(-sim, mis):.3f}',
                 fontsize=10.5)
    ax.legend(fontsize=8.5, frameon=True, facecolor=SURFACE, edgecolor='none', loc='center right')

    # (b) the sign is what separates the two rules, not the presence of signal:
    # a large gradient marks a corrupted sample, so a rule that PREFERS large
    # gradients trains on it. Both numbers are recall in the inspected bottom 20%.
    ax = axes[1]
    gnorm = load('phase4_scoring/grad_norm/metrics.json')
    drift = load('phase5_reference/scaffold_mnist/scaffold_driftconflict_warmup200/metrics.json')
    bars = [('grad_norm\n(GraNd: prefers large $\\|g_i\\|$)', rec(gnorm['noise_recovery_at_top_20pct'] * 100), MUTED),
            ('drift_conflict\n(penalises negative alignment)', rec(drift['noise_recovery_at_top_20pct'] * 100), BLUE)]
    for i, (name, v, color) in enumerate(bars):
        ax.bar(i, v, width=0.5, color=color)
        ax.text(i, v + 2.5, f'{v:.1f}%', ha='center', fontsize=9.5)
    ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1)
    ax.text(-0.44, CHANCE_RECALL + 2, 'chance (20%)', fontsize=7.5, color=MUTED)
    ax.set_xticks([0, 1]); ax.set_xticklabels([b[0] for b in bars], fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Mislabelled recall @ top 20% (%)')
    ax.grid(axis='x', visible=False)
    ax.set_title('(b) Same stream, opposite ranking:\nmagnitude alone sends corrupted samples to the top',
                 fontsize=10.5)

    fig.tight_layout()
    savefig(fig, 'fig7_score_decomposition_scatter')


# ---------------------------------------------------------------------------
# Fig 8 — learning curves: convergence dynamics over the stream
# ---------------------------------------------------------------------------
def fig8():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    runs = [('phase0_baseline/clean', 'full data, clean', MUTED, '--'),
            ('phase0_baseline/noisy_10pct', 'full data, 10% noise, no filter', RED, '--'),
            ('phase5_reference/scaffold_mnist/scaffold_driftconflict_warmup200',
             'filtered (drift_conflict + budget)', BLUE, '-')]
    for path, label, color, ls in runs:
        c = load(f'{path}/metrics.json')['test_acc_curve']
        ax.plot([p[0] for p in c], [p[1] * 100 for p in c], color=color, ls=ls, lw=1.8, label=label)
    ax.set_xlabel('Training step'); ax.set_ylabel('Test accuracy (%)')
    ax.set_title('(a) MNIST', fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc='lower right')

    # (b) the two CIFAR rules are interchangeable on accuracy — smoothed so the
    # eval-every-1000-steps jitter at batch size 1 does not hide that
    ax = axes[1]
    runs = [('phase5_reference/scaffold_cifar/cifar_driftconflict_warmup200',
             'drift_conflict', ORANGE),
            ('phase5_reference/scaffold_cifar/cifar_corrmag_warmup200',
             'corrected_magnitude', VIOLET)]
    for path, label, color in runs:
        c = load(f'{path}/metrics.json')['test_acc_curve']
        xs = np.array([p[0] for p in c]); ys = np.array([p[1] * 100 for p in c])
        k = 5
        sm = np.convolve(ys, np.ones(k) / k, mode='valid')
        ax.plot(xs, ys, color=color, lw=0.8, alpha=0.25)
        ax.plot(xs[k - 1:], sm, color=color, lw=2.0, label=label)
        ax.scatter(xs[-1], ys[-1], s=45, color=color, zorder=4)
    ax.set_xlabel('Training step'); ax.set_ylabel('Test accuracy (%)')
    ax.set_title('(b) CIFAR-10 accuracy: the two rules are level', fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc='lower right')

    # (c) where the CIFAR split actually lives: detection, not accuracy
    ax = axes[2]
    gate = load('phase5_reference/multiseed_gate/multiseed_gate_results.json')['raw']['cifar10']
    for i, (mkey, label, color) in enumerate([('drift_conflict', 'drift_conflict', ORANGE),
                                              ('corrected_magnitude', 'corrected_magnitude', VIOLET)]):
        vals = [rec(r['rec20'] * 100) for r in gate[mkey]]
        ax.bar(i, np.mean(vals), width=0.5, color=color, yerr=np.std(vals), capsize=4,
               error_kw={'elinewidth': 1, 'ecolor': INK2})
        ax.text(i, np.mean(vals) + 1.6, f'{np.mean(vals):.1f}%', ha='center', fontsize=9)
    ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1)
    ax.text(1.46, CHANCE_RECALL - 1.6, 'chance (20%)', fontsize=7.5, color=MUTED, ha='right')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['drift_conflict', 'corrected_magnitude'], fontsize=8.5)
    ax.set_ylabel('Mislabelled recall @ top 20% (%)')
    ax.set_ylim(0, 36)
    ax.grid(axis='x', visible=False)
    ax.set_title('(c) CIFAR-10 detection: the split is here\n(3 seeds, $p$ = 0.0111)', fontsize=10.5)

    fig.tight_layout()
    savefig(fig, 'fig8_learning_curves')


# ---------------------------------------------------------------------------
# Fig 9 — per-sample decision loop (Chapter 6 setup; fills the fig:stream-loop
# placeholder in 04_implementation.tex). Mirrors src/streaming/loop.py.
# ---------------------------------------------------------------------------
def box(ax, xy, w, h, text, fc, ec, fs=8.5, tc=INK):
    ax.add_patch(mpatches.FancyBboxPatch(xy, w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                         fc=fc, ec=ec, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha='center', va='center', fontsize=fs, color=tc)


def arrow(ax, p0, p1, color=INK2, style='-|>', rad=0.0, lw=1.2, ls='-'):
    ax.annotate('', xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls,
                                connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))


def elbow(ax, pts, color=INK2, lw=1.3, ls='-'):
    # right-angle polyline, arrowhead on the final segment
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle='round', zorder=1)
    ax.annotate('', xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=1))


def fig9():
    fig, ax = plt.subplots(figsize=(11, 3.77))
    ax.set_xlim(0, 14); ax.set_ylim(0.1, 4.9); ax.axis('off'); ax.grid(False)
    ax.set_aspect('equal')  # data units are inches, so rounded corners stay square

    w, h, yc = 1.80, 0.95, 3.35
    xs = [0.15, 2.27, 4.39, 6.51]
    labels = ['sample $(x_i,y_i)$\narrives', 'forward + backward\n(every sample)',
              'last-layer gradient\n$g_i$', 'score\n$\\|g_i\\|\\cdot\\mathrm{sim}(g_i,r)$']
    fills = ['#eef3fb', '#eef3fb', '#eef3fb', '#f2effa']
    edges = [BLUE, BLUE, BLUE, VIOLET]
    for x, t, fc, ec in zip(xs, labels, fills, edges):
        box(ax, (x, yc - h / 2), w, h, t, fc, ec, fs=9)
    for i in range(3):
        arrow(ax, (xs[i] + w, yc), (xs[i + 1], yc))

    dx, hw, hh = 9.60, 0.90, 0.62
    arrow(ax, (xs[3] + w, yc), (dx - hw, yc))
    ax.add_patch(mpatches.Polygon([(dx, yc + hh), (dx + hw, yc), (dx, yc - hh), (dx - hw, yc)],
                                  closed=True, fc='#fdf4ec', ec=ORANGE, lw=1.3))
    ax.text(dx, yc, '$s_i > \\tau_i$ ?', ha='center', va='center', fontsize=9)

    box(ax, (11.00, 3.65), 2.00, 0.80, 'ACCEPT\noptimiser step', '#eaf6ee', GOOD, fs=9)
    box(ax, (11.00, 2.15), 2.00, 0.80, 'REJECT\ndiscard sample', '#fbeded', CRITICAL, fs=9)
    elbow(ax, [(dx, yc + hh), (dx, 4.05), (11.00, 4.05)], color=GOOD)
    elbow(ax, [(dx, yc - hh), (dx, 2.55), (11.00, 2.55)], color=CRITICAL)
    ax.text(dx + 0.55, 4.13, 'yes', fontsize=8, color=GOOD, va='bottom', ha='left')
    ax.text(dx + 0.55, 2.47, 'no', fontsize=8, color=CRITICAL, va='top', ha='left')

    # reference moves only on accept: right margin down, then back along the bottom lane
    box(ax, (4.39, 0.45), 4.60, 0.90, 'update reference   $r \\leftarrow \\mathrm{update}(r, g_i)$',
        '#eaf6ee', GOOD, fs=9)
    elbow(ax, [(13.00, 4.05), (13.55, 4.05), (13.55, 0.90), (8.99, 0.90)], color=GOOD)
    elbow(ax, [(7.41, 1.35), (7.41, yc - h / 2)], color=GOOD, ls='--')
    ax.text(7.58, 2.10, 'scores the\nnext sample', fontsize=8, color=GOOD, va='center')

    savefig(fig, 'fig9_pipeline_diagram')


# ---------------------------------------------------------------------------
# Fig 10 — adversarial label noise, real relabelled samples (TracIn protocol)
# ---------------------------------------------------------------------------
def fig10():
    import torch
    from src.datasets.mnist import get_mnist
    from src.datasets.cifar10 import get_cifar10
    from src.models.cnn import CNN, CifarCNN3
    from src.streaming.noise_injector import NoiseInjector

    CIFAR_CLASSES = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    data_dir = os.path.join(ROOT, 'data')
    fig, axes = plt.subplots(2, 6, figsize=(10, 3.9))

    for row, (name, loader, Model, mean, std, classes) in enumerate([
            ('MNIST', get_mnist, CNN, (0.1307,), (0.3081,), [str(i) for i in range(10)]),
            ('CIFAR-10', get_cifar10, CifarCNN3, (0.4914, 0.4822, 0.4465),
             (0.2470, 0.2435, 0.2616), CIFAR_CLASSES)]):
        torch.manual_seed(42)
        train, _ = loader(data_dir=data_dir)
        model = Model()
        inj = NoiseInjector(0.10, model, train, 'cpu', num_classes=10, seed=42)
        picks = list(inj._map.items())[:6]
        for col, (idx, y_new) in enumerate(picks):
            x, y_true = train[idx]
            img = x * torch.tensor(std).view(-1, 1, 1) + torch.tensor(mean).view(-1, 1, 1)
            img = img.clamp(0, 1).permute(1, 2, 0).numpy()
            ax = axes[row, col]
            ax.imshow(img.squeeze(), cmap='gray' if img.shape[2] == 1 else None)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f'{classes[y_true]} $\\rightarrow$ {classes[y_new]}', fontsize=8.5,
                         color=CRITICAL, pad=3)
        axes[row, 0].set_ylabel(name, fontsize=10)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.32)
    savefig(fig, 'fig10_noise_injection')


# ---------------------------------------------------------------------------
# Fig 11 — the two architectures, with the scored last-layer slice marked
# ---------------------------------------------------------------------------
def fig11():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    nets = [
        ('MNIST: CNN, 2 conv', [
            ('input\n$1\\times28\\times28$', '#f3f2ee', MUTED),
            ('conv $5\\times5$, 16\n+ ReLU + pool $\\rightarrow 12$', '#eef3fb', BLUE),
            ('conv $5\\times5$, 32\n+ ReLU + pool $\\rightarrow 4$', '#eef3fb', BLUE),
            ('flatten\n$32\\!\\times\\!4\\!\\times\\!4 = 512$', '#f3f2ee', MUTED),
            ('fc $512 \\rightarrow 10$', '#f2effa', VIOLET)], '5,120'),
        ('CIFAR-10 / CIFAR-100: CifarCNN3', [
            ('input\n$3\\times32\\times32$', '#f3f2ee', MUTED),
            ('conv $3\\times3$, 32\n+ ReLU + pool $\\rightarrow 16$', '#fdf4ec', ORANGE),
            ('conv $3\\times3$, 64\n+ ReLU + pool $\\rightarrow 8$', '#fdf4ec', ORANGE),
            ('conv $3\\times3$, 128\n+ ReLU + pool $\\rightarrow 4$', '#fdf4ec', ORANGE),
            ('flatten\n$128\\!\\times\\!4\\!\\times\\!4 = 2048$', '#f3f2ee', MUTED),
            ('fc $2048 \\rightarrow C$', '#f2effa', VIOLET)], '20,480 / 204,800'),
    ]
    for ax, (title, layers, gdim) in zip(axes, nets):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off'); ax.grid(False)
        n = len(layers)
        h = 0.80 / n
        for i, (txt, fc, ec) in enumerate(layers):
            yy = 0.86 - (i + 1) * h
            box(ax, (0.10, yy + 0.012), 0.56, h - 0.024, txt, fc, ec, fs=8)
            if i < n - 1:
                arrow(ax, (0.38, yy + 0.012), (0.38, yy - 0.012 + 0.002))
        # mark the scored slice
        y_fc = 0.86 - n * h
        ax.annotate(f'$g_i$ = grad of this weight\nonly, {gdim} dims',
                    xy=(0.66, y_fc + h / 2), xytext=(0.70, y_fc + h / 2 + 0.20),
                    fontsize=8, color=VIOLET, ha='left',
                    arrowprops=dict(arrowstyle='-|>', color=VIOLET, lw=1.2,
                                    connectionstyle='arc3,rad=-0.3'))
        ax.set_title(title, fontsize=10.5)
        ax.text(0.5, 0.02, 'no normalisation layers (batch size 1)', ha='center',
                fontsize=8, color=INK2, style='italic')
    fig.tight_layout()
    savefig(fig, 'fig11_architecture')


# ---------------------------------------------------------------------------
# Fig 12 — experimental coverage: what was run, at how many seeds, what was not
# ---------------------------------------------------------------------------
def fig12():
    rows = json.load(open(os.path.join(RESULTS, 'phase9_evaluate', 'all_results.json')))
    phases = [('phase0', 'P0 baseline'), ('phase1', 'P1 prototype'), ('phase4', 'P4 scoring'),
              ('phase5', 'P5 reference'), ('phase6', 'P6 similarity'), ('phase7', 'P7 threshold')]
    dsets = [('mnist', 'MNIST\n(CNN)'), ('cifar10', 'CIFAR-10\n(CifarCNN3)'),
             ('cifar100', 'CIFAR-100\n(CifarCNN3)'), ('resnet', 'CIFAR-10\n(ResNet-18)')]

    # 0 = not run, 1 = single seed, 2 = multi-seed gate
    grid = np.zeros((len(dsets), len(phases)))
    for di, (dk, _) in enumerate(dsets):
        for pi, (pk, _) in enumerate(phases):
            n = {r['seed'] for r in rows if r['dataset'] == dk and r['phase'] == pk}
            grid[di, pi] = 0 if not n else (2 if len(n) >= 3 else 1)
    # neither the CIFAR-100 transplant nor the ResNet breadth check is in the phase9
    # aggregate; both are standalone single-seed runs under results/
    grid[2, 3] = 1
    grid[3, 0] = 1   # results/resnet_breadth/resnet18_no_filter_seed42
    grid[3, 3] = 1   # driftconflict / corrmag / grad_norm, seed 42

    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    cmap = {0: '#f3f2ee', 1: '#cfe0f5', 2: BLUE}
    for i in range(len(dsets)):
        for j in range(len(phases)):
            v = grid[i, j]
            ax.add_patch(mpatches.Rectangle((j, len(dsets) - 1 - i), 1, 1, fc=cmap[v],
                                            ec=SURFACE, lw=2.5))
            lbl = {0: 'not run', 1: '1 seed', 2: '3-seed gate'}[v]
            ax.text(j + 0.5, len(dsets) - 0.5 - i, lbl, ha='center', va='center',
                    fontsize=8, color='white' if v == 2 else INK2)
    ax.set_xlim(0, len(phases)); ax.set_ylim(0, len(dsets))
    ax.set_xticks(np.arange(len(phases)) + 0.5)
    ax.set_xticklabels([p[1] for p in phases], fontsize=9)
    ax.set_yticks(np.arange(len(dsets)) + 0.5)
    ax.set_yticklabels([d[1] for d in reversed(dsets)], fontsize=9)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('Three seeds is the bar a result must clear before it enters a comparison.\n'
                 'Never run at any seed: pretrained initialisation, LayerNorm, 20% and 30% noise.',
                 fontsize=9.5)
    fig.tight_layout()
    savefig(fig, 'fig12_coverage_matrix')


# ---------------------------------------------------------------------------
# Fig 13 — detection quality collapses monotonically with model competence
# ---------------------------------------------------------------------------
def fig13():
    c100 = json.load(open(os.path.join(RESULTS, 'cifar100_breadth', 'metrics.json')))
    # prec@20% / ceiling(=0.5 at 10% noise) — the "fraction of attainable ranking" axis
    pts = [
        ('MNIST',     93.29, rec(48.63), None,                     BLUE),
        ('CIFAR-10',  45.78, rec(15.04), None,                     ORANGE),
        ('CIFAR-100', c100['corrmag']['acc'] * 100,
                      c100['corrmag']['recall@20%'] * 100, c100['corrmag']['auroc'], VIOLET),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    ax = axes[0]
    # three points, one of them single-seed and confounded: plot them as points, not
    # as a fitted trend line that would assert more than three points can carry
    for name, acc, ofceil, _, c in pts:
        ax.scatter(acc, ofceil, s=110, color=c, zorder=3)
        ax.annotate(f'{name}\n{ofceil:.1f}% recall', (acc, ofceil), textcoords='offset points',
                    xytext=(10, -4), fontsize=8.5, color=INK)
    ax.axhline(CHANCE_RECALL, color=MUTED, ls=':', lw=1)
    ax.text(12, CHANCE_RECALL + 2.5, 'chance (20%)', fontsize=7.5, color=MUTED)
    ax.set_xlabel('Model accuracy on the task (%)')
    ax.set_ylabel('Mislabelled recall @ top 20% (%)')
    ax.set_xlim(0, 118); ax.set_ylim(0, 118)
    ax.set_title('(a) Detection falls with model competence', fontsize=10.5)

    # (b) full ROC curves from the 50,000 per-sample CIFAR-100 scores, so "inverted"
    # is shown as a curve below the diagonal rather than asserted by a single number
    ax = axes[1]
    d = np.load(os.path.join(RESULTS, 'cifar100_breadth', 'per_sample.npz'))
    for key, label, color in [('grad_norm', 'grad_norm', MUTED),
                              ('driftconflict', 'drift_conflict', ORANGE),
                              ('corrmag', 'corrected_magnitude', VIOLET)]:
        s = d[key + '_scores']; m = d[key + '_is_mis'].astype(bool)
        o = np.argsort(s)                      # low score first = inspected first
        tp = np.cumsum(m[o]) / m.sum()
        fp = np.cumsum(~m[o]) / (~m).sum()
        a = auroc(-s, m)
        ax.plot(fp, tp, color=color, lw=1.9, label=f'{label}  (AUROC {a:.3f})')
    ax.plot([0, 1], [0, 1], color=INK2, ls='--', lw=1.1)
    ax.text(0.55, 0.50, 'chance', fontsize=8, color=INK2, rotation=32, ha='center', va='top')
    ax.set_xlabel('False-positive rate (clean samples inspected)')
    ax.set_ylabel('True-positive rate (corrupted samples caught)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8.5, frameon=False, loc='lower right')
    ax.set_title('(b) CIFAR-100: both corrected rules fall below chance', fontsize=10.5)

    fig.tight_layout()
    savefig(fig, 'fig13_competence_precondition')


if __name__ == '__main__':
    fig1(); fig2(); fig3a(); fig3b(); fig4(); fig5(); fig6(); fig7(); fig8()
    fig9(); fig10(); fig11(); fig12(); fig13()
    print('all figures ->', OUT)
