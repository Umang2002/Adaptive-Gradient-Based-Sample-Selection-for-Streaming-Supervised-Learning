"""Run this once to generate all phase5_reference notebooks."""
import json, os

SETUP_CELLS = [
    ("markdown", [
        "## Setup\n"
    ]),
    ("code", [
        "import sys, os\n",
        "sys.path.insert(0, os.path.abspath('../../'))\n",
        "\n",
        "import random, numpy as np, torch, torch.nn as nn\n",
        "import matplotlib.pyplot as plt\n",
        "import yaml\n",
        "\n",
        "from src.models.cnn import CNN\n",
        "from src.datasets.mnist import get_mnist\n",
        "from src.streaming.noise_injector import NoiseInjector\n",
        "from src.streaming.data_stream import stream\n",
        "from src.methods.gradient import last_layer_grad\n",
        "from src.similarity.cosine import cosine_sim\n",
        "from src.threshold.budget import ReservoirBudget\n",
    ]),
    ("code", [
        "# ── constants ──────────────────────────────────────────────\n",
        "WARMUP  = 2000\n",
        "BUDGET  = 0.50\n",
        "K_BUF   = 2000\n",
        "NOISE   = 0.10\n",
        "N_STEPS = 10000   # change to 60000 for full run\n",
        "SEED    = 42\n",
        "\n",
        "def set_seed(s):\n",
        "    random.seed(s); np.random.seed(s); torch.manual_seed(s)\n",
        "\n",
        "def get_device():\n",
        "    if torch.cuda.is_available(): return torch.device('cuda')\n",
        "    if torch.backends.mps.is_available(): return torch.device('mps')\n",
        "    return torch.device('cpu')\n",
        "\n",
        "device = get_device()\n",
        "cfg    = yaml.safe_load(open('../../configs/base.yaml'))\n",
        "print('device:', device)\n",
    ]),
    ("code", [
        "# ── data + model ────────────────────────────────────────────\n",
        "set_seed(SEED)\n",
        "train_dataset, test_loader = get_mnist(data_dir=cfg['data_dir'])\n",
        "model     = CNN(num_classes=10, norm='none').to(device)\n",
        "criterion = nn.CrossEntropyLoss()\n",
        "injector  = NoiseInjector(rate=NOISE, model=model, dataset=train_dataset,\n",
        "                          device=device, num_classes=10, seed=SEED)\n",
        "print(f'train: {len(train_dataset)} | noisy: {injector.n_noisy}')\n",
    ]),
]

LOOP_CELL = ("code", [
    "# ── full reset + streaming loop ─────────────────────────────\n",
    "# Re-run THIS cell every time you change a parameter.\n",
    "# Everything resets: model weights, reference, budget window, data order.\n",
    "set_seed(SEED)\n",
    "model     = CNN(num_classes=10, norm='none').to(device)\n",
    "criterion = nn.CrossEntropyLoss()\n",
    "injector  = NoiseInjector(rate=NOISE, model=model, dataset=train_dataset,\n",
    "                          device=device, num_classes=10, seed=SEED)\n",
    "scorer, on_accept, opt_override = make_scorer(model)\n",
    "optimizer = opt_override or torch.optim.SGD(model.parameters(),\n",
    "                                             lr=cfg['training']['lr'],\n",
    "                                             momentum=cfg['training']['momentum'])\n",
    "budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)\n",
    "rows = []\n",
    "data_iter = stream(train_dataset, noise_injector=injector, shuffle_seed=SEED)\n",
    "print(f'reset | warmup={WARMUP} budget={BUDGET:.0%} noise={NOISE:.0%} steps={N_STEPS}')\n",
    "\n",
    "for step, (x, y, is_mis, idx) in enumerate(data_iter):\n",
    "    if step >= N_STEPS: break\n",
    "    x, y = x.to(device), y.to(device)\n",
    "    optimizer.zero_grad()\n",
    "    out  = model(x)\n",
    "    loss = criterion(out, y)\n",
    "    loss.backward()\n",
    "    gi    = last_layer_grad(model)\n",
    "    score = scorer(gi, out.detach(), y, loss.detach().item(), step)\n",
    "    accept = (step < WARMUP) or budget_fn.should_accept(score)\n",
    "    budget_fn.update(score)\n",
    "    if accept:\n",
    "        optimizer.step()\n",
    "        on_accept(gi, y.item())\n",
    "    phase = 'warmup' if step < WARMUP else 'active'\n",
    "    rows.append((step, y.item(), score, int(is_mis), int(accept), phase))\n",
    "\n",
    "print(f'done: {len(rows)} steps | accepted: {sum(r[4] for r in rows)}')\n",
])

TEST_ACC_CELL = ("code", [
    "# ── test accuracy on accepted samples ───────────────────────\n",
    "model.eval()\n",
    "correct = 0; total_t = 0\n",
    "with torch.no_grad():\n",
    "    for xb, yb in test_loader:\n",
    "        xb, yb = xb.to(device), yb.to(device)\n",
    "        correct += (model(xb).argmax(1) == yb).sum().item()\n",
    "        total_t += len(yb)\n",
    "test_acc_val = correct / total_t\n",
    "n_acc = sum(r[4] for r in rows)\n",
    "sel   = n_acc / len(rows)\n",
    "print(f'test acc      : {test_acc_val:.2%}')\n",
    "print(f'selection rate: {sel:.1%}  ({n_acc}/{len(rows)} accepted)')\n",
    "model.train()\n",
])

INSPECT_CELLS = [
    ("code", [
        "# ── score inspection ────────────────────────────────────────\n",
        "import numpy as np\n",
        "active = [(s, mis, acc, lbl) for _, lbl, s, mis, acc, ph in rows if ph == 'active']\n",
        "scores  = np.array([s   for s, _, _, _ in active])\n",
        "is_mis  = np.array([m   for _, m, _, _ in active])\n",
        "labels  = np.array([l   for _, _, _, l in active])\n",
        "clean_s = scores[is_mis == 0]\n",
        "noisy_s = scores[is_mis == 1]\n",
        "\n",
        "print(f'active steps  : {len(active)}')\n",
        "print(f'clean  mean={clean_s.mean():+.4f}  std={clean_s.std():.4f}  '\n",
        "      f'min={clean_s.min():+.4f}  max={clean_s.max():+.4f}')\n",
        "print(f'noisy  mean={noisy_s.mean():+.4f}  std={noisy_s.std():.4f}  '\n",
        "      f'min={noisy_s.min():+.4f}  max={noisy_s.max():+.4f}')\n",
        "\n",
        "k         = max(1, int(len(scores) * 0.20))\n",
        "sorted_i  = np.argsort(scores)\n",
        "bottom_k  = is_mis[sorted_i[:k]]\n",
        "rec_20    = bottom_k.mean()\n",
        "print(f'noise rec @20%: {rec_20:.1%}  ({bottom_k.sum()} noisy in bottom {k})')\n",
        "\n",
        "pctiles = np.array([np.searchsorted(np.sort(scores), s) / len(scores) for s in noisy_s])\n",
        "print(f'noisy percentile mean={pctiles.mean():.2f}  median={np.median(pctiles):.2f}  '\n",
        "      f'(want < 0.20)')\n",
        "\n",
        "acc_clean = np.array([acc for _, m, acc, _ in active if m == 0]).mean()\n",
        "acc_noisy = np.array([acc for _, m, acc, _ in active if m == 1]).mean()\n",
        "print(f'accept rate: clean={acc_clean:.1%}  noisy={acc_noisy:.1%}')\n",
    ]),
    ("code", [
        "# ── score distribution plot ─────────────────────────────────\n",
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n",
        "\n",
        "ax = axes[0]\n",
        "bins = np.linspace(min(scores.min(), -0.1), scores.max(), 60)\n",
        "ax.hist(clean_s, bins=bins, alpha=0.6, label=f'clean (n={len(clean_s)})', color='steelblue')\n",
        "ax.hist(noisy_s, bins=bins, alpha=0.6, label=f'noisy (n={len(noisy_s)})', color='tomato')\n",
        "ax.axvline(np.percentile(scores, 20), color='black', ls='--', label='20th pctile (reject boundary)')\n",
        "ax.set_xlabel('score'); ax.set_ylabel('count')\n",
        "ax.set_title(f'Score Distribution: clean vs noisy  |  rec@20%={rec_20:.1%}')\n",
        "ax.legend()\n",
        "\n",
        "ax = axes[1]\n",
        "step_arr = np.array([s for s, _, _, _, _, ph in rows if ph == 'active'])\n",
        "acc_arr  = np.array([a for _, _, _, _, a, ph in rows if ph == 'active'])\n",
        "win = 500\n",
        "roll_acc = np.convolve(acc_arr, np.ones(win)/win, mode='valid')\n",
        "ax.plot(step_arr[:len(roll_acc)], roll_acc, color='steelblue', label='acceptance rate (roll 500)')\n",
        "ax.axhline(BUDGET, color='black', ls='--', label=f'target budget={BUDGET:.0%}')\n",
        "ax.set_xlabel('step'); ax.set_ylabel('acceptance rate')\n",
        "ax.set_title('Rolling Acceptance Rate')\n",
        "ax.legend()\n",
        "\n",
        "plt.tight_layout()\n",
        "plt.savefig('score_distribution.png', dpi=120)\n",
        "plt.show()\n",
    ]),
    ("code", [
        "# ── per-class score breakdown ───────────────────────────────\n",
        "fig, ax = plt.subplots(figsize=(10, 4))\n",
        "for cls in range(10):\n",
        "    cls_scores = scores[(labels == cls) & (is_mis == 0)]\n",
        "    if len(cls_scores) > 0:\n",
        "        ax.boxplot(cls_scores, positions=[cls], widths=0.6,\n",
        "                   patch_artist=True,\n",
        "                   boxprops=dict(facecolor='steelblue', alpha=0.5),\n",
        "                   medianprops=dict(color='navy'))\n",
        "ax.set_xlabel('class'); ax.set_ylabel('score')\n",
        "ax.set_title('Score distribution per class (clean samples only)')\n",
        "ax.set_xticks(range(10))\n",
        "plt.tight_layout()\n",
        "plt.savefig('score_per_class.png', dpi=120)\n",
        "plt.show()\n",
    ]),
    ("code", [
        "# ── score over time ─────────────────────────────────────────\n",
        "steps_all  = np.array([s for s, _, _, _, _, ph in rows if ph == 'active'])\n",
        "scores_all = np.array([sc for _, _, sc, _, _, ph in rows if ph == 'active'])\n",
        "mis_all    = np.array([m  for _, _, _, m, _, ph in rows if ph == 'active'])\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(10, 4))\n",
        "ax.scatter(steps_all[mis_all == 0], scores_all[mis_all == 0],\n",
        "           alpha=0.05, s=2, c='steelblue', label='clean')\n",
        "ax.scatter(steps_all[mis_all == 1], scores_all[mis_all == 1],\n",
        "           alpha=0.3,  s=5, c='tomato',    label='noisy')\n",
        "ax.set_xlabel('step'); ax.set_ylabel('score')\n",
        "ax.set_title('Score vs Step (active phase)')\n",
        "ax.legend()\n",
        "plt.tight_layout()\n",
        "plt.savefig('score_over_time.png', dpi=120)\n",
        "plt.show()\n",
    ]),
]

# ── experiment infrastructure ─────────────────────────────────────────────────

EXPERIMENT_UTIL_CELL = ("code", [
    "# ── experiment helpers: full reset → run → eval ─────────────\n",
    "# Phase5: make_scorer(model) returns (scorer, on_accept, optimizer_or_None)\n",
    "def run_one(warmup=WARMUP, budget=BUDGET, noise=NOISE, n_steps=N_STEPS):\n",
    "    set_seed(SEED)\n",
    "    m    = CNN(num_classes=10, norm='none').to(device)\n",
    "    crit = nn.CrossEntropyLoss()\n",
    "    inj  = NoiseInjector(rate=noise, model=m, dataset=train_dataset,\n",
    "                         device=device, num_classes=10, seed=SEED)\n",
    "    sc, oa, opt_ov = make_scorer(m)\n",
    "    opt  = opt_ov or torch.optim.SGD(m.parameters(), lr=cfg['training']['lr'],\n",
    "                                     momentum=cfg['training']['momentum'])\n",
    "    buf  = ReservoirBudget(budget=budget, K=K_BUF)\n",
    "    rws  = []\n",
    "    for step, (x, y, is_mis, idx) in enumerate(\n",
    "            stream(train_dataset, noise_injector=inj, shuffle_seed=SEED)):\n",
    "        if step >= n_steps: break\n",
    "        x, y = x.to(device), y.to(device)\n",
    "        opt.zero_grad()\n",
    "        out  = m(x)\n",
    "        loss = crit(out, y)\n",
    "        loss.backward()\n",
    "        gi     = last_layer_grad(m)\n",
    "        score  = sc(gi, out.detach(), y, loss.detach().item(), step)\n",
    "        accept = (step < warmup) or buf.should_accept(score)\n",
    "        buf.update(score)\n",
    "        if accept:\n",
    "            opt.step()\n",
    "            oa(gi, y.item())\n",
    "        rws.append((step, y.item(), score, int(is_mis), int(accept),\n",
    "                    'warmup' if step < warmup else 'active'))\n",
    "    m.eval()\n",
    "    c = t = 0\n",
    "    with torch.no_grad():\n",
    "        for xb, yb in test_loader:\n",
    "            xb, yb = xb.to(device), yb.to(device)\n",
    "            c += (m(xb).argmax(1) == yb).sum().item(); t += len(yb)\n",
    "    ta  = c / t\n",
    "    act = [(s, mi, ac) for _, _, s, mi, ac, ph in rws if ph == 'active']\n",
    "    if act:\n",
    "        sa  = np.array([s  for s, _,  _ in act])\n",
    "        ma  = np.array([mi for _, mi, _ in act])\n",
    "        aa  = np.array([ac for _, _,  ac in act])\n",
    "        k   = max(1, int(len(sa) * 0.20))\n",
    "        rec = ma[np.argsort(sa)[:k]].mean()\n",
    "        ca  = int(aa[ma == 0].sum()); cr = int((ma == 0).sum()) - ca\n",
    "        na  = int(aa[ma == 1].sum()); nr = int((ma == 1).sum()) - na\n",
    "        sel = aa.mean()\n",
    "    else:\n",
    "        rec = sel = 0.0; ca = cr = na = nr = 0\n",
    "    return {'test_acc': ta, 'rec_20': rec, 'sel_rate': sel,\n",
    "            'ca': ca, 'cr': cr, 'na': na, 'nr': nr}\n",
    "\n",
    "\n",
    "def _plot_sweep(param_name, param_vals, results, fname):\n",
    "    n   = len(param_vals)\n",
    "    fig = plt.figure(figsize=(max(15, 5*n), 9))\n",
    "    gs  = fig.add_gridspec(2, 2*n, hspace=0.55, wspace=0.4)\n",
    "    CC  = '#4C8BB5'; NC = '#D94F3D'\n",
    "    for i, v in enumerate(param_vals):\n",
    "        r    = results[v]\n",
    "        ax   = fig.add_subplot(gs[0, 2*i:2*i+2])\n",
    "        cats = ['clean\\nacc', 'clean\\nrej', 'noisy\\nacc', 'noisy\\nrej']\n",
    "        cnts = [r['ca'], r['cr'], r['na'], r['nr']]\n",
    "        cols = [CC, CC, NC, NC]\n",
    "        alph = [0.85, 0.35, 0.85, 0.35]\n",
    "        bars = ax.bar(cats, cnts, color=cols)\n",
    "        for b, a, c in zip(bars, alph, cnts):\n",
    "            b.set_alpha(a)\n",
    "            ax.text(b.get_x()+b.get_width()/2, b.get_height()+2,\n",
    "                    str(c), ha='center', fontsize=8)\n",
    "        ax.set_title(f'{param_name}={v}\\nacc={r[\"test_acc\"]:.1%}  rec={r[\"rec_20\"]:.1%}',\n",
    "                     fontsize=9)\n",
    "        ax.set_ylim(0, max(cnts)*1.25+10)\n",
    "    labels = [str(v) for v in param_vals]\n",
    "    ax_a   = fig.add_subplot(gs[1, :n])\n",
    "    ax_a.bar(labels, [results[v]['test_acc']*100 for v in param_vals],\n",
    "             color='steelblue', alpha=0.8)\n",
    "    ax_a.axhline(98.2,  color='gray',   ls='--', lw=1, label='clean baseline 98.2%')\n",
    "    ax_a.axhline(96.39, color='orange', ls='--', lw=1, label='noisy baseline 96.39%')\n",
    "    ax_a.set_xlabel(param_name); ax_a.set_ylabel('test acc (%)')\n",
    "    ax_a.set_title(f'Test Accuracy vs {param_name}'); ax_a.legend(fontsize=8)\n",
    "    ax_a.set_ylim(0, 102)\n",
    "    for i, v in enumerate(param_vals):\n",
    "        ax_a.text(i, results[v]['test_acc']*100+0.5,\n",
    "                  f\"{results[v]['test_acc']:.1%}\", ha='center', fontsize=8)\n",
    "    ax_r   = fig.add_subplot(gs[1, n:])\n",
    "    ax_r.bar(labels, [results[v]['rec_20']*100 for v in param_vals],\n",
    "             color='tomato', alpha=0.8)\n",
    "    ax_r.axhline(20, color='gray',  ls='--', lw=1, label='random baseline 20%')\n",
    "    ax_r.axhline(80, color='black', ls='--', lw=1, label='TracIn target 80%')\n",
    "    ax_r.set_xlabel(param_name); ax_r.set_ylabel('noise rec @20% (%)')\n",
    "    ax_r.set_title(f'Noise Recovery @20% vs {param_name}'); ax_r.legend(fontsize=8)\n",
    "    ax_r.set_ylim(0, 105)\n",
    "    for i, v in enumerate(param_vals):\n",
    "        ax_r.text(i, results[v]['rec_20']*100+0.5,\n",
    "                  f\"{results[v]['rec_20']:.1%}\", ha='center', fontsize=8)\n",
    "    plt.savefig(fname, dpi=120, bbox_inches='tight')\n",
    "    plt.show()\n",
    "    print(f'saved {fname}')\n",
    "\n",
    "\n",
    "print('run_one() and _plot_sweep() ready')\n",
])

EXPERIMENT_WARMUP_CELL = ("code", [
    "# ── warmup sweep: [0, 500, 1000, 2000, 4000] ────────────────\n",
    "warmup_vals = [0, 500, 1000, 2000, 4000]\n",
    "print('Warmup sweep running...')\n",
    "warmup_res = {}\n",
    "for w in warmup_vals:\n",
    "    print(f'  warmup={w}...', end=' ', flush=True)\n",
    "    warmup_res[w] = run_one(warmup=w)\n",
    "    r = warmup_res[w]\n",
    "    print(f\"acc={r['test_acc']:.1%}  rec={r['rec_20']:.1%}  sel={r['sel_rate']:.1%}\")\n",
    "_plot_sweep('warmup', warmup_vals, warmup_res, 'sweep_warmup.png')\n",
])

EXPERIMENT_BUDGET_CELL = ("code", [
    "# ── budget sweep: [0.30, 0.50, 0.70] ────────────────────────\n",
    "budget_vals = [0.30, 0.50, 0.70]\n",
    "print('Budget sweep running...')\n",
    "budget_res = {}\n",
    "for b in budget_vals:\n",
    "    print(f'  budget={b:.0%}...', end=' ', flush=True)\n",
    "    budget_res[b] = run_one(budget=b)\n",
    "    r = budget_res[b]\n",
    "    print(f\"acc={r['test_acc']:.1%}  rec={r['rec_20']:.1%}  sel={r['sel_rate']:.1%}\")\n",
    "_plot_sweep('budget', budget_vals, budget_res, 'sweep_budget.png')\n",
])

EXPERIMENT_NOISE_CELL = ("code", [
    "# ── noise rate sweep: [0.05, 0.10, 0.20, 0.30] ─────────────\n",
    "noise_vals = [0.05, 0.10, 0.20, 0.30]\n",
    "print('Noise sweep running...')\n",
    "noise_res = {}\n",
    "for n in noise_vals:\n",
    "    print(f'  noise={n:.0%}...', end=' ', flush=True)\n",
    "    noise_res[n] = run_one(noise=n)\n",
    "    r = noise_res[n]\n",
    "    print(f\"acc={r['test_acc']:.1%}  rec={r['rec_20']:.1%}  sel={r['sel_rate']:.1%}\")\n",
    "_plot_sweep('noise', noise_vals, noise_res, 'sweep_noise.png')\n",
])

EXPERIMENT_FULLRUN_CELL = ("code", [
    "# ── full run: 10k vs 60k steps ───────────────────────────────\n",
    "print('Running 10k vs 60k comparison (60k takes ~5min)...')\n",
    "res_10k = run_one(n_steps=N_STEPS)\n",
    "print(f\"  {N_STEPS}: acc={res_10k['test_acc']:.1%}  rec={res_10k['rec_20']:.1%}\")\n",
    "res_60k = run_one(n_steps=60000)\n",
    "print(f\"  60000: acc={res_60k['test_acc']:.1%}  rec={res_60k['rec_20']:.1%}\")\n",
    "_plot_sweep('n_steps', [N_STEPS, 60000],\n",
    "            {N_STEPS: res_10k, 60000: res_60k}, 'sweep_fullrun.png')\n",
])

# ── per-reference configs ─────────────────────────────────────────────────────
# Each ref_cells defines make_scorer(model) returning (scorer, on_accept, optimizer_or_None).
# Loop cell calls make_scorer(model) every run → fresh ref + correct optimizer each time.

REFS = {
    '01_avg_grads': {
        'title': '01 — Average Gradients Reference (RunningMeanRef)',
        'description': [
            "**Reference:** Running mean of all accepted last-layer gradients.\n\n",
            "Global average — direction becomes blurred average across 10 classes.\n",
            "Phase 5 result (rescaled): **0.1% noise rec, 95.82% acc** | raw: **46.0% noise rec, 76.35% acc**\n\n",
            "Root problem: multi-class avg → cosine ≈ 0 for most samples (rescaled). Raw works but collapses acc.\n",
        ],
        'ref_cells': [("code", [
            "from src.reference.average_grads import RunningMeanRef\n",
            "\n",
            "def make_scorer(model):\n",
            "    ref = RunningMeanRef(dim=model.fc.weight.numel())\n",
            "    def scorer(gi, out, y, loss_val, step):\n",
            "        if step < WARMUP or not ref.ready: return gi.norm().item()\n",
            "        d = ref.direction\n",
            "        if d is None or d.norm().item() < 1e-8: return gi.norm().item()\n",
            "        return gi.norm().item() * cosine_sim(gi, d.to(gi.device))\n",
            "    def on_accept(gi, label): ref.update(gi)\n",
            "    return scorer, on_accept, None\n",
        ])],
    },
    '02_recent_k50': {
        'title': '02 — Recent K=50 Gradients Reference (RecentKRef)',
        'description': [
            "**Reference:** Average of last K=50 accepted gradients (sliding window).\n\n",
            "Phase 5 result (raw): **0.0% noise rec, 18.63% acc** — catastrophic collapse.\n\n",
            "Volatile reference (K=50) + raw formula → class-skewed window → systematic rejection → collapse.\n",
        ],
        'ref_cells': [("code", [
            "from src.reference.recent_grads import RecentKRef\n",
            "\n",
            "K = 50  # tweak: try K=10, K=100, K=200\n",
            "\n",
            "def make_scorer(model):\n",
            "    ref = RecentKRef(K=K)\n",
            "    def scorer(gi, out, y, loss_val, step):\n",
            "        if step < WARMUP or not ref.ready: return gi.norm().item()\n",
            "        d = ref.direction\n",
            "        if d is None or d.norm().item() < 1e-8: return gi.norm().item()\n",
            "        return gi.norm().item() * cosine_sim(gi, d.to(gi.device))\n",
            "    def on_accept(gi, label): ref.update(gi)\n",
            "    return scorer, on_accept, None\n",
        ])],
    },
    '03_adam_moment': {
        'title': '03 — Adam 1st Moment Reference (AdamMomentRef)',
        'description': [
            "**Reference:** Adam optimizer's 1st moment (EMA of gradients). Uses Adam, not SGD.\n\n",
            "Phase 5 result (raw): **3.5% noise rec, 11.35% acc** — catastrophic collapse.\n\n",
            "EMA buffer = multi-class averaging problem + exponential decay. Volatile + class-skewed.\n",
        ],
        'ref_cells': [("code", [
            "from src.reference.adam_moment import AdamMomentRef\n",
            "\n",
            "def make_scorer(model):\n",
            "    # Adam needed — make_scorer returns it so loop uses Adam not SGD\n",
            "    opt = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])\n",
            "    ref = AdamMomentRef(model, opt, layer_name='fc')\n",
            "    def scorer(gi, out, y, loss_val, step):\n",
            "        if step < WARMUP or not ref.ready: return gi.norm().item()\n",
            "        d = ref.direction\n",
            "        if d is None or d.norm().item() < 1e-8: return gi.norm().item()\n",
            "        return gi.norm().item() * cosine_sim(gi, d.to(gi.device))\n",
            "    def on_accept(gi, label): ref.update(gi)\n",
            "    return scorer, on_accept, opt   # opt returned → loop uses Adam\n",
        ])],
    },
    '04_delta_w': {
        'title': '04 — Parameter Updates Reference (ParamUpdatesRef)',
        'description': [
            "**Reference:** Running mean of Δw = w_after - w_before per accepted step.\n\n",
            "Phase 5 result (raw): **0.9% noise rec, 84.49% acc** — stable but poor detection.\n\n",
            "Δw ∝ g for SGD → similar to avg_grads. Stable (no collapse) but not discriminative enough.\n",
        ],
        'ref_cells': [("code", [
            "from src.reference.param_updates import ParamUpdatesRef\n",
            "\n",
            "def make_scorer(model):\n",
            "    ref      = ParamUpdatesRef(dim=model.fc.weight.numel())\n",
            "    w_before = [None]\n",
            "    def scorer(gi, out, y, loss_val, step):\n",
            "        w_before[0] = model.fc.weight.data.clone()\n",
            "        if step < WARMUP or not ref.ready: return gi.norm().item()\n",
            "        d = ref.direction\n",
            "        if d is None or d.norm().item() < 1e-8: return gi.norm().item()\n",
            "        return gi.norm().item() * cosine_sim(gi, d.to(gi.device))\n",
            "    def on_accept(gi, label):\n",
            "        if w_before[0] is not None:\n",
            "            delta = (model.fc.weight.data - w_before[0]).flatten().cpu()\n",
            "            ref.update(delta)\n",
            "    return scorer, on_accept, None\n",
        ])],
    },
    '05_probe_set': {
        'title': '05 — Probe Set Reference (ProbeSetRef / TracIn-inspired)',
        'description': [
            "**Reference:** Gradient of model on a fixed clean probe set (subset of test data).\n\n",
            "Phase 5 result (raw): **17.7% noise rec, 90.61% acc** — best balance of raw refs.\n\n",
            "Stable (fixed probe, no collapse) but stale over time. Still misses accuracy target (96.39%).\n",
        ],
        'ref_cells': [("code", [
            "from src.reference.probe_set import ProbeSetRef\n",
            "\n",
            "PROBE_N = 256  # tweak: try 64, 128, 512\n",
            "\n",
            "def make_scorer(model):\n",
            "    probe_x, probe_y = next(iter(test_loader))\n",
            "    px = probe_x[:PROBE_N].to(device)\n",
            "    py = probe_y[:PROBE_N].to(device)\n",
            "    ref = ProbeSetRef(model, px, py, device, layer_name='fc', refresh_every=500)\n",
            "    def scorer(gi, out, y, loss_val, step):\n",
            "        if step < WARMUP or not ref.ready: return gi.norm().item()\n",
            "        d = ref.direction\n",
            "        if d is None or d.norm().item() < 1e-8: return gi.norm().item()\n",
            "        return gi.norm().item() * cosine_sim(gi, d.to(gi.device))\n",
            "    def on_accept(gi, label): ref.update(gi)\n",
            "    return scorer, on_accept, None\n",
        ])],
    },
}

# ── notebook builder ──────────────────────────────────────────────────────────

def make_cell(ctype, source):
    cell = {"cell_type": ctype, "metadata": {}, "source": source}
    if ctype == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(ref_key, cfg):
    cells = []

    cells.append(make_cell("markdown", [
        f"# {cfg['title']}\n",
        "\n",
        *cfg['description'],
        "\n",
        "---\n",
    ]))

    for ctype, src in SETUP_CELLS:
        cells.append(make_cell(ctype, src))

    cells.append(make_cell("markdown", ["## Reference Setup\n"]))
    for ctype, src in cfg['ref_cells']:
        cells.append(make_cell(ctype, src))

    cells.append(make_cell("markdown", ["## Streaming Loop\n"]))
    cells.append(make_cell(*LOOP_CELL))

    cells.append(make_cell("markdown", ["## Test Accuracy\n"]))
    cells.append(make_cell(*TEST_ACC_CELL))

    cells.append(make_cell("markdown", ["## Score Inspection\n"]))
    for ctype, src in INSPECT_CELLS:
        cells.append(make_cell(ctype, src))

    cells.append(make_cell("markdown", [
        "## Experiments\n",
        "\n",
        "Run `run_one()` helper cell first, then any sweep cell independently.\n",
        "Each sweep resets model from scratch — results are reproducible.\n",
    ]))
    cells.append(make_cell(*EXPERIMENT_UTIL_CELL))

    cells.append(make_cell("markdown", ["### Warmup Sweep\n"]))
    cells.append(make_cell(*EXPERIMENT_WARMUP_CELL))

    cells.append(make_cell("markdown", ["### Budget Sweep\n"]))
    cells.append(make_cell(*EXPERIMENT_BUDGET_CELL))

    cells.append(make_cell("markdown", ["### Noise Rate Sweep\n"]))
    cells.append(make_cell(*EXPERIMENT_NOISE_CELL))

    cells.append(make_cell("markdown", ["### Full Run (60k steps)\n"]))
    cells.append(make_cell(*EXPERIMENT_FULLRUN_CELL))

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            }
        },
        "cells": cells
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    for ref_key, cfg in REFS.items():
        nb   = build_notebook(ref_key, cfg)
        path = os.path.join(out_dir, f"{ref_key}.ipynb")
        with open(path, 'w') as f:
            json.dump(nb, f, indent=1)
        print(f"wrote {path}")


if __name__ == '__main__':
    main()
