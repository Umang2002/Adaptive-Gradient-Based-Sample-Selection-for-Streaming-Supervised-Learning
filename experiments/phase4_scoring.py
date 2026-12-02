import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, random
import numpy as np
import torch
import torch.nn as nn
import yaml

from src.models.cnn import CNN
from src.datasets.mnist import get_mnist
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.streaming.loop import stream_train
from src.eval.runner import EvalRunner
from src.methods.gradient import last_layer_grad
from src.methods.gradient_norm import grad_norm_score
from src.methods.loss_based import loss_score
from src.methods.el2n import el2n_score
from src.methods.combined_score import combined_score, alignment_score
from src.similarity.cosine import cosine_sim
from src.reference.average_grads import RunningMeanRef
from src.threshold.budget import ReservoirBudget

WARMUP  = 2000   # default — overridden by --warmup arg
BUDGET  = 0.50
K_BUF   = 2000   # reservoir size for empirical percentile budget
NOISE   = 0.10


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_config():
    base = yaml.safe_load(open('configs/base.yaml'))
    return base


def run_metric(name, scorer_fn, device, train_dataset, test_loader, cfg, use_wandb,
               needs_ref=False):
    out_dir = f'results/phase4_scoring/{name}_warmup{WARMUP}'
    seed    = cfg['training']['seed']

    print(f"\n{'='*60}")
    print(f"  Phase 4 | metric: {name} | budget={BUDGET:.0%} | warmup={WARMUP}")
    print(f"{'='*60}")

    set_seed(seed)
    model     = CNN(num_classes=cfg['model']['num_classes'], norm=cfg['model']['norm']).to(device)
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=cfg['training']['lr'],
                                momentum=cfg['training']['momentum'])
    criterion = nn.CrossEntropyLoss()

    injector = NoiseInjector(
        rate=NOISE, model=model, dataset=train_dataset,
        device=device, num_classes=cfg['model']['num_classes'], seed=seed,
    )
    print(f"  noise injector: {injector.n_noisy} mislabelled")

    ref       = RunningMeanRef(dim=model.fc.weight.numel()) if needs_ref else None
    budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)

    def scorer(gi, out, y, loss_val, step):
        return scorer_fn(gi, out, y, loss_val, step, ref)

    def accept_fn(score, step):
        accept = (step < WARMUP) or budget_fn.should_accept(score)
        budget_fn.update(score)
        return accept

    run_cfg = {**cfg, 'metric': name, 'budget': BUDGET,
               'warmup': WARMUP, 'noise_rate': NOISE}
    runner  = EvalRunner(
        test_loader=test_loader, device=device, out_dir=out_dir,
        eval_every=cfg['eval']['log_every'], use_wandb=use_wandb,
        run_name=f'phase4_{name}', config=run_cfg,
    )

    data = stream(train_dataset, noise_injector=injector, shuffle_seed=seed)
    stream_train(
        model, data, optimizer, criterion, device,
        scorer, accept_fn, runner,
        extract_grad=last_layer_grad,
        on_accept=(ref.update if needs_ref else None),
    )

    metrics = runner.finalize(model)
    print(f"  -> final test acc : {metrics['final_test_acc']*100:.2f}%")
    print(f"  -> selection rate : {metrics['selection_rate']:.1%}")
    print(f"  -> noise recovery : {metrics['noise_recovery_at_top_20pct']:.1%}")
    print(f"  -> train time     : {metrics['train_time_sec']:.1f}s")
    return metrics


# ── scorer functions ── each matches (gi, out, y, loss_val, step, ref) ─────────

def _grad_norm(gi, out, y, loss_val, step, ref):
    return grad_norm_score(gi)

def _loss_reject(gi, out, y, loss_val, step, ref):
    # negate: low loss → high score → accepted (reject high-loss noisy samples)
    return loss_score(loss_val, reject_high=True)

def _loss_accept(gi, out, y, loss_val, step, ref):
    # high loss → high score → accepted (curriculum: accept hard samples)
    return loss_score(loss_val, reject_high=False)

def _el2n_reject(gi, out, y, loss_val, step, ref):
    # reject high EL2N (high error = noisy)
    return el2n_score(out, y, reject_high=True)

def _combined(gi, out, y, loss_val, step, ref):
    if step < WARMUP or ref is None or not ref.ready:
        return gi.norm().item()
    d = ref.direction
    if d is None or d.norm().item() < 1e-8:
        return gi.norm().item()
    # raw formula: ||g|| * cos(g, ref) — negative for noisy samples → detected
    return gi.norm().item() * cosine_sim(gi, d.to(gi.device))

def _alignment(gi, out, y, loss_val, step, ref):
    if step < WARMUP or ref is None or not ref.ready:
        return 0.0
    d = ref.direction
    if d is None or d.norm().item() < 1e-8:
        return 0.0
    # raw cosine: negative for noisy samples
    return cosine_sim(gi, d.to(gi.device))


METRICS = [
    ('grad_norm',    _grad_norm,    False),
    ('loss_reject',  _loss_reject,  False),
    ('loss_accept',  _loss_accept,  False),
    ('el2n_reject',  _el2n_reject,  False),
    ('combined',     _combined,     True),
    ('alignment',    _alignment,    True),
]


def main():
    global WARMUP
    parser = argparse.ArgumentParser()
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--metric', default=None,
                        help='run single metric by name (default: all)')
    parser.add_argument('--warmup', type=int, default=WARMUP,
                        help='warmup steps — accept all + build reference (default: 2000)')
    args   = parser.parse_args()
    WARMUP = args.warmup

    cfg    = load_config()
    device = get_device()
    print(f"device: {device}")

    train_dataset, test_loader = get_mnist(data_dir=cfg['data_dir'])
    print(f"train: {len(train_dataset)} | test: {len(test_loader.dataset)}")
    print(f"noise={NOISE:.0%} | budget={BUDGET:.0%} | warmup={WARMUP} | K={K_BUF}")

    # Phase 0 reference
    P0_CLEAN = 98.20
    P0_NOISY = 96.39

    metrics_to_run = [(n, fn, ref) for n, fn, ref in METRICS
                      if args.metric is None or n == args.metric]

    results = {}
    for name, fn, needs_ref in metrics_to_run:
        results[name] = run_metric(
            name, fn, device, train_dataset, test_loader, cfg,
            use_wandb=args.wandb, needs_ref=needs_ref,
        )

    if len(results) < 2:
        return

    print(f"\n{'='*70}")
    print(f"  Phase 4 Scoring Metric Comparison")
    print(f"  Phase 0 ref: clean={P0_CLEAN}%  noisy(no filter)={P0_NOISY}%")
    print(f"{'='*70}")
    print(f"  {'Metric':<16} {'Acc':>8} {'Sel%':>7} {'NoiseRec@20%':>13} {'Time':>7}")
    print(f"  {'-'*55}")
    for name, _, _ in METRICS:
        if name not in results:
            continue
        m = results[name]
        print(f"  {name:<16} {m['final_test_acc']*100:>7.2f}%"
              f" {m['selection_rate']:>6.1%}"
              f" {m['noise_recovery_at_top_20pct']:>12.1%}"
              f" {m['train_time_sec']:>6.0f}s")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
