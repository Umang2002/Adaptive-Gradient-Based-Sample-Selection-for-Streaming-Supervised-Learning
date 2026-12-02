import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, importlib.util
import torch
import torch.nn as nn

from src.models.cnn import CNN
from src.datasets.mnist import get_mnist
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.streaming.loop import stream_train
from src.eval.runner import EvalRunner
from src.methods.gradient import last_layer_grad
from src.threshold.fixed import FixedThreshold
from src.threshold.adaptive import AdaptiveThreshold
from src.threshold.budget import ReservoirBudget

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('phase5_mnist', os.path.join(HERE, 'phase5_reference.py'))
phase5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase5)

set_seed    = phase5.set_seed
get_device  = phase5.get_device
load_config = phase5.load_config

BUDGET = 0.50
K_BUF  = 2000
NOISE  = 0.10
WARMUP = 200  # carrier from Phase 5/6, unchanged


# carrier scorer fixed (scaffold_driftconflict, MNIST winner) — only threshold strategy varies
def run_one(name, threshold_factory, device, train_dataset, test_loader, cfg, use_wandb):
    out_dir = f'results/phase7_threshold/mnist/{name}_warmup{WARMUP}'
    seed    = cfg['training']['seed']

    print(f"\n{'='*62}")
    print(f"  Phase 7 | threshold: {name} | warmup={WARMUP}")
    print(f"{'='*62}")

    set_seed(seed)
    model     = CNN(num_classes=cfg['model']['num_classes'],
                    norm=cfg['model']['norm']).to(device)
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=cfg['training']['lr'],
                                momentum=cfg['training']['momentum'])
    criterion = nn.CrossEntropyLoss()

    injector = NoiseInjector(
        rate=NOISE, model=model, dataset=train_dataset,
        device=device, num_classes=cfg['model']['num_classes'], seed=seed,
    )
    print(f"  noise injector: {injector.n_noisy} mislabelled")

    ref, pre_step_fn, on_accept_fn, make_scorer = phase5.make_scaffold_driftconflict(
        model, optimizer, test_loader, device)
    scorer = make_scorer(WARMUP)

    thr = threshold_factory()

    def accept_fn(score, step):
        accept = (step < WARMUP) or thr.should_accept(score)
        thr.update(score)
        return accept

    runner = EvalRunner(
        test_loader=test_loader, device=device, out_dir=out_dir,
        eval_every=cfg['eval']['log_every'], use_wandb=use_wandb,
        run_name=f'phase7_{name}',
        config={**cfg, 'threshold': name, 'warmup': WARMUP, 'noise_rate': NOISE},
    )

    data = stream(train_dataset, noise_injector=injector, shuffle_seed=seed)
    stream_train(
        model, data, optimizer, criterion, device,
        scorer, accept_fn, runner,
        extract_grad=last_layer_grad,
        pre_step_fn=pre_step_fn,
        on_accept=on_accept_fn,
    )

    metrics = runner.finalize(model)
    print(f"  -> final test acc : {metrics['final_test_acc']*100:.2f}%")
    print(f"  -> selection rate : {metrics['selection_rate']:.1%}")
    print(f"  -> noise recovery : {metrics['noise_recovery_at_top_20pct']:.1%}")
    print(f"  -> train time     : {metrics['train_time_sec']:.1f}s")
    return metrics


THRESHOLD_STRATEGIES = [
    ('fixed',         lambda: FixedThreshold(budget=BUDGET, warmup=WARMUP)),
    ('budget',        lambda: ReservoirBudget(budget=BUDGET, K=K_BUF)),
    ('adaptive_b0',   lambda: AdaptiveThreshold(beta=0.0, K=K_BUF)),
    ('adaptive_b0.5', lambda: AdaptiveThreshold(beta=0.5, K=K_BUF)),
    ('adaptive_b1',   lambda: AdaptiveThreshold(beta=1.0, K=K_BUF)),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--strategy', default='all',
                        help='run single strategy by name, or "all"')
    args = parser.parse_args()

    cfg    = load_config()
    device = get_device()
    print(f"device: {device}")

    train_dataset, test_loader = get_mnist(data_dir=cfg['data_dir'])
    print(f"train: {len(train_dataset)} | test: {len(test_loader.dataset)}")
    print(f"noise={NOISE:.0%} | budget={BUDGET:.0%} | warmup={WARMUP}")

    to_run = THRESHOLD_STRATEGIES if args.strategy == 'all' else \
             [(n, f) for n, f in THRESHOLD_STRATEGIES if n == args.strategy]

    results = {}
    for name, factory in to_run:
        results[name] = run_one(name, factory, device, train_dataset, test_loader, cfg, args.wandb)

    if len(results) < 2:
        return

    print(f"\n{'='*72}")
    print(f"  Phase 7 Threshold Comparison — MNIST")
    print(f"{'='*72}")
    print(f"  {'Strategy':<16} {'Acc':>8} {'Sel%':>7} {'NoiseRec@20%':>13} {'Time':>7}")
    print(f"  {'-'*55}")
    for name, _ in to_run:
        if name not in results:
            continue
        m = results[name]
        print(f"  {name:<16} {m['final_test_acc']*100:>7.2f}%"
              f" {m['selection_rate']:>6.1%}"
              f" {m['noise_recovery_at_top_20pct']:>12.1%}"
              f" {m['train_time_sec']:>6.0f}s")
    print(f"{'='*72}")


if __name__ == '__main__':
    main()
