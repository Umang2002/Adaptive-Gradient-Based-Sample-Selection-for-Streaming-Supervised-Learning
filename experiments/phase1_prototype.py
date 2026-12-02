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
from src.methods.combined_score import combined_score
from src.reference.average_grads import RunningMeanRef
from src.threshold.budget import ReservoirBudget

WARMUP = 1000   # accept-all warmup to seed reference before filtering starts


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
    p1   = yaml.safe_load(open('configs/phase1_prototype.yaml'))
    return {**base, **{k: v for k, v in p1.items() if k != 'defaults'}}


def run_one(noise_rate, budget, device, train_dataset, test_loader, cfg, use_wandb):
    noise_tag = 'clean' if noise_rate == 0.0 else f'noisy_{int(noise_rate*100)}pct'
    tag       = f'{noise_tag}_budget{int(budget*100)}'
    out_dir   = f'results/phase1_prototype/{tag}'
    seed      = cfg['training']['seed']

    print(f"\n{'='*60}")
    print(f"  Phase 1 | {tag} | warmup={WARMUP} | device: {device}")
    print(f"{'='*60}")

    set_seed(seed)
    model     = CNN(num_classes=cfg['model']['num_classes'], norm=cfg['model']['norm']).to(device)
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=cfg['training']['lr'],
                                momentum=cfg['training']['momentum'])
    criterion = nn.CrossEntropyLoss()

    injector = NoiseInjector(
        rate=noise_rate, model=model, dataset=train_dataset,
        device=device, num_classes=cfg['model']['num_classes'], seed=seed,
    ) if noise_rate > 0 else None

    if injector:
        print(f"  noise injector: {injector.n_noisy} samples mislabelled")

    ref       = RunningMeanRef(dim=model.fc.weight.numel())
    budget_fn = ReservoirBudget(budget=budget)

    def scorer(gi, out, y, loss_val, step):
        # warmup: grad norm only (ref not yet stable)
        if step < WARMUP or not ref.ready:
            return gi.norm().item()
        return combined_score(gi, ref.direction)

    def accept_fn(score, step):
        # decision uses stats from prior samples, then update
        accept = (step < WARMUP) or budget_fn.should_accept(score)
        budget_fn.update(score)
        return accept

    run_cfg = {**cfg, 'run_name': tag, 'noise_rate': noise_rate,
               'budget': budget, 'warmup': WARMUP}
    runner  = EvalRunner(
        test_loader=test_loader, device=device, out_dir=out_dir,
        eval_every=cfg['eval']['log_every'], use_wandb=use_wandb,
        run_name=f'phase1_{tag}', config=run_cfg,
    )

    data = stream(train_dataset, noise_injector=injector, shuffle_seed=seed)
    stream_train(
        model, data, optimizer, criterion, device,
        scorer, accept_fn, runner,
        extract_grad=last_layer_grad,
        on_accept=ref.update,
    )

    metrics = runner.finalize(model)
    print(f"  -> final test acc : {metrics['final_test_acc']*100:.2f}%")
    print(f"  -> selection rate : {metrics['selection_rate']:.1%}")
    print(f"  -> noise recovery : {metrics['noise_recovery_at_top_20pct']:.1%}")
    print(f"  -> train time     : {metrics['train_time_sec']:.1f}s")
    print(f"  -> results saved  : {out_dir}/")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wandb', action='store_true')
    args = parser.parse_args()

    cfg    = load_config()
    device = get_device()
    print(f"device: {device}")

    train_dataset, test_loader = get_mnist(data_dir=cfg['data_dir'])
    print(f"train: {len(train_dataset)} | test: {len(test_loader.dataset)}")

    # Phase 0 reference numbers (from PHASE0.md Run 2)
    P0_CLEAN = 98.20
    P0_NOISY = 96.39

    # Primary: noisy 10% at 3 budgets — separates "less data" effect from "filtering" effect
    results = {}
    for budget in [0.50, 0.70, 0.90]:
        results[budget] = run_one(
            noise_rate=0.10, budget=budget,
            device=device, train_dataset=train_dataset,
            test_loader=test_loader, cfg=cfg, use_wandb=args.wandb,
        )

    # Sanity: clean data at 50% budget — filtering on clean data should stay near P0_CLEAN
    results['clean_50'] = run_one(
        noise_rate=0.0, budget=0.50,
        device=device, train_dataset=train_dataset,
        test_loader=test_loader, cfg=cfg, use_wandb=args.wandb,
    )

    print(f"\n{'='*60}")
    print(f"  Phase 1 Summary")
    print(f"  Phase 0 reference: clean={P0_CLEAN}%  noisy(no filter)={P0_NOISY}%")
    print(f"{'='*60}")
    print(f"  {'Run':<30} {'Acc':>8} {'Sel%':>7} {'NoiseRec':>9} {'Time':>7}")
    print(f"  {'-'*63}")
    for budget in [0.50, 0.70, 0.90]:
        m = results[budget]
        label = f'noisy_10pct budget={int(budget*100)}%'
        print(f"  {label:<30} {m['final_test_acc']*100:>7.2f}%"
              f" {m['selection_rate']:>6.1%}"
              f" {m['noise_recovery_at_top_20pct']:>8.1%}"
              f" {m['train_time_sec']:>6.0f}s")
    m = results['clean_50']
    print(f"  {'clean budget=50% (sanity)':<30} {m['final_test_acc']*100:>7.2f}%"
          f" {m['selection_rate']:>6.1%}"
          f"       N/A"
          f" {m['train_time_sec']:>6.0f}s")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
