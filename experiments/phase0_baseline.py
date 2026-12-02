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
    p0   = yaml.safe_load(open('configs/phase0_baseline.yaml'))
    # shallow merge: p0 values override base
    cfg  = {**base, **{k: v for k, v in p0.items() if k != 'defaults'}}
    return cfg


def run_one(noise_rate, device, train_dataset, test_loader, cfg, use_wandb):
    tag     = 'clean' if noise_rate == 0.0 else f'noisy_{int(noise_rate*100)}pct'
    out_dir = f'results/phase0_baseline/{tag}'
    seed    = cfg['training']['seed']

    print(f"\n{'='*55}")
    print(f"  Phase 0 | run: {tag} | noise: {noise_rate:.0%} | device: {device}")
    print(f"{'='*55}")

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

    run_cfg = {**cfg, 'run_name': tag, 'noise_rate': noise_rate}
    runner  = EvalRunner(
        test_loader=test_loader, device=device, out_dir=out_dir,
        eval_every=cfg['eval']['log_every'], use_wandb=use_wandb,
        run_name=f'phase0_{tag}', config=run_cfg,
    )

    # Phase 0: accept everything, score = 1.0
    scorer    = lambda gi, out, y, loss_val, step: 1.0
    accept_fn = lambda score, step: True

    data = stream(train_dataset, noise_injector=injector, shuffle_seed=seed)
    stream_train(model, data, optimizer, criterion, device, scorer, accept_fn, runner)

    metrics = runner.finalize(model)
    print(f"\n  → final test acc : {metrics['final_test_acc']*100:.2f}%")
    print(f"  → selection rate : {metrics['selection_rate']:.1%}")
    print(f"  → train time     : {metrics['train_time_sec']:.1f}s")
    print(f"  → results saved  : {out_dir}/")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wandb', action='store_true', help='enable wandb logging')
    args = parser.parse_args()

    cfg    = load_config()
    device = get_device()
    print(f"device: {device}")

    train_dataset, test_loader = get_mnist(data_dir=cfg['data_dir'])
    print(f"train: {len(train_dataset)} samples | test: {len(test_loader.dataset)} samples")

    results = {}
    for noise_rate in [0.0, 0.10]:
        results[noise_rate] = run_one(
            noise_rate, device, train_dataset, test_loader, cfg, use_wandb=args.wandb
        )

    # comparison table
    clean = results[0.0]
    noisy = results[0.10]
    deg   = (clean['final_test_acc'] - noisy['final_test_acc']) * 100
    print(f"\n{'='*55}")
    print(f"  Phase 0 Summary")
    print(f"{'='*55}")
    print(f"  Clean ceiling  : {clean['final_test_acc']*100:.2f}%  ({clean['train_time_sec']:.0f}s)")
    print(f"  Noisy baseline : {noisy['final_test_acc']*100:.2f}%  ({noisy['train_time_sec']:.0f}s)")
    print(f"  Degradation    : -{deg:.2f}% from 10% mislabelled labels")
    print(f"\n  Fix for Phase 1: filtering must recover >{noisy['final_test_acc']*100:.1f}% accuracy")
    print(f"  Target ceiling : {clean['final_test_acc']*100:.2f}%")
    print(f"{'='*55}")


if __name__ == '__main__':
    main()
