import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, itertools, json, random
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score

from src.models.resnet import resnet18, resnet9
from src.models.cnn import CifarCNN3
from src.datasets.cifar10 import get_cifar10
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.streaming.loop import stream_train
from src.eval.runner import EvalRunner
from src.methods.gradient import last_layer_grad
from src.similarity.cosine import cosine_sim
from src.reference.scaffold import ScaffoldRef
from src.threshold.budget import ReservoirBudget

BUDGET = 0.50
K_BUF  = 2000
NOISE  = 0.10
WARMUP = 200

ARCHS = {'resnet18': resnet18, 'resnet9': resnet9,
         'cnn3': lambda num_classes, norm: CifarCNN3(num_classes=num_classes)}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ── scorers (Phase 9 CIFAR winner + comparators), same maths as phase5_reference_cifar.py ──

def make_corrmag(model):
    ref = ScaffoldRef(num_classes=10, dim=model.fc.weight.numel())
    yh  = [None]

    def scorer(gi, out, y, loss_val, step):
        k = y.item(); yh[0] = k
        if step < WARMUP or not ref.ready(k):
            return gi.norm().item()
        return -ref.corrected(gi, k).norm().item()

    return scorer, lambda gi: ref.update(gi, yh[0])


def make_driftconflict(model):
    ref = ScaffoldRef(num_classes=10, dim=model.fc.weight.numel())
    yh  = [None]

    def scorer(gi, out, y, loss_val, step):
        k = y.item(); yh[0] = k
        if step < WARMUP or not ref.ready(k):
            return gi.norm().item()
        gd = ref.global_direction
        if gd is None:
            return gi.norm().item()
        ck    = ref.direction(k).to(gi.device)
        drift = gd.to(gi.device) - ck
        if drift.norm().item() < 1e-8:
            return gi.norm().item()
        return gi.norm().item() * cosine_sim(gi - ck, drift)

    return scorer, lambda gi: ref.update(gi, yh[0])


def make_grad_norm(model):
    return (lambda gi, out, y, loss_val, step: gi.norm().item()), None


def make_no_filter(model):
    return (lambda gi, out, y, loss_val, step: 1.0), None


SCORERS = {
    'no_filter':     make_no_filter,
    'corrmag':       make_corrmag,
    'driftconflict': make_driftconflict,
    'grad_norm':     make_grad_norm,
}


def run_one(name, arch, seed, limit, device, train_dataset, test_loader, cfg, out_root):
    out_dir = f'{out_root}/{arch}_{name}_seed{seed}'
    print(f"\n{'='*62}\n  ResNet track | {arch} | {name} | seed {seed}\n{'='*62}")

    set_seed(seed)
    model     = ARCHS[arch](num_classes=10, norm=cfg['model']['norm']).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['training']['lr'],
                                momentum=cfg['training']['momentum'])
    criterion = nn.CrossEntropyLoss()

    injector = NoiseInjector(rate=NOISE, model=model, dataset=train_dataset,
                             device=device, num_classes=10, seed=seed)
    print(f"  noise injector: {injector.n_noisy} mislabelled")

    scorer, on_acc = SCORERS[name](model)

    budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)
    if name == 'no_filter':
        accept_fn = lambda score, step: True   # Phase 0 protocol: constant score never routes through budget
    else:
        def accept_fn(score, step):
            accept = (step < WARMUP) or budget_fn.should_accept(score)
            budget_fn.update(score)
            return accept

    runner = EvalRunner(test_loader=test_loader, device=device, out_dir=out_dir,
                        eval_every=cfg['eval']['log_every'], use_wandb=False,
                        run_name=f'{arch}_{name}',
                        config={**cfg, 'arch': arch, 'score': name, 'budget': BUDGET,
                                'warmup': WARMUP, 'noise_rate': NOISE, 'seed': seed,
                                'stream_limit': limit})

    data = stream(train_dataset, noise_injector=injector, shuffle_seed=seed)
    if limit:
        data = itertools.islice(data, limit)
    stream_train(model, data, optimizer, criterion, device, scorer, accept_fn, runner,
                 extract_grad=last_layer_grad, on_accept=on_acc)

    metrics = runner.finalize(model)

    s   = np.array(runner.scores)
    mis = np.array(runner.is_mislabelled, dtype=bool)
    np.savez(os.path.join(out_dir, 'per_sample.npz'),
             scores=s, accepted=np.array(runner.accepted), is_mislabelled=mis)
    if name != 'no_filter' and mis.any():
        metrics['auroc'] = round(float(roc_auc_score(mis, -s)), 4)   # low score = suspected mislabelled
        metrics['ap']    = round(float(average_precision_score(mis, -s)), 4)
        metrics['recall_at_top_20pct'] = round(min(1.0, 2 * metrics['noise_recovery_at_top_20pct']), 4)
        json.dump(metrics, open(os.path.join(out_dir, 'metrics.json'), 'w'), indent=2)

    print(f"  -> acc {metrics['final_test_acc']*100:.2f}% | sel {metrics['selection_rate']:.1%}"
          f" | prec@20 {metrics['noise_recovery_at_top_20pct']:.1%}"
          f" | auroc {metrics.get('auroc', float('nan'))}"
          f" | {metrics['train_time_sec']:.0f}s")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', default='resnet18', choices=list(ARCHS))
    p.add_argument('--norm', default='gn')
    p.add_argument('--runs', default='no_filter,corrmag,driftconflict,grad_norm')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='truncate stream (smoke runs)')
    p.add_argument('--log-every', type=int, default=2000)
    p.add_argument('--out', default='results/resnet_breadth')
    args = p.parse_args()

    cfg = yaml.safe_load(open('configs/cifar.yaml'))
    cfg['model']['norm'] = args.norm
    cfg['eval']['log_every'] = args.log_every
    cfg['training']['seed'] = args.seed

    device = get_device()
    train_dataset, test_loader = get_cifar10(data_dir=cfg['data_dir'])
    print(f"device: {device} | arch: {args.arch} | norm: {args.norm} | limit: {args.limit or len(train_dataset)}")

    results = {}
    for name in args.runs.split(','):
        results[name] = run_one(name, args.arch, args.seed, args.limit, device,
                                train_dataset, test_loader, cfg, args.out)

    base = results.get('no_filter', {}).get('train_time_sec')
    print(f"\n{'='*78}\n  {args.arch} CIFAR-10 | seed {args.seed}\n{'='*78}")
    print(f"  {'Run':<16}{'Acc':>8}{'Sel%':>8}{'prec@20':>9}{'recall':>8}{'AUROC':>7}{'AP':>7}{'Time':>8}{'Speedup':>9}")
    for name, m in results.items():
        sp = f"{base / m['train_time_sec']:.2f}x" if base else '-'
        print(f"  {name:<16}{m['final_test_acc']*100:>7.2f}%{m['selection_rate']:>7.1%}"
              f"{m['noise_recovery_at_top_20pct']:>8.1%}{m.get('recall_at_top_20pct', 0):>7.1%}"
              f"{m.get('auroc', 0):>7.3f}{m.get('ap', 0):>7.3f}{m['train_time_sec']:>7.0f}s{sp:>9}")
    print('='*78)
    json.dump({k: v for k, v in results.items()},
              open(f'{args.out}/summary_{args.arch}_seed{args.seed}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
