import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, random
import numpy as np
import torch
import torch.nn as nn
import yaml

from src.models.cnn import CifarCNN3
from src.datasets.cifar10 import get_cifar10
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.streaming.loop import stream_train
from src.eval.runner import EvalRunner
from src.methods.gradient import last_layer_grad
from src.similarity.cosine import cosine_sim
from src.similarity.dot_product import dot_product
from src.similarity.neg_euclidean import neg_euclidean
from src.similarity.mahalanobis import mahalanobis
from src.reference.scaffold import ScaffoldRef, WelfordVar, TwoTimescaleRef
from src.threshold.budget import ReservoirBudget

BUDGET     = 0.50
K_BUF      = 2000
NOISE      = 0.10
EPS_WHITEN = 1e-4
M_FAST, M_SLOW = 0.1, 0.002   # V3 config carried over from MNIST tuning (best config there)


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
    return yaml.safe_load(open('configs/cifar.yaml'))


def run_one(name, warmup, ref_factory, device, train_dataset, test_loader, cfg, use_wandb, subdir='scaffold_cifar'):
    if any(name == n or name.startswith(n + '_seed') for n in [x for x, _, _ in SIMILARITY_SWEEP]):
        out_dir = f'results/phase6_similarity/cifar/{name}_warmup{warmup}'
    else:
        out_dir = f'results/phase5_reference/{subdir}/{name}_warmup{warmup}'
    seed    = cfg['training']['seed']

    print(f"\n{'='*62}")
    print(f"  Phase 5 CIFAR | ref: {name} | budget={BUDGET:.0%} | warmup={warmup}")
    print(f"{'='*62}")

    set_seed(seed)
    model     = CifarCNN3(num_classes=cfg['model']['num_classes']).to(device)
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=cfg['training']['lr'],
                                momentum=cfg['training']['momentum'])
    criterion = nn.CrossEntropyLoss()

    injector = NoiseInjector(
        rate=NOISE, model=model, dataset=train_dataset,
        device=device, num_classes=cfg['model']['num_classes'], seed=seed,
    )
    print(f"  noise injector: {injector.n_noisy} mislabelled")

    ref, pre_step_fn, on_accept_fn, make_scorer = ref_factory(model, optimizer, test_loader, device)
    scorer = make_scorer(warmup)

    budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)

    def accept_fn(score, step):
        accept = (step < warmup) or budget_fn.should_accept(score)
        budget_fn.update(score)
        return accept

    runner = EvalRunner(
        test_loader=test_loader, device=device, out_dir=out_dir,
        eval_every=cfg['eval']['log_every'], use_wandb=use_wandb,
        run_name=f'phase5_cifar_{name}',
        config={**cfg, 'ref': name, 'budget': BUDGET,
                'warmup': warmup, 'noise_rate': NOISE},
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


# ── reference-direction factories ── return (ref, pre_step_fn, on_accept_fn, make_scorer) ──

def make_driftconflict(model, optimizer, test_loader, device):
    # baseline: score = ||gi|| * cosine(gi - c[k], c_global - c[k])
    # bar to beat on CIFAR 3-layer: 46.32% acc / 11.2% rec@20% / gap=1.028
    ref      = ScaffoldRef(num_classes=10, dim=model.fc.weight.numel())
    y_holder = [None]

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            k = y.item(); y_holder[0] = k
            if step < warmup or not ref.ready(k):
                return gi.norm().item()
            gd = ref.global_direction
            if gd is None:
                return gi.norm().item()
            ck          = ref.direction(k).to(gi.device)
            class_drift = gd.to(gi.device) - ck
            if class_drift.norm().item() < 1e-8:
                return gi.norm().item()
            return gi.norm().item() * cosine_sim(gi - ck, class_drift)
        return scorer

    def on_acc(gi):
        if y_holder[0] is not None:
            ref.update(gi, y_holder[0])

    return ref, None, on_acc, make_scorer


def make_corrmag(model, optimizer, test_loader, device):
    # current CIFAR winner: score = -||gi - c[k] + c_global||
    # bar: 45.78% acc / 15.0% rec@20% / gap=7.492
    ref      = ScaffoldRef(num_classes=10, dim=model.fc.weight.numel())
    y_holder = [None]

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            k = y.item(); y_holder[0] = k
            if step < warmup or not ref.ready(k):
                return gi.norm().item()
            return -ref.corrected(gi, k).norm().item()
        return scorer

    def on_acc(gi):
        if y_holder[0] is not None:
            ref.update(gi, y_holder[0])

    return ref, None, on_acc, make_scorer


def make_driftconflict_whiten(model, optimizer, test_loader, device):
    # V2: divide (gi-c[k]) and (c_global-c[k]) by online per-coord variance before cosine
    # targets CIFAR's high within-class gradient variance — MNIST showed parity, no regression
    dim  = model.fc.weight.numel()
    ref  = ScaffoldRef(num_classes=10, dim=dim)
    wvar = WelfordVar(dim)
    y_holder = [None]

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            k = y.item(); y_holder[0] = k
            if step < warmup or not ref.ready(k) or wvar.n < 2:
                return gi.norm().item()
            gd = ref.global_direction
            if gd is None:
                return gi.norm().item()
            ck          = ref.direction(k).to(gi.device)
            class_drift = gd.to(gi.device) - ck
            if class_drift.norm().item() < 1e-8:
                return gi.norm().item()
            std         = (wvar.var.sqrt() + EPS_WHITEN).to(gi.device)
            dev_white   = (gi - ck) / std
            drift_white = class_drift / std
            return gi.norm().item() * cosine_sim(dev_white, drift_white)
        return scorer

    def on_acc(gi):
        k = y_holder[0]
        if k is None:
            return
        ref.update(gi, k)
        wvar.update(gi.cpu())

    return ref, None, on_acc, make_scorer


def make_driftconflict_2ts(model, optimizer, test_loader, device):
    # V3: class_drift = c_fast[k] - c_slow[k] replaces c_global - c[k] as the trend signal
    # only MNIST variant that beat baseline accuracy; targets c_global≈c[k] collapse on deep nets
    ref      = TwoTimescaleRef(num_classes=10, dim=model.fc.weight.numel(), m_fast=M_FAST, m_slow=M_SLOW)
    y_holder = [None]

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            k = y.item(); y_holder[0] = k
            if step < warmup or not ref.ready(k):
                return gi.norm().item()
            cf          = ref.fast(k).to(gi.device)
            class_drift = ref.drift(k).to(gi.device)
            if class_drift.norm().item() < 1e-8:
                return gi.norm().item()
            return gi.norm().item() * cosine_sim(gi - cf, class_drift)
        return scorer

    def on_acc(gi):
        if y_holder[0] is not None:
            ref.update(gi, y_holder[0])

    return ref, None, on_acc, make_scorer


# ── Phase 6: similarity metric sweep on drift_conflict — sim(gi-c[k], c_global-c[k]) ──
# same as MNIST phase5_reference.py make_similarity — mirrored here for the CIFAR model/data path.

def make_similarity(sim_name, prefix):
    def factory(model, optimizer, test_loader, device):
        dim      = model.fc.weight.numel()
        ref      = ScaffoldRef(num_classes=10, dim=dim)
        wvar     = WelfordVar(dim) if sim_name == 'mahal' else None
        y_holder = [None]

        def make_scorer(warmup):
            def scorer(gi, out, y, loss_val, step):
                k = y.item(); y_holder[0] = k
                if step < warmup or not ref.ready(k) or (wvar is not None and wvar.n < 2):
                    return gi.norm().item()
                gd = ref.global_direction
                if gd is None:
                    return gi.norm().item()
                ck          = ref.direction(k).to(gi.device)
                class_drift = gd.to(gi.device) - ck
                if class_drift.norm().item() < 1e-8:
                    return gi.norm().item()
                sample_dev = gi - ck
                if sim_name == 'dot':
                    sim = dot_product(sample_dev, class_drift)
                elif sim_name == 'neg_euclid':
                    sim = neg_euclidean(sample_dev, class_drift)
                else:  # mahal
                    sim = mahalanobis(sample_dev, class_drift, wvar.var)
                return gi.norm().item() * sim if prefix else sim
            return scorer

        def on_acc(gi):
            k = y_holder[0]
            if k is None:
                return
            ref.update(gi, k)
            if wvar is not None:
                wvar.update(gi.cpu())

        return ref, None, on_acc, make_scorer
    return factory


REFERENCES = [
    ('cifar_driftconflict',        200, make_driftconflict),        # bar: 46.32%/11.2%/1.028
    ('cifar_corrmag',              200, make_corrmag),               # bar: 45.78%/15.0%/7.492 — current CIFAR winner
    ('cifar_driftconflict_whiten', 200, make_driftconflict_whiten),  # V2
    ('cifar_driftconflict_2ts',    200, make_driftconflict_2ts),     # V3
]

SIMILARITY_SWEEP = [
    ('cifar_sim_dot',               200, make_similarity('dot', prefix=False)),        # dot(a,b), no prefix
    ('cifar_sim_dot_prefix',        200, make_similarity('dot', prefix=True)),         # ||gi||*dot(a,b) ablation
    ('cifar_sim_neg_euclid',        200, make_similarity('neg_euclid', prefix=False)), # -||a-b||, no prefix
    ('cifar_sim_neg_euclid_prefix', 200, make_similarity('neg_euclid', prefix=True)),  # ||gi||*-||a-b|| ablation
    ('cifar_sim_mahal',             200, make_similarity('mahal', prefix=False)),      # -||a-b||_Sigma^-1, no prefix
    ('cifar_sim_mahal_prefix',      200, make_similarity('mahal', prefix=True)),       # ||gi||*mahal ablation
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--ref', default=None, help='run single reference by name')
    parser.add_argument('--warmup', type=int, default=None, help='override warmup for all refs')
    parser.add_argument('--sim', default=None,
                        help='run single similarity-sweep scorer by name (Phase 6)')
    args = parser.parse_args()

    cfg    = load_config()
    device = get_device()
    print(f"device: {device}")

    train_dataset, test_loader = get_cifar10(data_dir=cfg['data_dir'])
    print(f"train: {len(train_dataset)} | test: {len(test_loader.dataset)}")
    print(f"noise={NOISE:.0%} | budget={BUDGET:.0%}")

    if args.sim is not None:
        ref_list = SIMILARITY_SWEEP if args.sim == 'all' else \
                   [(n, w, f) for n, w, f in SIMILARITY_SWEEP if n == args.sim]
    else:
        ref_list = REFERENCES

    to_run = [(n, w, f) for n, w, f in ref_list if args.ref is None or n == args.ref]
    if args.warmup is not None:
        to_run = [(n, args.warmup, f) for n, _, f in to_run]

    results = {}
    for name, warmup, factory in to_run:
        results[name] = run_one(
            name, warmup, factory, device,
            train_dataset, test_loader, cfg, use_wandb=args.wandb,
        )

    if len(results) < 2:
        return

    print(f"\n{'='*72}")
    print(f"  Phase 5 CIFAR Reference Comparison")
    print(f"{'='*72}")
    print(f"  {'Reference':<28} {'Warmup':>7} {'Acc':>8} {'Sel%':>7}"
          f" {'NoiseRec@20%':>13} {'Time':>7}")
    print(f"  {'-'*72}")
    for name, warmup, _ in to_run:
        if name not in results:
            continue
        m = results[name]
        print(f"  {name:<28} {warmup:>7d} {m['final_test_acc']*100:>7.2f}%"
              f" {m['selection_rate']:>6.1%}"
              f" {m['noise_recovery_at_top_20pct']:>12.1%}"
              f" {m['train_time_sec']:>6.0f}s")
    print(f"{'='*72}")


if __name__ == '__main__':
    main()
