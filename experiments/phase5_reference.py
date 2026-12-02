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
from src.similarity.cosine import cosine_sim
from src.similarity.dot_product import dot_product
from src.similarity.neg_euclidean import neg_euclidean
from src.similarity.mahalanobis import mahalanobis
from src.reference.average_grads import RunningMeanRef
from src.reference.recent_grads import RecentKRef
from src.reference.adam_moment import AdamMomentRef
from src.reference.param_updates import ParamUpdatesRef
from src.reference.probe_set import ProbeSetRef
from src.reference.scaffold import ScaffoldRef, ScaffoldOptionII, ScaffoldEMA, ScaffoldRound, WelfordVar
from src.threshold.budget import ReservoirBudget

BUDGET  = 0.50
K_BUF   = 2000
NOISE   = 0.10
PROBE_N = 256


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
    return yaml.safe_load(open('configs/base.yaml'))


def make_probe_batch(test_loader, device):
    xb, yb = next(iter(test_loader))
    return xb[:PROBE_N].to(device), yb[:PROBE_N].to(device)


def run_one(name, warmup, ref_factory, device,
            train_dataset, test_loader, cfg, use_wandb, subdir=None):
    if subdir is None:
        if name in [n for n, _, _ in ORIGINAL_REFS]:
            subdir = 'original_refs'
        else:
            subdir = 'scaffold_mnist'
    if any(name == n or name.startswith(n + '_seed') for n in [x for x, _, _ in SIMILARITY_SWEEP]):
        out_dir = f'results/phase6_similarity/mnist/{name}_warmup{warmup}'
    else:
        out_dir = f'results/phase5_reference/{subdir}/{name}_warmup{warmup}'
    seed    = cfg['training']['seed']

    print(f"\n{'='*62}")
    print(f"  Phase 5 | ref: {name} | budget={BUDGET:.0%} | warmup={warmup}")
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

    factory_result = ref_factory(model, optimizer, test_loader, device)
    if len(factory_result) == 4:
        # SCAFFOLD-style factory: provides custom scorer (raw formula, class-conditional)
        ref, pre_step_fn, on_accept_fn, make_scorer = factory_result
        scorer = make_scorer(warmup)
    else:
        # Original factory: raw cosine formula (no [0,1] rescaling)
        # score = ||g|| * cosine(g, ref)  — can be negative; noisy → large negative → detected
        ref, pre_step_fn, on_accept_fn = factory_result
        def scorer(gi, out, y, loss_val, step):
            if step < warmup or not ref.ready:
                return gi.norm().item()
            d = ref.direction
            if d is None or d.norm().item() < 1e-8:
                return gi.norm().item()
            return gi.norm().item() * cosine_sim(gi, d.to(gi.device))

    budget_fn = ReservoirBudget(budget=BUDGET, K=K_BUF)

    def accept_fn(score, step):
        accept = (step < warmup) or budget_fn.should_accept(score)
        budget_fn.update(score)
        return accept

    runner = EvalRunner(
        test_loader=test_loader, device=device, out_dir=out_dir,
        eval_every=cfg['eval']['log_every'], use_wandb=use_wandb,
        run_name=f'phase5_{name}',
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


# ── original reference factories ── return (ref, pre_step_fn, on_accept_fn) ────

def make_avg(model, optimizer, test_loader, device):
    ref = RunningMeanRef(dim=model.fc.weight.numel())
    return ref, None, ref.update

def make_recentk(model, optimizer, test_loader, device):
    ref = RecentKRef(K=50)
    return ref, None, ref.update

def make_adam(model, optimizer, test_loader, device):
    ref = AdamMomentRef(model, optimizer, layer_name='fc')
    return ref, None, ref.update

def make_deltaw(model, optimizer, test_loader, device):
    ref      = ParamUpdatesRef(dim=model.fc.weight.numel())
    w_holder = [None]

    def pre_step(m):
        w_holder[0] = m.fc.weight.data.clone()

    def on_acc(gi):
        delta = (model.fc.weight.data - w_holder[0]).flatten().cpu()
        ref.update(delta)

    return ref, pre_step, on_acc

def make_probe(model, optimizer, test_loader, device):
    probe_x, probe_y = make_probe_batch(test_loader, device)
    ref = ProbeSetRef(model, probe_x, probe_y, device,
                      layer_name='fc', refresh_every=500)
    return ref, None, ref.update


# ── SCAFFOLD prototype factories ── return (ref, pre_step_fn, on_accept_fn, make_scorer) ──
# Earlier per-class/global running-mean variants (raw cosine vs class mean, with or
# without applying the correction at training time) all stayed near 0% noise recovery —
# moving the correction into the SCORE itself, fixing the undamped-global divergence,
# or using the paper's real Option II formula is what actually breaks that floor.

def make_scaffold_corrmag(model, optimizer, test_loader, device):
    # E6: corrected-magnitude score, no cosine — tests whether the drift
    # correction term alone (sans direction) separates noise from clean.
    # score = -||gi - c[k] + c_global||  (large correction → bottom of budget)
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


def make_scaffold_driftconflict(model, optimizer, test_loader, device):
    # E7: drift-conflict score — does the sample's deviation from its own class
    # mean align with how that class is drifting from the global trend?
    # TracIn noise (relabeled to highest-scoring WRONG class) should push gi
    # toward the wrong class's territory → conflicts with own-class drift.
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
            sample_dev = gi - ck
            return gi.norm().item() * cosine_sim(sample_dev, class_drift)
        return scorer

    def on_acc(gi):
        if y_holder[0] is not None:
            ref.update(gi, y_holder[0])

    return ref, None, on_acc, make_scorer


def make_scaffold_driftconflict_raw(model, optimizer, test_loader, device):
    # E12: same drift-conflict comparison, but G = gi (raw) instead of gi - c[k] —
    # isolates whether subtracting c[k] before the cosine matters at all.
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
            return gi.norm().item() * cosine_sim(gi, class_drift)
        return scorer

    def on_acc(gi):
        if y_holder[0] is not None:
            ref.update(gi, y_holder[0])

    return ref, None, on_acc, make_scorer


def make_scaffold_driftconflict_corrected(model, optimizer, test_loader, device):
    # E13: G = corrected(gi,k) = gi - c[k] + c_global in BOTH the norm and the
    # cosine slot — full SCAFFOLD correction substituted everywhere gi appeared.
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
            g_corr = ref.corrected(gi, k).to(gi.device)
            return g_corr.norm().item() * cosine_sim(g_corr, class_drift)
        return scorer

    def on_acc(gi):
        if y_holder[0] is not None:
            ref.update(gi, y_holder[0])

    return ref, None, on_acc, make_scorer


def make_scaffold_optionII(model, optimizer, test_loader, device):
    # E8: Karimireddy Option II — c_k from Δθ/η (paper's cheap formula),
    # not the raw per-sample gradient average all other variants use.
    eta       = optimizer.defaults['lr']
    ref       = ScaffoldOptionII(num_classes=10, dim=model.fc.weight.numel(), eta=eta)
    w_holder  = [None]
    y_holder  = [None]

    def pre_step(m):
        w_holder[0] = m.fc.weight.data.clone()

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            k = y.item(); y_holder[0] = k
            if step < warmup or not ref.ready(k):
                return gi.norm().item()
            return gi.norm().item() * cosine_sim(gi, ref.direction(k).to(gi.device))
        return scorer

    def on_acc(gi):
        k = y_holder[0]
        if k is None or w_holder[0] is None:
            return
        delta_w = (model.fc.weight.data - w_holder[0]).flatten()
        ref.update(delta_w, k)

    return ref, pre_step, on_acc, make_scorer


def make_scaffold_ema(model, optimizer, test_loader, device):
    # E9: EMA-damped global variate (paper-style c <- c + alpha(g/eta - c))
    # vs scaffold_global_raw's undamped running mean, which diverged to chance.
    ref = ScaffoldEMA(eta=optimizer.defaults['lr'], alpha=0.1)
    return ref, None, ref.update


def make_scaffold_rowk_corrected(model, optimizer, test_loader, device):
    # E10: row-k correction — E3's cheap 512-dim per-class slice combined
    # with E4's true SCAFFOLD correction, applied only to that row's grad.
    fc_shape  = model.fc.weight.shape
    ref       = ScaffoldRef(num_classes=10, dim=fc_shape[1])
    y_holder  = [None]
    gk_holder = [None]

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            k  = y.item(); y_holder[0] = k
            gk = gi.reshape(fc_shape)[k]
            gk_holder[0] = gk
            if step < warmup or not ref.ready(k):
                return gk.norm().item()
            return gk.norm().item() * cosine_sim(gk, ref.direction(k).to(gk.device))
        return scorer

    def pre_step(m):
        gk = gk_holder[0]; k = y_holder[0]
        if gk is not None and k is not None and ref.ready(k):
            g_corr = ref.corrected(gk, k).to(device)
            if m.fc.weight.grad is not None:
                m.fc.weight.grad[k].copy_(g_corr)

    def on_acc(gi):
        if y_holder[0] is not None and gk_holder[0] is not None:
            ref.update(gk_holder[0], y_holder[0])

    return ref, pre_step, on_acc, make_scorer


def make_scaffold_round(model, optimizer, test_loader, device):
    # E11: discrete server sync (paper: c updates once per communication
    # round, not continuously) — tests the fix for scaffold_global_raw's divergence.
    fc_shape  = model.fc.weight.shape
    ref       = ScaffoldRound(num_classes=10, dim=model.fc.weight.numel(), round_len=200)
    gi_holder = [None]
    y_holder  = [None]

    def make_scorer(warmup):
        def scorer(gi, out, y, loss_val, step):
            gi_holder[0] = gi; y_holder[0] = y.item()
            k = y.item()
            if step < warmup or not ref.ready(k):
                return gi.norm().item()
            return gi.norm().item() * cosine_sim(gi, ref.direction(k).to(gi.device))
        return scorer

    def pre_step(m):
        gi = gi_holder[0]; k = y_holder[0]
        if gi is not None and k is not None and ref.ready(k) and ref.global_direction is not None:
            g_corr = ref.corrected(gi, k).to(device)
            if m.fc.weight.grad is not None:
                m.fc.weight.grad.copy_(g_corr.reshape(fc_shape))

    def on_acc(gi):
        if gi_holder[0] is not None and y_holder[0] is not None:
            ref.update(gi_holder[0], y_holder[0])

    return ref, pre_step, on_acc, make_scorer


# ── Phase 6: similarity metric sweep on drift_conflict ── sim(gi-c[k], c_global-c[k]) ──
# score = mag * sim(a,b), a = gi-c[k], b = c_global-c[k]. cosine (E7) needs the ||gi||
# prefix (scale-free); dot/neg_euclid/mahal carry their own magnitude — prefix=False
# is the principled form, prefix=True is the ablation that shows the prefix double-counts.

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


# ── reference lists ─────────────────────────────────────────────────────────────

ORIGINAL_REFS = [
    ('avg_grads',   2000, make_avg),
    ('recent_k50',  500,  make_recentk),
    ('adam_moment', 0,    make_adam),
    ('delta_w',     0,    make_deltaw),
    ('probe_set',   0,    make_probe),
]

SCAFFOLD_PROTO_REFS = [
    ('scaffold_corrmag',      200,  make_scaffold_corrmag),       # corrected-magnitude score
    ('scaffold_driftconflict', 200, make_scaffold_driftconflict), # drift-conflict score
    ('scaffold_driftconflict_raw',       200, make_scaffold_driftconflict_raw),       # G=gi
    ('scaffold_driftconflict_corrected', 200, make_scaffold_driftconflict_corrected), # G=gi-ck+cglobal
    ('scaffold_optionII',     200,  make_scaffold_optionII),      # Option II param-drift c_k
    ('scaffold_ema',          500,  make_scaffold_ema),           # damped global variate
    ('scaffold_rowk_corrected', 200, make_scaffold_rowk_corrected), # rowk + correction
    ('scaffold_round',        200,  make_scaffold_round),         # discrete round sync
]

SIMILARITY_SWEEP = [
    ('sim_dot',              200, make_similarity('dot', prefix=False)),        # dot(a,b), no prefix
    ('sim_dot_prefix',       200, make_similarity('dot', prefix=True)),         # ||gi||*dot(a,b) ablation
    ('sim_neg_euclid',       200, make_similarity('neg_euclid', prefix=False)), # -||a-b||, no prefix
    ('sim_neg_euclid_prefix', 200, make_similarity('neg_euclid', prefix=True)), # ||gi||*-||a-b|| ablation
    ('sim_mahal',            200, make_similarity('mahal', prefix=False)),      # -||a-b||_Sigma^-1, no prefix
    ('sim_mahal_prefix',     200, make_similarity('mahal', prefix=True)),       # ||gi||*mahal ablation
]

REFERENCES = ORIGINAL_REFS + SCAFFOLD_PROTO_REFS + SIMILARITY_SWEEP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--ref', default=None,
                        help='run single reference by name')
    parser.add_argument('--warmup', type=int, default=None,
                        help='override warmup for all refs')
    parser.add_argument('--group', default=None,
                        choices=['original', 'scaffold_proto', 'similarity'],
                        help='run only original, scaffold_proto, or similarity refs (default: all)')
    args = parser.parse_args()

    cfg    = load_config()
    device = get_device()
    print(f"device: {device}")

    train_dataset, test_loader = get_mnist(data_dir=cfg['data_dir'])
    print(f"train: {len(train_dataset)} | test: {len(test_loader.dataset)}")
    print(f"noise={NOISE:.0%} | budget={BUDGET:.0%} | probe_n={PROBE_N}")

    P0_CLEAN = 98.20
    P0_NOISY = 96.39

    if args.group == 'original':
        ref_list = ORIGINAL_REFS
    elif args.group == 'scaffold_proto':
        ref_list = SCAFFOLD_PROTO_REFS
    elif args.group == 'similarity':
        ref_list = SIMILARITY_SWEEP
    else:
        ref_list = REFERENCES

    to_run = [(n, w, f) for n, w, f in ref_list
              if args.ref is None or n == args.ref]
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
    print(f"  Phase 5 Reference Comparison")
    print(f"  Phase 0 ref: clean={P0_CLEAN}%  noisy(no filter)={P0_NOISY}%")
    print(f"{'='*72}")
    print(f"  {'Reference':<22} {'Warmup':>7} {'Acc':>8} {'Sel%':>7}"
          f" {'NoiseRec@20%':>13} {'Time':>7}")
    print(f"  {'-'*65}")
    for name, warmup, _ in to_run:
        if name not in results:
            continue
        m = results[name]
        print(f"  {name:<22} {warmup:>7d} {m['final_test_acc']*100:>7.2f}%"
              f" {m['selection_rate']:>6.1%}"
              f" {m['noise_recovery_at_top_20pct']:>12.1%}"
              f" {m['train_time_sec']:>6.0f}s")
    print(f"{'='*72}")


if __name__ == '__main__':
    main()
