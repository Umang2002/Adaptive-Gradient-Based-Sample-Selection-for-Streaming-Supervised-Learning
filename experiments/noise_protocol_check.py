import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.cnn import CNN
from src.datasets.mnist import get_mnist
from src.streaming.noise_injector import NoiseInjector
from src.streaming.data_stream import stream
from src.streaming.loop import stream_train
from src.methods.gradient import last_layer_grad
from src.threshold.budget import ReservoirBudget

import phase5_reference as P5

OUT = 'results/noise_protocol_check'
SEED, WARMUP, BUDGET, NOISE = 42, 200, 0.50, 0.10


def train_scorer(train_ds, device, epochs=1):
    # NoiseInjector normally queries the model at init; here it queries one that
    # has actually seen digits, which is what TracIn's protocol assumes
    P5.set_seed(SEED)
    m = CNN(num_classes=10, norm='none').to(device)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for xb, yb in DataLoader(train_ds, batch_size=128, shuffle=True):
            opt.zero_grad()
            crit(m(xb.to(device)), yb.to(device)).backward()
            opt.step()
    m.eval()
    ok = n = 0
    with torch.no_grad():
        for xb, yb in DataLoader(train_ds, batch_size=512):
            ok += (m(xb.to(device)).argmax(1).cpu() == yb).sum().item(); n += len(yb)
    print(f'  scorer train acc {100*ok/n:.2f}%')
    return m


def rank_metrics(s, mis, k=0.20):
    s = np.asarray(s); mis = np.asarray(mis).astype(bool)
    kn = int(k * len(s))
    caught = mis[np.argsort(s)[:kn]].sum()
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1, n0 = mis.sum(), (~mis).sum()
    auroc = 1 - ((r[mis].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))   # low score => mislabelled
    return dict(precision_at_20=float(caught / kn),
                recall_at_20=float(caught / mis.sum()),
                auroc=float(auroc))


def run(tag, ref_name, factory, inj_model, train_ds, test_loader, device, cfg):
    P5.set_seed(SEED)
    model = CNN(num_classes=10, norm='none').to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg['training']['lr'],
                          momentum=cfg['training']['momentum'])
    crit = nn.CrossEntropyLoss()

    inj = NoiseInjector(rate=NOISE, model=inj_model, dataset=train_ds,
                        device=device, num_classes=10, seed=SEED)
    tgt = np.bincount([inj._map[i] for i in inj._map], minlength=10)

    fr = factory(model, opt, test_loader, device)
    if len(fr) == 4:
        ref, pre_step_fn, on_accept_fn, make_scorer = fr
        scorer = make_scorer(WARMUP)
    else:
        ref, pre_step_fn, on_accept_fn = fr
        scorer = lambda gi, out, y, loss_val, step: gi.norm().item()

    budget = ReservoirBudget(budget=BUDGET, K=2000)
    log = {'score': [], 'mis': [], 'acc': []}

    def accept_fn(score, step):
        a = (step < WARMUP) or budget.should_accept(score)
        budget.update(score)
        return a

    class Rec:  # record only; the shared EvalRunner would write a full run dir
        def log_step(self, step, score, accept, is_mis):
            log['score'].append(score); log['mis'].append(bool(is_mis)); log['acc'].append(bool(accept))
        def __getattr__(self, _):
            return lambda *a, **k: None

    t0 = time.time()
    stream_train(model, stream(train_ds, noise_injector=inj, shuffle_seed=SEED),
                 opt, crit, device, scorer, accept_fn, Rec(),
                 extract_grad=last_layer_grad, pre_step_fn=pre_step_fn, on_accept=on_accept_fn)
    dt = time.time() - t0

    model.eval(); ok = n = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            ok += (model(xb.to(device)).argmax(1).cpu() == yb).sum().item(); n += len(yb)

    m = rank_metrics(log['score'], log['mis'])
    m.update(tag=tag, ref=ref_name, final_test_acc=ok / n,
             selection_rate=float(np.mean(log['acc'])), train_time_sec=dt,
             injected_spread=(tgt / tgt.sum()).round(4).tolist())
    print(f"  acc {m['final_test_acc']*100:.2f}% | sel {m['selection_rate']*100:.2f}% | "
          f"recall@20 {m['recall_at_20']*100:.2f}% | AUROC {m['auroc']:.3f}")
    return m


def main():
    device = P5.get_device()
    cfg = P5.load_config()
    train_ds, test_loader = get_mnist(data_dir='data')
    os.makedirs(OUT, exist_ok=True)

    trained = train_scorer(train_ds, device)
    P5.set_seed(SEED)
    untrained = CNN(num_classes=10, norm='none').to(device)

    out = []
    for tag, inj_model in [('untrained_injector', untrained), ('trained_injector', trained)]:
        for ref_name, fac in [('drift_conflict', P5.make_scaffold_driftconflict),
                              ('grad_norm', lambda *a: (None, None, None))]:
            print(f'\n== {tag} | {ref_name}')
            out.append(run(tag, ref_name, fac, inj_model, train_ds, test_loader, device, cfg))
            json.dump(out, open(f'{OUT}/metrics.json', 'w'), indent=1)
    print('\nwrote', f'{OUT}/metrics.json')


if __name__ == '__main__':
    main()
