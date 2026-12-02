import sys, os, json, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

HERE  = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 1, 2]

# gate adaptive beta — selection% closest to budget's ~50% on both datasets, stage 1 screen
ADAPTIVE_NAME = 'adaptive_b0.5'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mnist_exp = load_module('mnist_exp7', os.path.join(HERE, 'phase7_threshold.py'))
cifar_exp = load_module('cifar_exp7', os.path.join(HERE, 'phase7_threshold_cifar.py'))


def gate(exp_mod, seed42_path, device, train_dataset, test_loader, base_cfg, adaptive_factory):
    results = {'budget': [], 'adaptive': []}
    for method_key, name, factory, seed42_metrics_path in [
        ('budget',   'budget',        None,             seed42_path['budget']),
        ('adaptive', ADAPTIVE_NAME,   adaptive_factory, seed42_path['adaptive']),
    ]:
        for seed in SEEDS:
            if seed == 42:
                # seed=42 already on disk (budget from Phase 5/6, adaptive from stage 1) — reuse
                m = json.load(open(seed42_metrics_path))
            else:
                if method_key == 'budget':
                    # budget seeds 1,2 already on disk from the Phase 6 gate — reuse, never re-run
                    m = json.load(open(seed42_path[f'budget_seed{seed}']))
                else:
                    cfg      = {**base_cfg, 'training': {**base_cfg['training'], 'seed': seed}}
                    run_name = f'{name}_seed{seed}'
                    m = exp_mod.run_one(run_name, factory, device, train_dataset, test_loader, cfg, use_wandb=False)
            results[method_key].append({
                'seed': seed, 'acc': m['final_test_acc'],
                'sel': m['selection_rate'], 'rec20': m['noise_recovery_at_top_20pct'],
            })
    return results


def summarize(label, results):
    budget   = [r['acc'] for r in results['budget']]
    adaptive = [r['acc'] for r in results['adaptive']]
    t, p = stats.ttest_rel(adaptive, budget)
    print(f"\n=== {label} — accuracy paired t-test (n={len(SEEDS)} seeds) ===")
    print(f"budget (incumbent)  : {budget}  mean={np.mean(budget):.4f}  std={np.std(budget, ddof=1):.4f}")
    print(f"adaptive ({ADAPTIVE_NAME}): {adaptive}  mean={np.mean(adaptive):.4f}  std={np.std(adaptive, ddof=1):.4f}")
    verdict = 'SIGNIFICANT (p<0.05)' if p < 0.05 else 'not significant'
    print(f"t={t:.4f}  p={p:.4f}  -> {verdict}")
    return {'budget_acc': budget, 'adaptive_acc': adaptive,
            't_stat': float(t), 'p_value': float(p), 'verdict': verdict,
            'budget_sel':   [r['sel'] for r in results['budget']],
            'adaptive_sel': [r['sel'] for r in results['adaptive']],
            'budget_rec20':   [r['rec20'] for r in results['budget']],
            'adaptive_rec20': [r['rec20'] for r in results['adaptive']]}


def main():
    all_results = {}

    print("=== MNIST ===")
    mnist_cfg = mnist_exp.load_config()
    device    = mnist_exp.get_device()
    print(f"device: {device}")
    mnist_train, mnist_test = mnist_exp.get_mnist(data_dir=mnist_cfg['data_dir'])
    adaptive_beta = float(ADAPTIVE_NAME.split('_b')[-1])
    mnist_seed42 = {
        'budget':        'results/phase5_reference/scaffold_mnist/scaffold_driftconflict_warmup200/metrics.json',
        'budget_seed1':  'results/phase5_reference/scaffold_mnist/scaffold_driftconflict_seed1_warmup200/metrics.json',
        'budget_seed2':  'results/phase5_reference/scaffold_mnist/scaffold_driftconflict_seed2_warmup200/metrics.json',
        'adaptive':      f'results/phase7_threshold/mnist/{ADAPTIVE_NAME}_warmup200/metrics.json',
    }
    mnist_results = gate(mnist_exp, mnist_seed42, device, mnist_train, mnist_test, mnist_cfg,
                        lambda: mnist_exp.AdaptiveThreshold(beta=adaptive_beta, K=mnist_exp.K_BUF))
    all_results['mnist'] = mnist_results

    print("\n=== CIFAR-10 ===")
    cifar_cfg = cifar_exp.load_config()
    cifar_train, cifar_test = cifar_exp.get_cifar10(data_dir=cifar_cfg['data_dir'])
    cifar_seed42 = {
        'budget':        'results/phase5_reference/scaffold_cifar/cifar_driftconflict_warmup200/metrics.json',
        'budget_seed1':  'results/phase5_reference/scaffold_cifar/cifar_driftconflict_seed1_warmup200/metrics.json',
        'budget_seed2':  'results/phase5_reference/scaffold_cifar/cifar_driftconflict_seed2_warmup200/metrics.json',
        'adaptive':      f'results/phase7_threshold/cifar/{ADAPTIVE_NAME}_warmup200/metrics.json',
    }
    cifar_results = gate(cifar_exp, cifar_seed42, device, cifar_train, cifar_test, cifar_cfg,
                        lambda: cifar_exp.AdaptiveThreshold(beta=adaptive_beta, K=cifar_exp.K_BUF))
    all_results['cifar10'] = cifar_results

    summary = {
        'mnist':   summarize('MNIST', all_results['mnist']),
        'cifar10': summarize('CIFAR-10', all_results['cifar10']),
    }

    out_path = 'results/phase7_threshold/multiseed_gate_results.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'raw': all_results, 'summary': summary}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
