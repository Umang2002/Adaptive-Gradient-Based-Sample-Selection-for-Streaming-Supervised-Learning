import sys, os, json, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

HERE  = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 7, 123]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mnist_exp = load_module('mnist_exp', os.path.join(HERE, 'phase5_reference.py'))
cifar_exp = load_module('cifar_exp', os.path.join(HERE, 'phase5_reference_cifar.py'))


def gate(exp_mod, subdir, device, train_dataset, test_loader, base_cfg,
         dc_name, dc_factory, cm_name, cm_factory):
    results = {'drift_conflict': [], 'corrected_magnitude': []}
    for method_key, name, factory in [
        ('drift_conflict', dc_name, dc_factory),
        ('corrected_magnitude', cm_name, cm_factory),
    ]:
        for seed in SEEDS:
            if seed == 42:
                # seed=42 baseline already run earlier this session — reuse, don't rerun
                m = json.load(open(f'results/phase5_reference/{subdir}/{name}_warmup200/metrics.json'))
            else:
                cfg      = {**base_cfg, 'training': {**base_cfg['training'], 'seed': seed}}
                run_name = f'{name}_seed{seed}'
                m = exp_mod.run_one(run_name, 200, factory, device,
                                    train_dataset, test_loader, cfg, use_wandb=False, subdir=subdir)
            results[method_key].append({
                'seed': seed, 'acc': m['final_test_acc'],
                'rec20': m['noise_recovery_at_top_20pct'],
            })
    return results


def summarize(label, results):
    dc = [r['rec20'] for r in results['drift_conflict']]
    cm = [r['rec20'] for r in results['corrected_magnitude']]
    t, p = stats.ttest_rel(dc, cm)
    print(f"\n=== {label} — rec@20% paired t-test (n={len(SEEDS)} seeds) ===")
    print(f"drift_conflict      : {dc}  mean={np.mean(dc):.4f}  std={np.std(dc, ddof=1):.4f}")
    print(f"corrected_magnitude : {cm}  mean={np.mean(cm):.4f}  std={np.std(cm, ddof=1):.4f}")
    verdict = 'SIGNIFICANT (p<0.05)' if p < 0.05 else 'not significant'
    print(f"t={t:.4f}  p={p:.4f}  -> {verdict}")
    return {'drift_conflict_rec20': dc, 'corrected_magnitude_rec20': cm,
            't_stat': float(t), 'p_value': float(p), 'verdict': verdict}


def main():
    all_results = {}

    print("=== MNIST ===")
    mnist_cfg = mnist_exp.load_config()
    device    = mnist_exp.get_device()
    print(f"device: {device}")
    mnist_train, mnist_test = mnist_exp.get_mnist(data_dir=mnist_cfg['data_dir'])
    mnist_results = gate(mnist_exp, 'scaffold_mnist', device, mnist_train, mnist_test, mnist_cfg,
                         'scaffold_driftconflict', mnist_exp.make_scaffold_driftconflict,
                         'scaffold_corrmag',       mnist_exp.make_scaffold_corrmag)
    all_results['mnist'] = mnist_results

    print("\n=== CIFAR-10 ===")
    cifar_cfg = cifar_exp.load_config()
    cifar_train, cifar_test = cifar_exp.get_cifar10(data_dir=cifar_cfg['data_dir'])
    cifar_results = gate(cifar_exp, 'scaffold_cifar', device, cifar_train, cifar_test, cifar_cfg,
                        'cifar_driftconflict', cifar_exp.make_driftconflict,
                        'cifar_corrmag',       cifar_exp.make_corrmag)
    all_results['cifar10'] = cifar_results

    summary = {
        'mnist':   summarize('MNIST', all_results['mnist']),
        'cifar10': summarize('CIFAR-10', all_results['cifar10']),
    }

    out_path = 'results/phase5_reference/multiseed_gate/multiseed_gate_results.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'raw': all_results, 'summary': summary}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
