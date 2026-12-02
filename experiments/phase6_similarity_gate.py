import sys, os, json, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

HERE  = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 1, 2]  # Phase 6 stage-2 seeds (locked in plan — distinct from Phase 5's 42/7/123)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mnist_exp = load_module('mnist_exp', os.path.join(HERE, 'phase5_reference.py'))
cifar_exp = load_module('cifar_exp', os.path.join(HERE, 'phase5_reference_cifar.py'))


def gate(exp_mod, subdir, seed42_path, device, train_dataset, test_loader, base_cfg,
         cos_name, cos_factory, sim_name, sim_factory):
    results = {'cosine': [], 'neg_euclidean': []}
    for method_key, name, factory, seed42_metrics_path in [
        ('cosine', cos_name, cos_factory, seed42_path['cosine']),
        ('neg_euclidean', sim_name, sim_factory, seed42_path['neg_euclidean']),
    ]:
        for seed in SEEDS:
            if seed == 42:
                # seed=42 already run in Phase 5 (cosine) / Phase 6 stage 1 (neg_euclidean) — reuse
                m = json.load(open(seed42_metrics_path))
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
    cos = [r['rec20'] for r in results['cosine']]
    sim = [r['rec20'] for r in results['neg_euclidean']]
    t, p = stats.ttest_rel(sim, cos)
    print(f"\n=== {label} — rec@20% paired t-test (n={len(SEEDS)} seeds) ===")
    print(f"cosine (baseline)  : {cos}  mean={np.mean(cos):.4f}  std={np.std(cos, ddof=1):.4f}")
    print(f"neg_euclidean      : {sim}  mean={np.mean(sim):.4f}  std={np.std(sim, ddof=1):.4f}")
    verdict = 'SIGNIFICANT (p<0.05)' if p < 0.05 else 'not significant'
    print(f"t={t:.4f}  p={p:.4f}  -> {verdict}")
    return {'cosine_rec20': cos, 'neg_euclidean_rec20': sim,
            't_stat': float(t), 'p_value': float(p), 'verdict': verdict}


def main():
    all_results = {}

    print("=== MNIST ===")
    mnist_cfg = mnist_exp.load_config()
    device    = mnist_exp.get_device()
    print(f"device: {device}")
    mnist_train, mnist_test = mnist_exp.get_mnist(data_dir=mnist_cfg['data_dir'])
    mnist_seed42 = {
        'cosine':        'results/phase5_reference/scaffold_mnist/scaffold_driftconflict_warmup200/metrics.json',
        'neg_euclidean': 'results/phase6_similarity/mnist/sim_neg_euclid_warmup200/metrics.json',
    }
    mnist_results = gate(mnist_exp, 'scaffold_mnist', mnist_seed42, device, mnist_train, mnist_test, mnist_cfg,
                         'scaffold_driftconflict', mnist_exp.make_scaffold_driftconflict,
                         'sim_neg_euclid',         mnist_exp.make_similarity('neg_euclid', prefix=False))
    all_results['mnist'] = mnist_results

    print("\n=== CIFAR-10 ===")
    cifar_cfg = cifar_exp.load_config()
    cifar_train, cifar_test = cifar_exp.get_cifar10(data_dir=cifar_cfg['data_dir'])
    cifar_seed42 = {
        'cosine':        'results/phase5_reference/scaffold_cifar/cifar_driftconflict_warmup200/metrics.json',
        'neg_euclidean': 'results/phase6_similarity/cifar/cifar_sim_neg_euclid_warmup200/metrics.json',
    }
    cifar_results = gate(cifar_exp, 'scaffold_cifar', cifar_seed42, device, cifar_train, cifar_test, cifar_cfg,
                        'cifar_driftconflict', cifar_exp.make_driftconflict,
                        'cifar_sim_neg_euclid', cifar_exp.make_similarity('neg_euclid', prefix=False))
    all_results['cifar10'] = cifar_results

    summary = {
        'mnist':   summarize('MNIST', all_results['mnist']),
        'cifar10': summarize('CIFAR-10', all_results['cifar10']),
    }

    out_path = 'results/phase6_similarity/multiseed_gate_results.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'raw': all_results, 'summary': summary}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
