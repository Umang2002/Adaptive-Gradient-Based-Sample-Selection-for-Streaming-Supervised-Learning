import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob, json, csv, re

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT_DIR = os.path.join(RESULTS_DIR, 'phase9_evaluate')

PHASE_RE = re.compile(r'^(phase\d+)_')


def parse_run(path):
    with open(path) as f:
        d = json.load(f)
    cfg = d.get('config', {})

    rel = os.path.relpath(path, RESULTS_DIR)
    parts = rel.split(os.sep)  # phaseN_name/[subdir/]run_name/metrics.json
    phase_dir = parts[0]
    run_name = parts[-2]
    subdir = parts[1] if len(parts) == 4 else ''
    m = PHASE_RE.match(phase_dir)
    phase = m.group(1) if m else phase_dir

    return {
        'phase': phase,
        'phase_dir': phase_dir,
        'subdir': subdir,
        'method': run_name,
        'run_id': rel.rsplit(os.sep, 1)[0],
        'dataset': cfg.get('dataset'),
        'seed': cfg.get('training', {}).get('seed'),
        'warmup': cfg.get('warmup'),
        'budget': cfg.get('budget'),
        'noise_rate': cfg.get('noise_rate'),
        'final_test_acc': d.get('final_test_acc'),
        'selection_rate': d.get('selection_rate'),
        'samples_accepted': d.get('samples_accepted'),
        'total_samples_streamed': d.get('total_samples_streamed'),
        'train_time_sec': d.get('train_time_sec'),
        'noise_recovery_at_top_20pct': d.get('noise_recovery_at_top_20pct'),
        'path': rel,
    }


def main():
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, 'phase*', '**', 'metrics.json'), recursive=True))
    rows = [parse_run(p) for p in paths]

    missing = [r['path'] for r in rows if r['final_test_acc'] is None or r['dataset'] is None]
    if missing:
        print(f"WARNING: {len(missing)} runs missing final_test_acc/dataset:")
        for p in missing:
            print(f"  {p}")

    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(OUT_DIR, 'all_results.json'), 'w') as f:
        json.dump(rows, f, indent=2)

    fields = ['phase', 'phase_dir', 'subdir', 'method', 'run_id', 'dataset', 'seed', 'warmup', 'budget',
              'noise_rate', 'final_test_acc', 'selection_rate', 'samples_accepted', 'total_samples_streamed',
              'train_time_sec', 'noise_recovery_at_top_20pct', 'path']
    with open(os.path.join(OUT_DIR, 'all_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} runs aggregated -> {OUT_DIR}/all_results.{{json,csv}}")
    by_phase = {}
    for r in rows:
        by_phase.setdefault(r['phase'], 0)
        by_phase[r['phase']] += 1
    for phase in sorted(by_phase):
        print(f"  {phase}: {by_phase[phase]} runs")


if __name__ == '__main__':
    main()
