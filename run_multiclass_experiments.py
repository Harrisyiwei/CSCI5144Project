"""Reproducible multi-class policy experiments, using held-out CLUE and synthetic traces.

Examples:
    python run_multiclass_experiments.py --quick
    python run_multiclass_experiments.py

The 'quick' mode runs three real durations and one synthetic seed; the full
mode adds five synthetic seeds and five IBM size assignments at 180 days.
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from multiclass_policy import MultiConfig, MultiPrices, simulate_multiclass
from real_trace import DEFAULT_EVENTS, DEFAULT_IBM, DEFAULT_OBJECTS, load_real_cohort
from simulator import GIB, Object, Prices, SCENARIOS, generate, simulate, write_csv

BASE = Path(__file__).resolve().parent
ORIGINAL = ('standard', 'lifecycle', 'intelligent', 'adaptive')
ADDED = ('multiclass_no_glacier', 'fixed_glacier30', 'fixed_glacier90', 'multiclass')
ALL = ORIGINAL + ADDED


def compare_all(objects, reads, config=MultiConfig()):
    results = {name: simulate(objects, reads, name) for name in ORIGINAL}
    for name in ADDED:
        results[name] = simulate_multiclass(objects, reads, mode=name, config=config)
    it = results['intelligent']['total_usd']
    records = []
    for name in ALL:
        report = results[name]
        records.append({
            'policy': name,
            'total_usd': report['total_usd'],
            'savings_vs_intelligent_pct': 100 * (it - report['total_usd']) / it,
            'moves': report['moves'],
            **{k: report['costs'].get(k, 0.0) for k in (
                'initial_put', 'storage', 'get', 'retrieval', 'migration',
                'monitoring', 'minimum_duration', 'controller'
            )},
        })
    return records, {name: results[name]['transition_counts']
                     for name in ADDED}


def real_duration_experiments(output, *, quick=False):
    records = []
    detail = []
    for duration in (90, 180, 365):
        objects, reads, meta = load_real_cohort(
            DEFAULT_EVENTS, DEFAULT_OBJECTS, '2019-01-01', duration, 90,
            None, DEFAULT_IBM
        )
        rows, moves = compare_all(objects, reads)
        records += [{'duration_days': duration, 'size_seed': 'preassigned_5144',
                     'objects': len(objects), 'observed_accesses': meta['evaluation_selected_events'],
                     **row} for row in rows]
        detail.append({'duration_days': duration, 'transitions': moves})
    write_csv(output / 'real_durations.csv', records)
    (output / 'real_transition_counts.json').write_text(
        json.dumps(detail, indent=2), encoding='utf-8'
    )
    return records


def real_size_experiments(output):
    results = []
    for seed in (5144, 17, 29, 43, 71):
        objects, reads, meta = load_real_cohort(
            DEFAULT_EVENTS, DEFAULT_OBJECTS, '2019-01-01', 180, 90,
            None if seed == 5144 else seed, DEFAULT_IBM
        )
        rows, _ = compare_all(objects, reads)
        results.extend({'duration_days': 180, 'size_seed': seed,
                        'objects': len(objects),
                        'observed_accesses': meta['evaluation_selected_events'],
                        **row} for row in rows)
    write_csv(output / 'real_size_seeds_180.csv', results)
    return results


def synthetic_experiments(output, *, quick=False):
    records = []
    for scenario in SCENARIOS:
        for seed in ([17] if quick else [17, 29, 43, 71, 101]):
            objects, reads = generate(scenario, seed=seed, days=180, n=240)
            rows, _ = compare_all(objects, reads)
            records += [{'scenario': scenario, 'seed': seed,
                         'duration_days': 180, **row} for row in rows]
    write_csv(output / 'synthetic_all_runs.csv', records)
    means = []
    for scenario in SCENARIOS:
        for policy in ALL:
            subset = [r for r in records if r['scenario'] == scenario and
                      r['policy'] == policy]
            means.append({'scenario': scenario, 'policy': policy,
                          'n_seeds': len(subset),
                          'mean_total_usd': mean(r['total_usd'] for r in subset),
                          'mean_savings_vs_it_pct': mean(
                              r['savings_vs_intelligent_pct'] for r in subset),
                          'mean_moves': mean(r['moves'] for r in subset)})
    write_csv(output / 'synthetic_summary.csv', means)
    return means


def retention_synthetic(output):
    records = []
    for duration in (60, 90, 180, 365):
        for seed in (17, 29, 43):
            objs, counts = generate('cold', seed=seed, n=120, days=duration,
                                    size_bytes=GIB)
            rows, _ = compare_all(objs, counts)
            records += [{'scenario': 'cold_1GiB', 'duration_days': duration,
                         'seed': seed, **row} for row in rows]
    write_csv(output / 'cold_1gib_retention.csv', records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', type=Path,
                        default=BASE / 'results' / 'multiclass')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    real = real_duration_experiments(args.output, quick=args.quick)
    synthetic = synthetic_experiments(args.output, quick=args.quick)
    retention_synthetic(args.output)
    if not args.quick:
        real_size_experiments(args.output)
    summary = {
        'run_mode': 'quick' if args.quick else 'full',
        'policy_names': list(ALL),
        'multi_config': asdict(MultiConfig()),
        'multi_prices': asdict(MultiPrices()),
        'evaluation_cohort': 'IDs observed in 90 days before Jan 1 2019',
        'evaluation_windows_days': [90, 180, 365],
        'object_lifetimes': 'assumed persistent for whole test horizon',
        'sizes': 'IBM-derived, randomly assigned to CLUE IDs',
        'future_requests_used_in_decision': False,
        'important': 'No AWS deployment. Illustrative rates and copy transition model. Results are NOT actual AWS bills.',
    }
    (args.output / 'experiment_setup.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )
    for n in (90, 180, 365):
        print(f'\nReal CLUE + IBM, {n} days:')
        for item in real:
            if item['duration_days'] == n and item['policy'] in (
                'adaptive', 'intelligent', 'multiclass_no_glacier',
                'fixed_glacier30', 'fixed_glacier90', 'multiclass'
            ):
                print(f"{item['policy']:24} ${item['total_usd']:.6f}, "
                      f"vs IT {item['savings_vs_intelligent_pct']:+.2f}%")
    print(f'\nResults saved to {args.output}')


if __name__ == '__main__':
    main()
