"""Size-assignment robustness on seven chronological CLUE cohorts.

Reassigns independently sampled IBM object sizes with 5 fixed seeds. Across
seeds for each cohort, object IDs, daily access counts, policies, and
Random Forest forecasts are IDENTICAL; only object sizes change.

Run: py validate_ibm_size_seeds.py
"""
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path
import argparse
import csv
import json
import statistics as stats

from ml_access import online_forecast_rates
from multiclass_policy import MultiConfig, simulate_multiclass
from real_trace import DEFAULT_EVENTS, DEFAULT_OBJECTS, DEFAULT_IBM, load_real_cohort
from simulator import MIN_SIZE, simulate
from validate_ml_generalization import WINDOWS, DURATION, checked_windows, load_year_training, write_rows

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43, 71, 5144)
POLICIES = ('ewma', 'random_forest', 'intelligent', 'fixed_glacier30')


def calc_row(objects, reads, forecasts, seed, start, meta):
    outcomes = {
        'ewma': simulate_multiclass(objects, reads, config=MultiConfig(prediction_model='ewma')),
        'random_forest': simulate_multiclass(objects, reads, forecast_rates=forecasts),
        'intelligent': simulate(objects, reads, 'intelligent'),
        'fixed_glacier30': simulate_multiclass(objects, reads, mode='fixed_glacier30'),
    }
    costs = {f'{name}_usd': outcomes[name]['total_usd'] for name in POLICIES}
    n = len(objects)
    return {
        'window': start, 'seed': seed, 'objects': n,
        'accesses': meta['evaluation_selected_events'],
        'objects_at_least_128KiB': sum(x.size_bytes >= MIN_SIZE for x in objects),
        'fraction_eligible': sum(x.size_bytes >= MIN_SIZE for x in objects) / n,
        'total_assigned_gib': sum(x.size_bytes for x in objects) / 2**30,
        **costs,
        'rf_saving_vs_ewma_pct': 100 * (costs['ewma_usd'] - costs['random_forest_usd']) / costs['ewma_usd'],
        'rf_saving_vs_it_pct': 100 * (costs['intelligent_usd'] - costs['random_forest_usd']) / costs['intelligent_usd'],
        'rf_saving_vs_fixed_pct': 100 * (costs['fixed_glacier30_usd'] - costs['random_forest_usd']) / costs['fixed_glacier30_usd'],
        'rf_cheaper_than_ewma': costs['random_forest_usd'] < costs['ewma_usd'],
        'rf_cheaper_than_it': costs['random_forest_usd'] < costs['intelligent_usd'],
        'rf_cheaper_than_fixed': costs['random_forest_usd'] < costs['fixed_glacier30_usd'],
        'rf_moves': outcomes['random_forest']['moves'],
        'ewma_moves': outcomes['ewma']['moves'],
        'rf_retrieval_usd': outcomes['random_forest']['costs'].get('retrieval', 0.0),
        'rf_migration_usd': outcomes['random_forest']['costs'].get('migration', 0.0),
        'rf_minimum_duration_usd': outcomes['random_forest']['costs'].get('minimum_duration', 0.0),
    }


def aggregate(rows):
    output = []
    for window in WINDOWS:
        subset = [r for r in rows if r['window'] == window]
        vals = [r['rf_saving_vs_ewma_pct'] for r in subset]
        output.append({
            'window': window, 'seeds': len(subset),
            'rf_saving_vs_ewma_min_pct': min(vals),
            'rf_saving_vs_ewma_median_pct': stats.median(vals),
            'rf_saving_vs_ewma_max_pct': max(vals),
            'rf_beats_ewma_in_seeds': sum(r['rf_cheaper_than_ewma'] for r in subset),
            'rf_beats_it_in_seeds': sum(r['rf_cheaper_than_it'] for r in subset),
            'rf_beats_fixed_in_seeds': sum(r['rf_cheaper_than_fixed'] for r in subset),
            'eligible_fraction_min': min(r['fraction_eligible'] for r in subset),
            'eligible_fraction_max': max(r['fraction_eligible'] for r in subset),
        })
    return output


def seed_aggregate(rows):
    output = []
    for seed in SEEDS:
        subset = [r for r in rows if r['seed'] == seed]
        sums = {name: sum(r[f'{name}_usd'] for r in subset) for name in POLICIES}
        r = {'seed': seed, 'windows': len(subset),
             **{f'{name}_usd': v for name, v in sums.items()},
             'rf_saving_vs_ewma_pct': 100*(sums['ewma']-sums['random_forest'])/sums['ewma'],
             'rf_saving_vs_it_pct': 100*(sums['intelligent']-sums['random_forest'])/sums['intelligent'],
             'rf_cheaper_than_ewma_windows': sum(row['rf_cheaper_than_ewma'] for row in subset),
             'rf_cheaper_than_it_windows': sum(row['rf_cheaper_than_it'] for row in subset),
             'rf_cheaper_than_fixed_windows': sum(row['rf_cheaper_than_fixed'] for row in subset)}
        output.append(r)
    return output


def run(out, seeds=SEEDS, windows=WINDOWS):
    checked_windows(windows)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    model_by_year = {}
    for year in sorted({int(s[:4])-1 for s in windows}):
        model_by_year[year], _ = load_year_training(year)
        print('Trained', year, flush=True)
    rows = []
    for window in windows:
        objects0, reads, meta0 = load_real_cohort(DEFAULT_EVENTS, DEFAULT_OBJECTS, window, DURATION, 90)
        object_ids0 = [o.id for o in objects0]
        expected_for_window = online_forecast_rates(reads, model_by_year[int(window[:4]) - 1])
        print('Window', window, 'objects', len(objects0), 'accesses', meta0['evaluation_selected_events'], flush=True)
        for seed in seeds:
            objects, other_reads, meta = load_real_cohort(
                DEFAULT_EVENTS, DEFAULT_OBJECTS, window, DURATION, 90,
                size_seed=seed, ibm_sizes_path=DEFAULT_IBM)
            assert [o.id for o in objects] == object_ids0
            assert other_reads == reads
            row = calc_row(objects, reads, expected_for_window, seed, window, meta)
            rows.append(row)
            print('  size seed', seed, 'rf vs ewma %+6.2f%%' % row['rf_saving_vs_ewma_pct'],
                  'rf vs IT %+6.2f%%' % row['rf_saving_vs_it_pct'], flush=True)
    write_rows(out / 'size_seed_window_results.csv', rows)
    by_window = aggregate(rows)
    write_rows(out / 'size_seed_window_summary.csv', by_window)
    by_seed = seed_aggregate(rows)
    write_rows(out / 'size_seed_aggregate.csv', by_seed)
    info = {
        'size_seeds': list(seeds), 'windows': list(windows),
        'model_trains': 'preceding calendar year',
        'forecasts': 'held constant for all size seeds within each access window',
        'size_assignment': 'independent draws of IBM sample sizes for each fixed object ID',
        'leakage': 'no observed future accesses in predictions or policy selection',
        'billing': 'illustrative; controller and infrastructure fees excluded',
        'cross_window_aggregation': 'sum of separate cohort simulations, not an AWS invoice or statistical independence claim',
    }
    (out / 'experiment_setup.json').write_text(json.dumps(info, indent=2))
    return rows, by_window, by_seed


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=HERE / 'results' / 'size_sensitivity')
    args = p.parse_args()
    _, by_window, by_seed = run(args.output)
    print('WINDOW SUMMARY', json.dumps(by_window, indent=2))
    print('SEED AGGREGATES', json.dumps(by_seed, indent=2))
