"""Compare causal EWMA, dual EWMA, and burst-aware forecasts and tiering cost.

Results are simulated, not AWS bills. The same multi-class decision model and
price parameters are used for each predictor. All models see the same access
sequence, and the stored online predictions never see the day being forecast.

Example: py evaluate_predictors.py
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from access_prediction import AccessHistory, MODELS, observe_day, predict_rate
from multiclass_policy import MultiConfig, simulate_multiclass
from real_trace import DEFAULT_EVENTS, DEFAULT_OBJECTS, DEFAULT_IBM, load_real_cohort
from simulator import SCENARIOS, generate, simulate, write_csv

ROOT = Path(__file__).resolve().parent


def score_predictions(reads, *, models=MODELS, horizon=30, anchor_start=30, anchor_step=30):
    """Score forecasts after observations; future labels are ONLY used for scoring.

    Calculate at fixed anchor days >= 30 to avoid warmup artifacts, and only
    when a complete horizon is available. Each object/anchor contributes once.
    """
    if len(reads) < horizon + anchor_start:
        raise ValueError('Trace too short for evaluation')
    n = len(reads[0])
    if any(len(row) != n for row in reads):
        raise ValueError('Inconsistent trace shape')
    anchors = set(range(anchor_start, len(reads) - horizon + 1, anchor_step))
    state = [AccessHistory() for _ in range(n)]
    sums = {model: defaultdict(float) for model in models}
    for day, row in enumerate(reads):
        if day in anchors:
            # Ground truth from following 30 days is NOT passed to the models.
            truth = [0] * n
            for later in reads[day:day+horizon]:
                for i, count in enumerate(later):
                    truth[i] += count
            for i in range(n):
                for model in models:
                    predicted = predict_rate(state[i], model) * horizon
                    err = predicted - truth[i]
                    d = sums[model]
                    d['absolute_error'] += abs(err)
                    d['squared_error'] += err * err
                    d['underprediction'] += max(0, -err)
                    d['overprediction'] += max(0, err)
                    d['n_forecasts'] += 1
        for i, count in enumerate(row):
            observe_day(state[i], day, count)
    rows = []
    for model in models:
        s = sums[model]
        n_forecasts = int(s['n_forecasts'])
        rows.append({'model': model, 'forecast_horizon_days': horizon,
                     'n_forecasts': n_forecasts, 'n_anchors': len(anchors),
                     'mae_accesses': s['absolute_error']/n_forecasts,
                     'rmse_accesses': (s['squared_error']/n_forecasts)**0.5,
                     'mean_underprediction_reads': s['underprediction']/n_forecasts,
                     'mean_overprediction_reads': s['overprediction']/n_forecasts})
    return rows


def compare_cost(objects, reads):
    intelligent = simulate(objects, reads, 'intelligent')['total_usd']
    fixed = simulate_multiclass(objects, reads, mode='fixed_glacier30')['total_usd']
    records = []
    for mode in MODELS:
        report = simulate_multiclass(objects, reads,
            config=MultiConfig(prediction_model=mode))
        records.append({'model': mode, 'total_usd': report['total_usd'],
                        'intelligent_usd': intelligent,
                        'fixed_glacier30_usd': fixed,
                        'savings_vs_intelligent_pct':
                            100*(intelligent-report['total_usd'])/intelligent,
                        'moves': report['moves'],
                        'retrieval_usd': report['costs'].get('retrieval', 0.),
                        'migration_usd': report['costs'].get('migration', 0.),
                        'minimum_duration_usd': report['costs'].get('minimum_duration', 0.),
                        'storage_usd': report['costs'].get('storage', 0.)})
    return records


def run(output):
    output.mkdir(exist_ok=True, parents=True)
    result = []
    metric = []
    # Synthetic seeds reused as exploratory comparisons, not unseen test data.
    for scenario in SCENARIOS:
        scenario_cost = []
        for seed in (17, 29, 43, 71, 101):
            objects, reads = generate(scenario, seed=seed, days=180, n=240)
            for row in compare_cost(objects, reads):
                scenario_cost.append({'scenario': scenario, 'seed': seed,
                                      'n_objects': len(objects),
                                      'observed_accesses': sum(sum(day) for day in reads),
                                      **row})
            for h in (30, 90):
                metric += [{'source': 'synthetic', 'scenario': scenario,
                                'seed': seed, **row}
                               for row in score_predictions(reads, horizon=h)]
        result += [{'source': 'synthetic', **row} for row in scenario_cost]
    summary = []
    for scenario in SCENARIOS:
        for model in MODELS:
            a = [r for r in result if r.get('scenario') == scenario
                 and r['model'] == model]
            base_by_seed = {r['seed']: r['total_usd'] for r in result
                            if r.get('scenario') == scenario and r['model']=='ewma'}
            paired = [100*(base_by_seed[r['seed']] - r['total_usd'])/
                      base_by_seed[r['seed']] for r in a]
            half_width = 2.776 * stdev(paired)/len(paired)**.5
            summary.append({'source': 'synthetic', 'scenario': scenario,
                            'model': model, 'n_seeds': len(a),
                            'mean_total_usd': mean(r['total_usd'] for r in a),
                            'mean_savings_vs_intelligent_pct':
                                mean(r['savings_vs_intelligent_pct'] for r in a),
                            'mean_moves': mean(r['moves'] for r in a),
                            'mean_savings_vs_ewma_pct': mean(paired),
                            'ci95_savings_vs_ewma_halfwidth_pp': half_width})
    # Independent calendar windows. Cohorts are selected using only the preceding
    # 90 days, reinitialized at day 0; do not interpret these as actual lifetimes.
    for start in ('2019-01-01', '2020-01-01', '2021-01-01', '2022-01-01'):
        objects, reads, meta = load_real_cohort(
            DEFAULT_EVENTS, DEFAULT_OBJECTS, start, 180, 90,
            None, DEFAULT_IBM)
        for row in compare_cost(objects, reads):
            result.append({'source': 'clue_ibm', 'scenario': start, 'seed': 5144,
                           'n_objects': len(objects),
                           'observed_accesses': meta['evaluation_selected_events'],
                           **row})
        for h in (30, 90):
            metric += [{'source': 'clue_ibm', 'scenario': start, 'seed': 5144, **row}
                       for row in score_predictions(reads, horizon=h)]
    write_csv(output/'policy_costs_all.csv', result)
    write_csv(output/'synthetic_cost_summary.csv', summary)
    write_csv(output/'forecast_quality.csv', metric)
    quality_summary = []
    for scenario in SCENARIOS:
        for horizon in (30, 90):
            for model in MODELS:
                a = [r for r in metric if r['source']=='synthetic'
                     and r['scenario']==scenario and r['model']==model
                     and r['forecast_horizon_days']==horizon]
                quality_summary.append({'scenario':scenario, 'horizon_days':horizon,
                                        'model':model, 'n_seeds':len(a),
                                        'mean_mae_accesses':mean(r['mae_accesses'] for r in a),
                                        'mean_rmse_accesses':mean(r['rmse_accesses'] for r in a)})
    write_csv(output/'synthetic_forecast_quality_summary.csv',quality_summary)
    (output/'experiment_setup.json').write_text(json.dumps({
        'forecast_models': list(MODELS),
        'fast_alpha': 0.2, 'slow_alpha': 0.02,
        'burst_episode_rule': '2+ accesses in first 7 days of episode; >10 days since prior read starts a new episode; slow EWMA enabled at 2 observed burst episodes',
        'forecast_quality_metric_horizon_days': [30, 90],
        'tiering_cost_planning_horizon_days': 90,
        'forecast_quality_anchors': '30-day forecast anchors 30,60,90,120,150; 90-day forecast anchors 30,60,90',
        'models_share_all_other_policy_parameters': True,
        '2019_2020_2021': 'Exploratory real periods; preliminary inspection before final run',
        '2022': 'Additional future calendar slice; no parameter tuning against its results',
        'CLUE_limitations': 'Sizes assigned from IBM; fixed cohort and object lifetime; observed file accesses are not AWS GET bills',
        'cost_status': 'Illustrative simulation, not validated AWS invoices',
    }, indent=2), encoding='utf-8')
    print('\nSYNTHETIC (five seeds, mean cost):')
    for s in SCENARIOS:
        print(s, {r['model']:round(r['mean_total_usd'],4) for r in summary if r['scenario']==s})
    print('\nCLUE + IBM (180-day evaluation windows):')
    for start in ('2019-01-01','2020-01-01','2021-01-01','2022-01-01'):
        a = [r for r in result if r.get('scenario')==start]
        print(start, 'objects', a[0]['n_objects'], 'accesses',a[0]['observed_accesses'],
              {r['model']:round(r['total_usd'],5) for r in a})
    for horizon in (30, 90):
        print(f'\nQUALITY (CLUE MAE of next-{horizon}-day access count):')
        for start in ('2019-01-01','2020-01-01','2021-01-01','2022-01-01'):
            a=[r for r in metric if r['scenario']==start and r['forecast_horizon_days']==horizon]
            print(start,{r['model']:round(r['mae_accesses'],4) for r in a})
    print('\nSaved to',output)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results'/'prediction')
    args=p.parse_args()
    run(args.output)
