"""Regenerate paper-ready cost summary and figures from the ML experiment CSV.

Run after: py run_ml_experiments.py
Usage: py summarize_ml_results.py
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'ml'


def load_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    if not rows:
        raise ValueError('No rows to write')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize():
    costs = load_rows(RESULTS / 'ml_policy_costs.csv')
    quality = load_rows(RESULTS / 'ml_forecast_accuracy.csv')
    groups = defaultdict(lambda: defaultdict(list))
    accur = defaultdict(lambda: defaultdict(list))
    for r in costs:
        groups[(r['source'], r['scenario'])][r['policy']].append((r['seed'], float(r['total_usd'])))
    for r in quality:
        if int(r['forecast_horizon_days']) == 90:
            accur[(r['source'], r['scenario'])][r['model']].append(float(r['mae_accesses']))
    summary = []
    for (source, scenario), policies in sorted(groups.items()):
        means = {k: mean(v for _, v in vals) for k, vals in policies.items()}
        ewma, ml, it = means['ewma'], means['random_forest'], means['intelligent']
        paired = {seed: val for seed, val in policies['ewma']}
        gains = [100 * (paired[seed]-val)/paired[seed]
                 for seed, val in policies['random_forest']]
        ci = 2.7764451051977987 * stdev(gains) / (len(gains)**0.5) if len(gains)==5 else ''
        summary.append({
            'source': source, 'scenario': scenario, 'n_seeds': len(gains),
            'ewma_usd': ewma,
            'burst_aware_usd': means['burst_aware'],
            'random_forest_usd': ml,
            'intelligent_tiering_usd': it,
            'fixed_glacier_day30_usd': means['fixed_glacier30'],
            'rf_savings_vs_ewma_pct': 100*(ewma-ml)/ewma,
            'rf_paired_mean_savings_vs_ewma_pct': mean(gains),
            'rf_paired_95ci_halfwidth_pp': ci,
            'rf_savings_vs_it_pct': 100*(it-ml)/it,
            'ewma_90day_mae_reads': mean(accur[(source, scenario)]['ewma']),
            'burst_aware_90day_mae_reads': mean(accur[(source, scenario)]['burst_aware']),
            'rf_90day_mae_reads': mean(accur[(source, scenario)]['random_forest']),
        })
    write_rows(RESULTS / 'ml_summary.csv', summary)
    return summary


def plots(summary):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed: CSV summary written, figures skipped')
        return
    order = ['hot','cold','bursty','cooling','mixed']
    rows = {x['scenario']: x for x in summary if x['source']=='synthetic'}
    xs = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(9.0, 4.6), constrained_layout=True)
    width = 0.24
    for j,(key,title) in enumerate((('ewma_usd','EWMA multiclass'),
                                    ('random_forest_usd','Random Forest multiclass'),
                                    ('intelligent_tiering_usd','Intelligent-Tiering'))):
        ax.bar([i+(j-1)*width for i in xs], [rows[s][key] for s in order],
               width=width, label=title)
    ax.set_xticks(xs, [s.capitalize() for s in order])
    ax.set_ylabel('Mean modeled total cost (USD)')
    ax.set_title('ML forecasting changes cost, but does not always win')
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(RESULTS/'ml_synthetic_costs.png', dpi=180)
    plt.close(fig)

    real = sorted([x for x in summary if x['source']=='clue_ibm'],
                  key=lambda r:r['scenario'])
    fig, ax = plt.subplots(figsize=(8.4,4.3), constrained_layout=True)
    labels = [r['scenario'][:4] for r in real]
    x = list(range(len(labels)))
    width = 0.27
    for i,(key,title) in enumerate((('ewma_usd','EWMA multiclass'),
                                    ('random_forest_usd','Random Forest multiclass'),
                                    ('intelligent_tiering_usd','Intelligent-Tiering'))):
        ax.bar([t+(i-1)*width for t in x], [r[key] for r in real],
               width, label=title)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Modeled total cost (USD)')
    ax.set_title('Separate CLUE cohorts: 180-day evaluation per year')
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(RESULTS/'ml_real_costs.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    summary = summarize()
    plots(summary)
    print(f'Wrote {len(summary)} summary rows and two figures to {RESULTS}')
