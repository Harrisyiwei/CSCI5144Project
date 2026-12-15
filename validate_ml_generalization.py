"""Time-respecting CLUE replay and compute-overhead audit for the final report.

Run: python validate_ml_generalization.py
     python validate_ml_generalization.py --output results/ml_validation

The main comparison keeps identical cohorts, accesses, sizes, policy rules, and
cost rates within each 180-day window. Only the access predictor changes.
Two distinct ML strategies: a fixed model trained on 2018, and an annually
retrained model trained on the ENTIRE PREVIOUS calendar year.

Timers measure this Python implementation on the executing machine, NOT AWS
billing, an optimized production service, or a lifecycle-controller SLA.
"""
import argparse
import csv
from datetime import date, timedelta
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from ml_access import online_forecast_rates
from multiclass_policy import MultiConfig, simulate_multiclass
from real_trace import DEFAULT_EVENTS, DEFAULT_OBJECTS, DEFAULT_IBM, load_real_cohort
from run_ml_experiments import FOREST_PARAMS
from ml_access import fit_forest
from simulator import simulate

HERE = Path(__file__).resolve().parent
WINDOWS = ('2019-01-01', '2019-07-01', '2020-01-01', '2020-07-01',
           '2021-01-01', '2021-07-01', '2022-01-01')
DURATION = 180


def checked_windows(starts, duration=DURATION):
    """Prohibit windows that overlap or extend past the sampled CLUE history."""
    dts = [date.fromisoformat(s) for s in starts]
    if not dts or len(dts) != len(set(dts)) or dts != sorted(dts):
        raise ValueError('window starts must be unique and increasing')
    if duration < 120 or any(a + timedelta(days=duration) > b
                             for a, b in zip(dts, dts[1:])):
        raise ValueError('windows must be nonoverlapping, >=120 days')
    if dts[0] < date(2019, 1, 1) or dts[-1] + timedelta(days=duration) > date(2022, 9, 29):
        raise ValueError('window outside supported real-trace evaluation period')
    return dts


def write_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TimedModel:
    """Measure actual RandomForestRegressor.predict time separately from feature setup."""
    def __init__(self, model):
        self.model = model
        self.predict_seconds = 0.
        self.predict_rows = 0
        self.predict_calls = 0

    def predict(self, X):
        t = perf_counter()
        result = self.model.predict(X)
        self.predict_seconds += perf_counter() - t
        self.predict_rows += len(X)
        self.predict_calls += 1
        return result


def measured_rf_forecast(reads, model):
    proxy = TimedModel(model)
    t0 = perf_counter()
    rates = online_forecast_rates(reads, proxy)
    total = perf_counter() - t0
    return rates, {'forecast_seconds': total,
                   'feature_and_batch_seconds': max(0., total - proxy.predict_seconds),
                   'predict_seconds': proxy.predict_seconds,
                   'predict_calls': proxy.predict_calls,
                   'prediction_rows': proxy.predict_rows}


def measured_vectorized_ewma(reads):
    """Minimal EWMA feature calculation, not policy runtime.

    Vectorized past-only benchmark deliberately excludes all transition/cost
    operations. It is a lower bound for an efficient EWMA-only predictor.
    """
    counts = np.asarray(reads, dtype=np.float64)
    if counts.ndim != 2 or len(counts) == 0:
        raise ValueError('reads must be nonempty day x object matrix')
    t = perf_counter()
    state = np.zeros(counts.shape[1], dtype=np.float64)
    for row in counts:
        # A start-of-day prediction uses state BEFORE today's reads.
        state = 0.2 * row + 0.8 * state
    elapsed = perf_counter() - t
    return elapsed


def load_year_training(year, size_seed=None):
    """Historical train trace labels do not extend beyond year-end."""
    start = f'{year}-01-01'
    data_start = date(year,1,1)
    days = (date(year+1,1,1) - data_start).days
    objects, reads, meta = load_real_cohort(
        DEFAULT_EVENTS, DEFAULT_OBJECTS, start, days, 90, size_seed, DEFAULT_IBM)
    t0 = perf_counter()
    rf, train = fit_forest(reads, **FOREST_PARAMS)
    seconds = perf_counter() - t0
    return rf, {'training_year':year,'training_start':start,
                'training_end_exclusive': f'{year+1}-01-01',
                'objects':len(objects),'access_events':meta['evaluation_selected_events'],
                'fit_seconds':seconds, **{k:v for k,v in train.items() if k != 'training_anchors'},
                'train_anchor_count':len(train['training_anchors'])}


def plot_results(rows, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = [r['start_date'][:4]+'-'+('H1' if r['start_date'][5:7]=='01' else 'H2') for r in rows]
    x=np.arange(len(rows)); w=0.19
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for offset,key,label in ((-1.5,'ewma_usd','EWMA'),(-0.5,'rf_fixed_2018_usd','RF fixed 2018'),
                             (0.5,'rf_annual_retrain_usd','RF previous year'),
                             (1.5,'intelligent_usd','Intelligent-Tiering')):
        ax.bar(x+offset*w,[r[key] for r in rows],width=w,label=label)
    ax.set_xticks(x,names);ax.set_ylabel('Modeled cohort cost (USD)')
    ax.set_title('Chronological CLUE cohorts: same access and sizes per comparison')
    ax.legend(ncol=2,fontsize=9,frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'chronological_policy_costs.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.4,4.5),layout='constrained')
    ax.axhline(0,color='black',lw=.8)
    ax.plot(x,[r['rf_fixed_saving_pct'] for r in rows],'o-',label='RF fixed 2018')
    ax.plot(x,[r['rf_annual_saving_pct'] for r in rows],'s-',label='RF trained previous year')
    ax.set_xticks(x,names);ax.set_ylabel('Saving vs EWMA (%)')
    ax.set_title('Positive values = Random Forest cheaper than EWMA')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'chronological_savings.png',dpi=180);plt.close(fig)


def run(out, starts=WINDOWS):
    checked_windows(starts)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    models={}; train_rows=[]; summary=[]; timings=[]; costs=[]
    for year in (2018, *sorted({int(start[:4])-1 for start in starts})):
        if year not in models:
            print('TRAIN',year,flush=True)
            models[year], tr=load_year_training(year)
            train_rows.append(tr)
            print('    ',tr['train_rows'],'rows',f"{tr['fit_seconds']:.3f}s",flush=True)
    for start in starts:
        year=int(start[:4]); training_year=year-1
        t0=perf_counter()
        objects,reads,meta=load_real_cohort(DEFAULT_EVENTS,DEFAULT_OBJECTS,
                                            start,DURATION,90,None,DEFAULT_IBM)
        load_s=perf_counter()-t0
        n=len(objects); ndays=len(reads); object_days=n*ndays
        ewma_pred_s=measured_vectorized_ewma(reads)
        t=perf_counter(); a=simulate_multiclass(objects,reads,config=MultiConfig(prediction_model='ewma'))
        ewma_policy_s=perf_counter()-t
        rf_fixed_rates,fixed_profile=measured_rf_forecast(reads,models[2018])
        t=perf_counter(); b=simulate_multiclass(objects,reads,forecast_rates=rf_fixed_rates)
        fixed_policy_s=perf_counter()-t
        if training_year == 2018:
            c=b; rolling_profile=fixed_profile
            rolling_policy_s=fixed_policy_s
        else:
            rf_roll_rates,rolling_profile=measured_rf_forecast(reads,models[training_year])
            t=perf_counter(); c=simulate_multiclass(objects,reads,forecast_rates=rf_roll_rates)
            rolling_policy_s=perf_counter()-t
        t=perf_counter(); it=simulate(objects,reads,'intelligent')
        it_policy_s=perf_counter()-t
        t=perf_counter(); glacier=simulate_multiclass(objects,reads,mode='fixed_glacier30')
        glacier_policy_s=perf_counter()-t
        ewma=a['total_usd'];fixed=b['total_usd'];rolling=c['total_usd'];it_cost=it['total_usd']
        current={'start_date':start,'end_exclusive':(date.fromisoformat(start)+timedelta(days=DURATION)).isoformat(),
            'training_year_annual':training_year,'objects':n,'days':ndays,
            'observed_events':meta['evaluation_selected_events'],'object_days':object_days,
            'ewma_usd':ewma,'rf_fixed_2018_usd':fixed,'rf_annual_retrain_usd':rolling,
            'intelligent_usd':it_cost,'fixed_glacier30_usd':glacier['total_usd'],
            'rf_fixed_saving_pct':100*(ewma-fixed)/ewma,
            'rf_annual_saving_pct':100*(ewma-rolling)/ewma,
            'rf_annual_saving_vs_it_pct':100*(it_cost-rolling)/it_cost,
            'rf_fixed_break_even_extra_usd_per_1000_object_months':
               1000*(ewma-fixed)/(object_days/30),
            'rf_annual_break_even_extra_usd_per_1000_object_months':
               1000*(ewma-rolling)/(object_days/30),
            'ewma_moves':a['moves'],'rf_fixed_moves':b['moves'],'rf_annual_moves':c['moves'],
            'fixed_glacier30_moves':glacier['moves'],
            'rf_fixed_retrieval_usd':b['costs'].get('retrieval',0.),
            'rf_annual_retrieval_usd':c['costs'].get('retrieval',0.),
            'ewma_retrieval_usd':a['costs'].get('retrieval',0.)}
        summary.append(current)
        for name,report in [('ewma',a),('rf_fixed_2018',b),('rf_annual_retrain',c),('intelligent',it),('fixed_glacier30',glacier)]:
            costs.append({'start_date':start,'policy':name,'total_usd':report['total_usd'],
                          'moves':report['moves'], **{f'cost_{k}':report['costs'].get(k,0.) for k in
                              ('storage','get','retrieval','migration','minimum_duration','monitoring','controller','initial_put')}})
        row={'start_date':start,'objects':n,'days':ndays,'object_days':object_days,
            'load_seconds':load_s,'ewma_vectorized_feature_seconds':ewma_pred_s,
            'ewma_policy_seconds':ewma_policy_s,
            'fixed_rf_feature_seconds':fixed_profile['feature_and_batch_seconds'],
            'fixed_rf_predict_seconds':fixed_profile['predict_seconds'],
            'fixed_rf_forecast_seconds':fixed_profile['forecast_seconds'],
            'fixed_rf_policy_seconds':fixed_policy_s,
            'rolling_rf_feature_seconds':rolling_profile['feature_and_batch_seconds'],
            'rolling_rf_predict_seconds':rolling_profile['predict_seconds'],
            'rolling_rf_forecast_seconds':rolling_profile['forecast_seconds'],
            'rolling_rf_policy_seconds':rolling_policy_s,
            'it_policy_seconds':it_policy_s,'glacier_policy_seconds':glacier_policy_s,
            'model_predict_rows':fixed_profile['prediction_rows'],
            'model_predict_calls':fixed_profile['predict_calls']}
        timings.append(row)
        print('EVAL',start,'n',n,'EWMA',round(ewma,5),'RF-fixed',round(fixed,5),
              'RF-annual',round(rolling,5),'IT',round(it_cost,5),
              'fixed Glacier',round(glacier['total_usd'],5),
              'annual saving %',round(current['rf_annual_saving_pct'],2),flush=True)
    write_rows(out/'chronological_summary.csv',summary)
    write_rows(out/'training_overhead.csv',train_rows)
    write_rows(out/'compute_timing.csv',timings)
    write_rows(out/'chronological_cost_components.csv',costs)
    config={'windows':list(starts),'window_duration_days':DURATION,
            'python_version':platform.python_version(),
            'system':platform.system(), 'machine':platform.machine(),
            'numpy_version':np.__version__,
            'model_training_year_for_fixed':2018,
            'annual_model_training_year':'calendar year immediately preceding window',
            'model_params':FOREST_PARAMS,
            'training':'Training examples and future labels entirely inside each prior calendar year.',
            'inference':'All features are observed before the evaluated day; no future reads used.',
            'cohort':'Prior 90-day accessed IDs, starts fresh in Standard, persists for 180d.',
            'comparison':'All policies see identical simulated objects/sizes/accesses in each window.',
            'machine_timings':'Wall-clock of local Python; includes overhead/runtime, but not production infrastructure or AWS bills.',
            'ewma_vectorized_feature_seconds':'Simple vectorized past-only EWMA computational lower-bound; no simulator or features/costs.',
            'rf_forecast_seconds':'Past-only full 12-feature construction+batch model.predict; excludes policy and cohort loading.',
            'training_overhead':'model construction and fit, including label generation; training dataset loading reported separately.',
            'savings_exclude_ml_overhead':'Costs in summary are policy simulation only; do not claim net AWS saving.',
            'break_even_extra_usd_per_1000_object_months':'(EWMA bill - RF bill) divided by object-months, times 1000. This is budget before ML overhead; negative means no budget.',
            'data_limitations':'CLUE access timestamps; IBM independently assigned sizes; fixed retention; simplified AWS-like billing; full GET assumption.',
            'holdout_warning':'Exploratory; some years have been examined in earlier project iterations. Evaluation windows within this script are non-overlapping.'}
    (out/'validation_setup.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    plot_results(summary,out)
    return summary,train_rows,timings


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results'/'ml_validation')
    parser.add_argument('--starts',nargs='+',default=list(WINDOWS),
                        help='Non-overlapping 180-day starts, earliest 2019, latest Jan 2022')
    args=parser.parse_args()
    run(args.output,args.starts)
