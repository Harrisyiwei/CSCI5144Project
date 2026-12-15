"""Reproducible Random-Forest-vs-EWMA cost/forecast comparison.

Real: train CLUE Jan-Dec 2018; evaluate Jan-Jun 2019 as a development
window; report Jan-Jun 2020/2021/2022 as later chronological evaluation.
2019-2022 had been examined for EWMA experiments, so these periods should
NOT be described as untouched test data for the overall research project.

Synthetic: train on independent seeds 201-204, evaluate on seeds 701, 709, 719, 727, 733.
All future-day labels stay inside the earlier training traces. All downstream
storage-policy parameters and AWS-like price assumptions are identical.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np

from access_prediction import MODELS
from evaluate_predictors import score_predictions
from ml_access import (FEATURE_NAMES, build_training_examples, fit_forest,
                       online_forecast_rates, scored_forecasts)
from multiclass_policy import MultiConfig, simulate_multiclass
from real_trace import DEFAULT_EVENTS, DEFAULT_OBJECTS, DEFAULT_IBM, load_real_cohort
from simulator import SCENARIOS, generate, simulate, write_csv

HERE = Path(__file__).resolve().parent
FOREST_PARAMS = dict(random_state=5144, n_estimators=50, max_depth=9,
                     min_samples_leaf=12, horizon=90)


def train_synthetic():
    from sklearn.ensemble import RandomForestRegressor
    Xs,ys=[],[]
    for scenario in SCENARIOS:
        for seed in (201,202,203,204):
            _,reads=generate(scenario,seed=seed,days=240,n=240)
            X,y,_=build_training_examples(reads,horizon=90)
            Xs.append(X);ys.append(y)
    X=np.vstack(Xs); y=np.concatenate(ys)
    kwargs={k:v for k,v in FOREST_PARAMS.items() if k!='horizon'}
    rf=RandomForestRegressor(**kwargs,n_jobs=-1)
    rf.fit(X,y)
    return rf,{'train_rows':len(y), 'training_seed_count':4,
               'training_scenarios':list(SCENARIOS),'training_seeds':[201,202,203,204],
               'mean_daily_reads_target':float(y.mean())}


def run_cost_and_quality(objects, reads, model, *, name, source, scenario, seed=5144):
    rates=online_forecast_rates(reads,model)
    comparisons={
        'ewma': simulate_multiclass(objects,reads,config=MultiConfig(prediction_model='ewma')),
        'burst_aware': simulate_multiclass(objects,reads,config=MultiConfig(prediction_model='burst_aware')),
        'random_forest': simulate_multiclass(objects,reads,forecast_rates=rates),
        'intelligent': simulate(objects,reads,'intelligent'),
        'fixed_glacier30': simulate_multiclass(objects,reads,mode='fixed_glacier30'),
    }
    baseline=comparisons['ewma']['total_usd']
    it=comparisons['intelligent']['total_usd']
    cost_rows=[]
    for method, report in comparisons.items():
        v=report['total_usd']
        cost_rows.append({'source':source,'scenario':scenario,'seed':seed,
                          'policy':method,'objects':len(objects),'days':len(reads),
                          'accesses':sum(sum(r) for r in reads),
                          'total_usd':v,
                          'pct_saving_vs_ewma':100*(baseline-v)/baseline,
                          'pct_saving_vs_it':100*(it-v)/it,
                          'moves':report['moves'],
                          **{f'cost_{k}':report['costs'].get(k,0.) for k in
                             ('storage','get','retrieval','migration','minimum_duration',
                              'monitoring','controller','initial_put')}})
    quality_rows=[]
    for horizon in (30,90):
        for row in score_predictions(reads,horizon=horizon,
                                     models=('ewma','burst_aware')):
            quality_rows.append({'source':source,'scenario':scenario,'seed':seed,**row})
        row=scored_forecasts(reads,model,horizon=horizon)
        row['mean_underprediction_reads']=row.pop('underpredicted_reads')
        row['mean_overprediction_reads']=row.pop('overpredicted_reads')
        quality_rows.append({'source':source,'scenario':scenario,'seed':seed,
                             'model':'random_forest',**row,
                             'mean_underprediction_reads':row.get('mean_underprediction_reads', 0.),
                             'mean_overprediction_reads':row.get('mean_overprediction_reads', 0.)})
    return cost_rows,quality_rows


def run(out, *, include_synthetic=True, include_real=True, real_years=(2019,2020,2021,2022)):
    out.mkdir(parents=True,exist_ok=True)
    costs=[];scores=[];metadata={'forest':FOREST_PARAMS,'feature_names':FEATURE_NAMES,
        'prediction_target':'expected accesses per day in the following 90 days',
        'forest_training_target_horizon_days':90,
        'training_labels':'future reads from historical TRAINING period only',
        'inference':'one feature vector per object and day, formed before the current day is observed',
        'synthetic_policy_test_seeds':[701,709,719,727,733],
        'real_model_training':'2018-01-01 through 2018-12-31; 365d cohort replay with prior 90d selection',
        'real_development':'2019-01-01 to 2019-06-29 (180d)',
        'real_later_evaluation':['2020-01-01','2021-01-01','2022-01-01'],
        'not_pristine_unseen':'2019-2022 periods were previously viewed in earlier EWMA studies',
        'cost_model':'Previously documented illustrative AWS-like simulation; no cost of training, feature tracking, logging, or ML inference included',
        'CLUE_sizes':'IBM-assigned; not linked measured sizes',
        'CLUE_lifetime':'All selected objects reinitialized in Standard and held for the evaluation duration',
        'model_hyperparameters':'Fixed before evaluation; no tuning on evaluation windows',
    }
    if include_real:
        o,r,meta=load_real_cohort(DEFAULT_EVENTS,DEFAULT_OBJECTS,'2018-01-01',365,90,None,DEFAULT_IBM)
        rf, train_info=fit_forest(r,**FOREST_PARAMS)
        metadata['real_forest_training']={**train_info,'objects':len(o),
            'observed_accesses':meta['evaluation_selected_events']}
        metadata['real_feature_importance']={name:round(float(imp),6) for name,imp in
                  zip(FEATURE_NAMES,rf.feature_importances_)}
        print('REAL TRAIN 2018:',metadata['real_forest_training'],flush=True)
        for year in real_years:
            start=f'{year}-01-01'
            objects,reads,meta=load_real_cohort(DEFAULT_EVENTS,DEFAULT_OBJECTS,start,180,90,None,DEFAULT_IBM)
            cr,qr=run_cost_and_quality(objects,reads,rf,name='RF trained 2018',source='clue_ibm',scenario=start)
            costs+=cr; scores+=qr
            print('REAL',start,'objects',len(objects),
                  {x['policy']:round(x['total_usd'],6) for x in cr},flush=True)
    if include_synthetic:
        rf,train_info=train_synthetic()
        metadata['synthetic_forest_training']=train_info
        metadata['synthetic_feature_importance']={name:round(float(imp),6) for name,imp in
                  zip(FEATURE_NAMES,rf.feature_importances_)}
        print('SYNTHETIC TRAIN',train_info,flush=True)
        for scenario in SCENARIOS:
            for seed in (701,709,719,727,733):
                objects,reads=generate(scenario,seed=seed,days=180,n=240)
                cr,qr=run_cost_and_quality(objects,reads,rf,name='RF trained on 201-204',
                                           source='synthetic',scenario=scenario,seed=seed)
                costs+=cr; scores+=qr
            vals={pol:mean(x['total_usd'] for x in costs if x['source']=='synthetic'
                          and x['scenario']==scenario and x['policy']==pol)
                  for pol in ('ewma','burst_aware','random_forest','intelligent','fixed_glacier30')}
            print('SYNTH',scenario,{k:round(v,5) for k,v in vals.items()},flush=True)
    if costs:
        write_csv(out/'ml_policy_costs.csv',costs)
    if scores:
        # Use consistent column names across ML and baseline scores.
        write_csv(out/'ml_forecast_accuracy.csv',scores)
    (out/'ml_experiment_setup.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return costs,scores,metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results'/'ml')
    parser.add_argument('--real-only',action='store_true')
    parser.add_argument('--synthetic-only',action='store_true')
    args=parser.parse_args()
    if args.real_only and args.synthetic_only:
        parser.error('Choose at most one of --real-only and --synthetic-only')
    run(args.output,include_real=not args.synthetic_only,
        include_synthetic=not args.real_only)
