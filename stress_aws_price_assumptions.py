"""Explore how uncertain Glacier fees affect multi-class placement results.

Use as illustrative fee sensitivity, NOT a replacement for AWS Rate Card validation.
Keeps forecast features/model and access histories fixed for each scenario.
"""
from dataclasses import replace
from pathlib import Path
import argparse
import csv
import json

from ml_access import online_forecast_rates
from multiclass_policy import MultiConfig, MultiPrices, simulate_multiclass
from real_trace import DEFAULT_EVENTS, DEFAULT_OBJECTS, DEFAULT_IBM, load_real_cohort
from simulator import simulate
from validate_ml_generalization import load_year_training, write_rows

HERE = Path(__file__).resolve().parent
WINDOWS = ('2021-01-01',)
MULTIPLIERS = (0.5, 1.0, 2.0)

def run(output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    models={year: load_year_training(year)[0] for year in (2018,2020)}
    rows=[]
    for start in WINDOWS:
        objects,reads,meta=load_real_cohort(DEFAULT_EVENTS,DEFAULT_OBJECTS,start,180,90,
                                          size_seed=5144,ibm_sizes_path=DEFAULT_IBM)
        forecasts=online_forecast_rates(reads,models[int(start[:4])-1])
        it=simulate(objects,reads,'intelligent')['total_usd']
        for varied in ('glacier_retrieval','glacier_transition','glacier_storage'):
            for mult in MULTIPLIERS:
                price=MultiPrices()
                price=replace(price,**{varied:getattr(price,varied)*mult})
                ewma=simulate_multiclass(objects,reads,prices=price,
                                         config=MultiConfig(prediction_model='ewma'))['total_usd']
                rf=simulate_multiclass(objects,reads,prices=price,forecast_rates=forecasts)['total_usd']
                rows.append({'window':start,'rate_changed':varied,'multiplier':mult,
                             'ewma_usd':ewma,'rf_usd':rf,'it_usd':it,
                             'rf_saving_vs_ewma_pct':100*(ewma-rf)/ewma,
                             'rf_saving_vs_it_pct':100*(it-rf)/it,
                             'rf_beats_it':rf<it})
                print(start,varied,mult,'rf=',round(rf,6),'rf_vs_it=',round(100*(it-rf)/it,3),flush=True)
    write_rows(output/'fee_stress_results.csv',rows)
    (output/'setup.json').write_text(json.dumps({'windows':WINDOWS,'size_seed':5144,
                    'fee_multipliers':MULTIPLIERS,'one_fee_varied_at_a_time':True,
                    'model':'RF trained in immediately preceding year',
                    'note':'illustrative sensitivity, not a prediction of AWS price changes'},indent=2))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results'/'fee_stress')
    a=p.parse_args();run(a.output)
