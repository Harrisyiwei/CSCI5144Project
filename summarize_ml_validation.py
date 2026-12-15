"""Rebuild a concise, reproducible final-paper validation report from raw CSVs.

Run after: python validate_ml_generalization.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'/'ml_validation'


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def report():
    rows=read_csv(DATA/'chronological_summary.csv')
    fits=read_csv(DATA/'training_overhead.csv')
    bench=read_csv(DATA/'compute_timing.csv')
    num=lambda d,key:float(d[key])
    ewma=sum(num(d,'ewma_usd') for d in rows)
    rf=sum(num(d,'rf_annual_retrain_usd') for d in rows)
    it=sum(num(d,'intelligent_usd') for d in rows)
    glacier=sum(num(d,'fixed_glacier30_usd') for d in rows)
    months=sum(num(d,'object_days')/30 for d in rows)
    delta=ewma-rf
    win=sum(num(d,'rf_annual_saving_pct')>0 for d in rows)
    training_s=sum(num(d,'fit_seconds') for d in fits)
    ml_forecast_s=sum(num(d,'rolling_rf_forecast_seconds') for d in bench)
    ml_feature_s=sum(num(d,'rolling_rf_feature_seconds') for d in bench)
    ml_predict_s=sum(num(d,'rolling_rf_predict_seconds') for d in bench)
    ewma_vector_s=sum(num(d,'ewma_vectorized_feature_seconds') for d in bench)
    ewma_policy_s=sum(num(d,'ewma_policy_seconds') for d in bench)
    rf_policy_s=sum(num(d,'rolling_rf_policy_seconds') for d in bench)
    n_preds=sum(int(d['model_predict_rows']) for d in bench)
    format_usd=lambda v:f'${v:.4f}'
    lines=[
        '# Additional validation: chronological generalization and computation', '',
        '**Status:** exploratory, simulated, not actual AWS bills. All four midterm policies and the multi-class cost rules remain unchanged.', '',
        '## Research objective', '',
        'Test whether the learned Random Forest access predictor provides savings over the original EWMA predictor',
        'on later calendar periods and whether retraining and prediction overhead could outweigh those savings.', '',
        '## Study design', '',
        '- Real workload: CLUE-LDS observed access timestamps; independently assigned object sizes sampled from IBM.',
        '- Seven **non-overlapping** 180-day windows beginning in January and July from 2019 to early 2022.',
        '- Each window independently selects objects with observed accesses in the preceding 90 days;',
        '  each selected object is reinitialized in Standard and assumed to persist for the full period.',
        '- Compare EWMA, Random Forest trained once on 2018, and Random Forest trained on the **entire preceding calendar year**.',
        '- All three variants share identical storage classes, cost rules, window objects, and access events.',
        '- Include modeled Intelligent-Tiering and simple fixed Glacier Instant Retrieval after 30 days as stronger baselines.',
        '- All training samples and their 90-day future labels lie entirely inside the *prior training year*;',
        '  each evaluation prediction sees only data from previous completed days.',
        '- Fixed RF hyperparameters: 50 trees, max depth 9, min leaf 12, random seed 5144, training-label horizon 90 days.',
        '- No hyperparameters were tuned specifically to these windows. **However, earlier project iterations examined some of these years**, so this is not a pristine project-level test set.', '',
        '## Chronological cost results', '',
        '| Evaluation start | Objects | EWMA | RF (trained 2018) | RF (previous year) | IT | Fixed Glacier 30d | RF annual saving vs EWMA |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(f"| {r['start_date']} | {int(r['objects']):,} | {format_usd(num(r,'ewma_usd'))} | "
                     f"{format_usd(num(r,'rf_fixed_2018_usd'))} | {format_usd(num(r,'rf_annual_retrain_usd'))} | "
                     f"{format_usd(num(r,'intelligent_usd'))} | {format_usd(num(r,'fixed_glacier30_usd'))} | "
                     f"{num(r,'rf_annual_saving_pct'):+.1f}% |")
    lines += ['',f'- RF previous-year retraining reduces modeled cost versus EWMA in **{win} of {len(rows)}** windows.',
        f'- RF previous-year retraining is cheaper than modeled Intelligent-Tiering in **{sum(num(r,"rf_annual_saving_vs_it_pct")>0 for r in rows)} of {len(rows)}** windows, before ML overhead.',
        '- Retraining is not universally superior to retaining the 2018 model (notice 2021-H2 and 2022-H1).',
        f'- Across the **sum of seven separate cohort simulations**, EWMA={format_usd(ewma)}, RF annually trained={format_usd(rf)}, IT={format_usd(it)}, fixed Glacier={format_usd(glacier)}.',
        f'- Summed RF/ EWMA savings={format_usd(delta)}, or **{100*delta/ewma:.2f}%**; this is a descriptive aggregate, **not** an actual multi-year bill or an independent-sample statistical estimate.',
        '- The fixed Glacier baseline is **cheaper than RF in the largest early-2019 cohort**, and its summed modeled cost is lower than RF here. The adaptive approach is not the universally cheapest method.', '',
        '## Wall-clock and operational burden', '',
        '| Measurement | Seconds across seven evaluation windows / four model fits |',
        '|---|---:|',
        f'| Build labeled training examples and fit the four historical RF models | {training_s:.3f} |',
        f'| RF features + batched inference (annual strategy, {n_preds:,} object-day predictions) | {ml_forecast_s:.3f} |',
        f'| &nbsp;&nbsp;of which feature construction and batching | {ml_feature_s:.3f} |',
        f'| &nbsp;&nbsp;of which `predict()` itself | {ml_predict_s:.3f} |',
        f'| Simple vectorized EWMA state-update benchmark | {ewma_vector_s:.4f} |',
        f'| EWMA full policy simulation time, excluding data loading | {ewma_policy_s:.3f} |',
        f'| RF policy simulation time + precomputed RF forecasting, excluding model fit/data loading | {rf_policy_s+ml_forecast_s:.3f} |', '',
        'These are single-run **local Python wall-clock measurements**, not a stable performance benchmark or an AWS cloud price.',
        'The EWMA number measures only optimized EWMA state updates, whereas RF includes feature construction and prediction calls.',
        'The times deliberately exclude window data loading, the policy simulator, model serving, monitoring/logging, network transport,',
        'storage API costs, memory, and ongoing retraining systems. **Do not directly equate the timing ratio to production overhead**.', '',
        '### Break-even compute/management budget', '',
        f'The seven simulations contain a combined {months:,.0f} modeled object-months. Their RF-versus-EWMA cost gap is {format_usd(delta)},',
        f'which corresponds to only **${1000*delta/months:.5f} per 1,000 object-months** available for *extra ML-related overhead* before the aggregate saving disappears.',
        'This is an illustrative break-even calculation under the assigned IBM size distribution, **not** an estimate of actual controller/ML bills.',
        'In the first 2019 cohort the RF policy already costs more than EWMA before overhead, so the break-even budget there is negative.', '',
        '## Gains and losses (responds to TA feedback)', '',
        '**Gains:** RF can recognize nonlinear relationships in historical accesses that EWMA cannot; it reduces modeled cost in most windows;',
        'and in several periods annual retraining improves the outcome. The new multi-class decision rule also enables Glacier usage.', '',
        '**Losses:** RF needs labeled historical data, maintained features, training, inference, and model selection; these add computational',
        'and operational costs. Retraining can worsen results under distribution shift. Some cohorts favor a very simple fixed Glacier rule.',
        'Costs are sensitive to forecasting errors, tier transition and retrieval charges, and assumed object size and lifetime.', '',
        '## Limits and next validation improvements', '',
        '- CLUE file-access events are not confirmed S3 GET requests; sizes are independent IBM assignments, not measured object sizes.',
        '- Object lifetime is unknown, all requests are modeled as full-object reads, and all evaluation cohorts reset history at day zero.',
        '- Policy costs use simplified AWS-like input rates, not real AWS invoices; dynamic controller/API overhead is not billed.',
        '- Cohorts can reuse file IDs and come from the same trace, so the seven windows should **not** be treated as independent statistical replicates.',
        '- Training chronology excludes evaluation label leakage; however, project-level exploratory selection of the examined years limits the strength of generalization claims.',
        '- Strongest next experiments: repeat independent IBM size assignments, quantify per-object transition/regret events,',
        '  validate AWS prices and API feasibility, and use a reserved evaluation span that was not consulted during algorithm design.', '',
        '## Reproduction', '',
        '```powershell',
        'py -m pip install -r requirements.txt',
        'py -m unittest discover -s tests -v',
        'py validate_ml_generalization.py',
        'py summarize_ml_validation.py',
        '```', '',
        'Results are written to `results/ml_validation/`: chronological_summary.csv, chronological_cost_components.csv,',
        'training_overhead.csv, compute_timing.csv, validation_setup.json, chronological_policy_costs.png, and chronological_savings.png.',
    ]
    target=ROOT/'ML_VALIDATION_REPORT.md'
    target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return target

if __name__=='__main__':
    print('Wrote',report())
