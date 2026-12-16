# Additional validation: chronological generalization and computation

**Status:** exploratory, simulated, not actual AWS bills. All four midterm policies and the multi-class cost rules remain unchanged.

## Research objective

Test whether the learned Random Forest access predictor provides savings over the original EWMA predictor
on later calendar periods and whether retraining and prediction overhead could outweigh those savings.

## Study design

- Real workload: CLUE-LDS observed access timestamps; independently assigned object sizes sampled from IBM.
- Seven **non-overlapping** 180-day windows beginning in January and July from 2019 to early 2022.
- Each window independently selects objects with observed accesses in the preceding 90 days;
  each selected object is reinitialized in Standard and assumed to persist for the full period.
- Compare EWMA, Random Forest trained once on 2018, and Random Forest trained on the **entire preceding calendar year**.
- All three variants share identical storage classes, cost rules, window objects, and access events.
- Include modeled Intelligent-Tiering and simple fixed Glacier Instant Retrieval after 30 days as stronger baselines.
- All training samples and their 90-day future labels lie entirely inside the *prior training year*;
  each evaluation prediction sees only data from previous completed days.
- Fixed RF hyperparameters: 50 trees, max depth 9, min leaf 12, random seed 5144, training-label horizon 90 days.
- No hyperparameters were tuned specifically to these windows. **However, earlier project iterations examined some of these years**, so this is not a pristine project-level test set.

## Chronological cost results

| Evaluation start | Objects | EWMA | RF (trained 2018) | RF (previous year) | IT | Fixed Glacier 30d | RF annual saving vs EWMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019-01-01 | 5,841 | $1.9042 | $1.9719 | $1.9719 | $2.2853 | $1.7092 | -3.6% |
| 2019-07-01 | 1,174 | $0.5138 | $0.4080 | $0.4080 | $0.4802 | $0.4456 | +20.6% |
| 2020-01-01 | 634 | $0.1849 | $0.1723 | $0.1694 | $0.2425 | $0.2044 | +8.4% |
| 2020-07-01 | 1,027 | $0.4160 | $0.3496 | $0.3410 | $0.4566 | $0.3579 | +18.0% |
| 2021-01-01 | 618 | $0.3460 | $0.3099 | $0.2632 | $0.2885 | $0.3490 | +23.9% |
| 2021-07-01 | 542 | $0.1427 | $0.1220 | $0.1245 | $0.1702 | $0.1368 | +12.8% |
| 2022-01-01 | 880 | $0.3110 | $0.2852 | $0.2940 | $0.4102 | $0.3156 | +5.5% |

- RF previous-year retraining reduces modeled cost versus EWMA in **6 of 7** windows.
- RF previous-year retraining is cheaper than modeled Intelligent-Tiering in **7 of 7** windows, before ML overhead.
- Retraining is not universally superior to retaining the 2018 model (notice 2021-H2 and 2022-H1).
- Across the **sum of seven separate cohort simulations**, EWMA=$3.8185, RF annually trained=$3.5719, IT=$4.3334, fixed Glacier=$3.5184.
- Summed RF/ EWMA savings=$0.2466, or **6.46%**; this is a descriptive aggregate, **not** an actual multi-year bill or an independent-sample statistical estimate.
- The fixed Glacier baseline is **cheaper than RF in the largest early-2019 cohort**, and its summed modeled cost is lower than RF here. The adaptive approach is not the universally cheapest method.

## Wall-clock and operational burden

| Measurement | Seconds across seven evaluation windows / four model fits |
|---|---:|
| Build labeled training examples and fit the four historical RF models | 1.750 |
| RF features + batched inference (annual strategy, 1,928,880 object-day predictions) | 1.327 |
| &nbsp;&nbsp;of which feature construction and batching | 0.227 |
| &nbsp;&nbsp;of which `predict()` itself | 1.100 |
| Simple vectorized EWMA state-update benchmark | 0.0047 |
| EWMA full policy simulation time, excluding data loading | 4.809 |
| RF policy simulation time + precomputed RF forecasting, excluding model fit/data loading | 6.604 |

These are single-run **local Python wall-clock measurements**, not a stable performance benchmark or an AWS cloud price.
The EWMA number measures only optimized EWMA state updates, whereas RF includes feature construction and prediction calls.
The times deliberately exclude window data loading, the policy simulator, model serving, monitoring/logging, network transport,
storage API costs, memory, and ongoing retraining systems. **Do not directly equate the timing ratio to production overhead**.

### Break-even compute/management budget

The seven simulations contain a combined 64,296 modeled object-months. Their RF-versus-EWMA cost gap is $0.2466,
which corresponds to only **$0.00384 per 1,000 object-months** available for *extra ML-related overhead* before the aggregate saving disappears.
This is an illustrative break-even calculation under the assigned IBM size distribution, **not** an estimate of actual controller/ML bills.
In the first 2019 cohort the RF policy already costs more than EWMA before overhead, so the break-even budget there is negative.

## Gains and losses (responds to TA feedback)

**Gains:** RF can recognize nonlinear relationships in historical accesses that EWMA cannot; it reduces modeled cost in most windows;
and in several periods annual retraining improves the outcome. The new multi-class decision rule also enables Glacier usage.

**Losses:** RF needs labeled historical data, maintained features, training, inference, and model selection; these add computational
and operational costs. Retraining can worsen results under distribution shift. Some cohorts favor a very simple fixed Glacier rule.
Costs are sensitive to forecasting errors, tier transition and retrieval charges, and assumed object size and lifetime.

## Limits and next validation improvements

- CLUE file-access events are not confirmed S3 GET requests; sizes are independent IBM assignments, not measured object sizes.
- Object lifetime is unknown, all requests are modeled as full-object reads, and all evaluation cohorts reset history at day zero.
- Policy costs use simplified AWS-like input rates, not real AWS invoices; dynamic controller/API overhead is not billed.
- Cohorts can reuse file IDs and come from the same trace, so the seven windows should **not** be treated as independent statistical replicates.
- Training chronology excludes evaluation label leakage; however, project-level exploratory selection of the examined years limits the strength of generalization claims.
- Strongest next experiments: repeat independent IBM size assignments, quantify per-object transition/regret events,
  validate AWS prices and API feasibility, and use a reserved evaluation span that was not consulted during algorithm design.

## Reproduction

```powershell
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py validate_ml_generalization.py
py summarize_ml_validation.py
```

Results are written to `results/ml_validation/`: chronological_summary.csv, chronological_cost_components.csv,
training_overhead.csv, compute_timing.csv, validation_setup.json, chronological_policy_costs.png, and chronological_savings.png.
