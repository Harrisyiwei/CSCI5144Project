# Final-project extension: Random Forest access prediction

**Status:** Exploratory results on synthetic and CLUE-LDS access histories. These are modeled expenses, **not** AWS bill measurements. Keep the original EWMA results and all negative comparisons in the final paper.

## Research question

Holding the storage placement and cost rules constant, does a learned access-frequency predictor improve forecast accuracy **and** reduce total cost compared with EWMA? When does its additional prediction complexity fail to pay off?

## What changed relative to the midterm

- The original `simulator.py` and all four midterm policies are retained unchanged.
- The earlier `multiclass_policy.py` extension offers Standard, Standard-IA and Glacier Instant Retrieval. This decision policy is **the same** across EWMA, burst-aware EWMA and Random Forest runs.
- `ml_access.py` trains a **RandomForestRegressor** (50 trees, maximum depth 9, minimum leaf 12, random seed 5144) to estimate the expected **daily rate of accesses over the next 90 days**.
- The model uses only prior completed days when making each decision. Inputs: fast/slow EWMA; read counts for 7/30/60/90 days; counts in earlier versus more recent windows; days since last access; number of active days in the previous 30; cumulative historical rate; number of observed days.
- The same predicted daily rate is fed into the same 90-day cost comparison and tier-transition rules. **We are changing forecasting, not the storage decision logic**, in this experiment.
- Added two stronger baselines: modeled Intelligent-Tiering and a simple fixed Lifecycle-style Glacier-after-30-days policy.

## Temporal separation and training

**Synthetic:** Train on all five workload generators but only seeds 201, 202, 203 and 204, each simulated for 240 days; evaluate on independent seeds 701, 709, 719, 727 and 733 for 180 days. Training: 43,200 object-day feature/label rows. A label is computed from future accesses **within the training trace**, never from evaluation traces.

**CLUE:** Train on the 2018 cohort (Jan 1 to Dec 31, 2018; 799 objects, 1,275 observed access events, 13,583 training object-day rows). Apply the same trained model, without retraining, to separate 180-day windows beginning Jan 1 in 2019, 2020, 2021 and 2022. Each new evaluation cohort is defined by the previous 90-day access history and reinitialized to day zero for all policies, preserving the midterm experiment assumptions.

2019 is a **development/diagnostic comparison**; 2020–2022 are chronologically later evaluations. However, these years had been examined during earlier midterm/heuristic experiments and **must not be described as completely untouched project-level holdouts**. The Random Forest itself is never trained on 2019–2022 outcomes. Synthetic model training and testing use independent seeds; both derive from the same workload generator families.

All cost simulations use identical objects, read traces, assigned sizes, price parameters and class-transition rules per comparison. Model features are built before that day's accesses are observed; their future labels are only used when building offline historical training examples. There is no label leakage from an evaluation period into Random Forest training.

## Synthetic results

180-day modeled total cost in USD, mean across five evaluation seeds (lower is better):

| Workload | EWMA + multi-class | Burst-aware + multi-class | RF + multi-class | Intelligent-Tiering | RF saving vs EWMA |
|---|---:|---:|---:|---:|---:|
| Hot | 8.4023 | 8.4023 | 8.4476 | 8.3976 | **-0.5%** |
| Cold | 3.6876 | 3.6876 | 2.9383 | 4.0458 | **20.3%** |
| Bursty | 13.2309 | 10.5107 | 9.8165 | 7.8972 | **25.8%** |
| Cooling | 5.5794 | 5.8962 | 5.4062 | 5.1568 | **3.1%** |
| Mixed | 4.5935 | 4.5935 | 3.9687 | 4.8507 | **13.6%** |

These seeds are **different** from those in the initial midterm runs, so minor differences in EWMA means are expected. The ML method is better than EWMA on four scenarios and more expensive on hot. **Intelligent-Tiering is still cheaper on hot, bursty and cooling workloads**. A fixed Glacier policy can beat RF for cold objects but incurs enormous retrieval charges on hot workloads (see full CSV).

Forecast error (90-day absolute access-count MAE) does not perfectly predict cost. For example, on cold synthetic objects, RF MAE is worse than EWMA (0.580 vs. 0.330 accesses per object/forecast) even though RF's modeled bill is lower. The cost objective weights errors unevenly by object size, tier, and retrieval penalty.

## CLUE-LDS with IBM-assigned sizes

180-day modeled total cost in USD per calendar cohort (not directly comparable across years because object cohorts differ):

| Start | Objects | EWMA | RF | Intelligent-Tiering | RF saving vs EWMA |
|---|---:|---:|---:|---:|---:|
| 2019-01-01 | 5,841 | 1.9042 | 1.9719 | 2.2853 | **-3.6%** |
| 2020-01-01 | 634 | 0.1849 | 0.1723 | 0.2425 | **6.8%** |
| 2021-01-01 | 618 | 0.3460 | 0.3099 | 0.2885 | **10.4%** |
| 2022-01-01 | 880 | 0.3110 | 0.2852 | 0.4102 | **8.3%** |

RF performs worse than the EWMA baseline in the 2019 development cohort. It wins against EWMA in each of the three later periods, but **Intelligent-Tiering is cheaper than RF in 2021**. This is neither a universal win nor an estimate of production AWS savings.

## Gains, losses, and experimental interpretation

**Gains:** Learns nonlinear relations between past activity, recency, and longer-term rate; meaningfully lowers modeled cost on cold/bursty/mixed synthetic traces; improves over EWMA in three later real-trace windows. It is a genuinely different prediction approach compared with simple EWMA.

**Losses and trade-offs:** More training data, compute, parameter choices, feature tracking and operational infrastructure; these resources have **not** been charged in the simulator. Can over-predict (or under-predict) in another access distribution and induce unnecessary storage/copy/retrieval expenses. ML does **not** eliminate the risk of expensive Glacier retrievals and still loses to Intelligent-Tiering on certain workloads. In this experiment, training-period access behavior is noticeably different from some evaluation periods. RF does not automatically extrapolate to entirely new distributions.

**Experimental caveats:** CLUE supplies observed access events but **not** original object sizes. Object sizes are sampled independently from IBM data, not linked to individual CLUE objects. Our evaluation assumes all selected objects persist for the entire 180 days, treats each event as a full-object read, starts all in Standard, and resets each annual cohort's prediction history at the start of the window. Prices are simplified illustrative AWS-like rates, not verified bills. S3 state changes are simulated; there is no AWS deployment. Full feature collection, controller compute, retraining, and model inference costs have not yet been accounted for. A fairness improvement for future work would be chronological carry-over of historical feature states across the evaluation boundary and size-stratified reporting.

**Scope of statistical claims:** Synthetic means reflect five seeds; see `ml_summary.csv` for within-seed paired differences and approximate 95% t-intervals. CLUE period comparisons each have a single cohort; no confidence intervals or population-generalization claims are supported by those four single samples. Multiple policies and many workloads were explored; these are descriptive, exploratory experiments rather than confirmatory tests.

## Reproduce on Windows PowerShell

From the root of this ZIP after extracting:

```powershell
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py run_ml_experiments.py
py summarize_ml_results.py
```

`py run_ml_experiments.py --real-only` and `--synthetic-only` run subsets (the output folder is overwritten for each subset; use `--output results/another_folder` if keeping both). All ML rates used at evaluation time are computed from past-only access-history features. The experiments generate:

- `results/ml/ml_policy_costs.csv` — per-seed modeled cost and cost component breakdown for all five comparators.
- `results/ml/ml_forecast_accuracy.csv` — forecast MAE/RMSE for 30-day and 90-day windows.
- `results/ml/ml_experiment_setup.json` — parameters, features, training split and assumptions.
- `results/ml/ml_summary.csv` — aggregate cost, improvements and 90-day prediction error.
- `results/ml/ml_synthetic_costs.png`, `ml_real_costs.png` — figures generated from the underlying CSV.

**Recommended next work:** Evaluate across several time-respecting train/validation/test splits; include a simple seasonal predictor and a tuned baseline to test whether Random Forest adds enough value; repeat size assignments; report compute cost and decision latency; correct/validate the AWS cost model; compare with fixed Glacier control and IT on all plots; add uncertainty intervals and analyze misplacement events.
