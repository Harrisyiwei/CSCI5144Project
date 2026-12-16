# Final-project experiment: beyond a single EWMA

**Research status:** Exploratory simulation with a new online burst-aware predictor. Not an AWS deployment, not a verified AWS bill, and not evidence of universal savings.

## Research question

Can a predictor that remembers repeated bursts reduce costly placement mistakes, compared with the original single-EWMA forecasting rule, **while keeping the multi-class cost and movement rules identical**?

## What was added

- `access_prediction.py`: three causal predictors, used by the existing `multiclass_policy.py` decision engine.
- `evaluate_predictors.py`: compares predictors on *exactly the same objects, reads, prices, planning horizon, eligibility rules, and minimum-duration accounting*; records total modeled costs, transition counts, retrieval/migration components, and future-window forecasting errors.
- `tests/test_access_prediction.py`: additional tests for prediction, burst identification, exact EWMA recurrence, and non-use of future reads.
- `results/prediction/`: reproducible CSVs, 30-day and 90-day access forecast errors, and run metadata.

**Original `simulator.py`, its four policies, and CLUE + IBM input files are unchanged.** The default multi-class model remains the original fast EWMA, so the midterm/multi-class reference totals can be reproduced.

## Algorithms (online access counts per object)

1. **Single EWMA (reference)**: daily access estimate `f(t) = 0.2*A(t) + 0.8*f(t-1)`.
2. **Dual EWMA**: compute a second, slower history `s(t) = 0.02*A(t) + 0.98*s(t-1)`; forecast `max(f(t), s(t))` daily accesses. The slower memory protects against underestimating reactivation after silence, but can overestimate demand when traffic cools permanently.
3. **Burst-aware EWMA (new candidate)**: use the original fast EWMA until there have been **two distinct previously observed burst episodes**. A new episode begins after more than 10 days without access and is marked a burst when at least two reads occur within its first seven days. After two such episodes, use `max(f(t), s(t))`. All decisions for day `d` use only access events from days `< d`; burst counts and EWMAs are updated **after** serving day `d`.

The multi-class policy uses the predicted daily rate times 90 days for the projected read count, then applies the **unchanged** estimated cost comparison between Standard, Standard-IA, and Glacier Instant Retrieval. Consequently this experiment isolates changes to **prediction**, rather than confounding prediction and storage-class expansion. No model is trained on labeled future accesses. Parameters are exploratory heuristics, not statistically optimized or ML models.

## Main results: 180-day synthetic replay (240 objects per workload, 5 seeds)

Mean modeled USD cost (entire simulated cohort):

| Workload | Single EWMA | Dual EWMA | Burst-aware EWMA |
|---|---:|---:|---:|
| Hot | $8.419 | $8.419 | $8.419 |
| Cold | $3.915 | $3.920 | $3.915 |
| Bursty | $13.384 | $9.740 | **$10.684** |
| Cooling | $5.733 | $7.297 | **$6.026** |
| Mixed | $4.931 | $4.936 | $4.931 |

Burst-aware reduces the original multi-class EWMA's bursty-case modeled costs by **20.1%** (paired 95% t-interval half-width 1.0 percentage point, five synthetic seeds), but *increases* cooling-workload costs by **5.2%** (half-width 2.2 points). Dual EWMA cuts burst costs further but worsens cooling substantially. Even the burst-aware version costs **more than modeled Intelligent-Tiering** on bursts (IT ~$7.924 in this setup). No model wins across all patterns.

The next-90-day access-count **mean absolute error** for bursty synthetic workloads falls from **10.889 (single EWMA)** to **9.546 (burst-aware)**, averaged across the five synthetic seeds. However, the same burst-aware estimator slightly worsens the cooling-workload 90-day MAE (3.090 to 3.542). Synthetic seeds were consulted during design and are *exploratory*, not a strictly untouched hold-out test.

## CLUE + IBM observations: distinct 180-day calendar replays

Each calendar start selects a different cohort using only the *previous* 90 days. Object sizes are IBM-assigned, object persistence throughout the 180-day window is assumed, and access events are observed CLUE file-access events rather than verified AWS GETs. **Do not compare absolute dollar totals across different cohorts as if object populations were identical.**

| Replay start | Objects | Single EWMA | Dual EWMA | Burst-aware EWMA |
|---|---:|---:|---:|---:|
| 2019-01-01 | 5,841 | $1.90417 | $2.23015 | $1.89884 |
| 2020-01-01 | 634 | $0.18488 | $0.17779 | $0.18100 |
| 2021-01-01 | 618 | $0.34598 | $0.35022 | $0.34291 |
| 2022-01-01 | 880 | $0.31102 | $0.31933 | $0.31102 |

Burst-aware's modeled improvement over single EWMA is **only ~0.3% in 2019, ~2.1% in 2020, ~0.9% in 2021, and 0% in 2022**. Small gains can easily disappear once realistic forecasting/telemetry/controller overhead is modeled. The 2022 window was not used in choosing these heuristic parameters, although this alone does not establish deployment generalization.

**Important:** Lower total cost is not the same thing as universally better forecast accuracy. On CLUE, burst-aware improves mean absolute 90-day forecast error for the 2019 and 2020 cohorts, but worsens it in 2021 and ties in 2022 to four decimals (see `forecast_quality.csv`). Different prediction errors have different financial consequences due to class-specific retrieval charges.

## What this gives the final report (Questions 0–5)

- **Hypothesis:** Burst recurrence information can help prevent premature cold-class transitions on periodically active data, but retaining long-term demand estimates can delay efficient cold placement.
- **Goal:** Reduce modeled storage+retrieval+migration costs without increasing operational complexity more than the benefit warrants.
- **Technique:** Causal two-timescale online access forecast, selectively activated on repeated access bursts; identical multi-class cost optimizer for all forecasting variants.
- **Gain:** About 20% lower modeled costs on synthetic bursty traces versus single EWMA, with improved bursty-case 90-day read-count MAE.
- **Loss:** Higher cost on cooling workloads; extra state per object and access monitoring; minimal real-trace benefit. No measured controller overhead, production measurements or billing validation.
- **Experiment conclusion:** Better forecasting can help in particular access regimes, but simply slowing EWMA is not uniformly optimal. We cannot claim dominance of Intelligent-Tiering, or of strong fixed Glacier rules, from these results.

## Reproduce on Windows / PowerShell

From the project root with Python 3.10+ (standard library only):

```powershell
py -m unittest discover -s tests -v
py evaluate_predictors.py
```

Outputs:

- `results/prediction/policy_costs_all.csv`: each policy run, cost breakdown, and migration count.
- `results/prediction/synthetic_cost_summary.csv`: synthetic five-seed means, paired percent gains vs single EWMA and illustrative 95% intervals.
- `results/prediction/forecast_quality.csv`: full read-count MAE, RMSE, under- and over-prediction by trace/anchor horizon.
- `results/prediction/synthetic_forecast_quality_summary.csv`: synthetic five-seed average 30/90-day forecast errors.
- `results/prediction/experiment_setup.json`: assumptions and fixed predictor parameters.

## Important next steps

1. Investigate **truly held-out** access periods and independently tuned predictors before claiming gains; manually-selected heuristic thresholds may overfit synthetic workload design.
2. Include controller overhead and AWS transition realizability sensitivity; today's savings are simulated and small on CLUE.
3. Compare a more systematic predictor such as an online statistical or supervised learner *only if* it improves cost after accounting for training and data collection. Evaluate cost and forecasting quality separately.
4. Retain **plain single EWMA as a baseline** and the stronger fixed-Glacier controls so the final paper honestly shows wins and losses.
