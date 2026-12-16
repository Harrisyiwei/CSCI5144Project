# Final-report sensitivity: multiple IBM object-size assignments

Study date: 2026-12-14. **Exploratory simulations, not real AWS bills.**

## What we held fixed

- Same CLUE access events, objects, chronology, four storage policies, and 180-day retention assumption within each evaluation window.
- Same annually retrained Random Forest predictions; it uses **no object-size features**, so forecasts are identical for all size seeds for a given window.
- Training uses a preceding calendar year, not future evaluation accesses.
- Changed **only the independent IBM object-size assignment** to seed 17, 29, 43, 71, or original 5144. The original seed reproduces the validated midterm/ML analysis exactly.
- Seven non-overlapping chronological windows, January and July 2019 through January 2022. Cohorts can overlap in identities across windows, so windows and seeds are **not independent observations**.

## Main finding: RF vs multi-class EWMA

Percentages are modeled *cost savings* for RF, so a negative percentage means RF is **more expensive**. Min/median/max are across the five size assignments for each window.

| Evaluation start | RF saving minimum | Median | Maximum | RF cheaper than EWMA | RF cheaper than modeled IT |
|---|---:|---:|---:|---:|---:|
| 2019-01-01 | -11.7% | -4.8% | -3.6% | 0/5 | 5/5 |
| 2019-07-01 | +10.0% | +20.6% | +34.3% | 5/5 | 5/5 |
| 2020-01-01 | +8.4% | +16.5% | +25.7% | 5/5 | **3/5** |
| 2020-07-01 | +17.7% | +22.4% | +30.1% | 5/5 | **4/5** |
| 2021-01-01 | +18.2% | +23.9% | +28.7% | 5/5 | **3/5** |
| 2021-07-01 | +12.8% | +23.7% | +34.6% | 5/5 | 5/5 |
| 2022-01-01 | -0.6% | +2.9% | +5.5% | **3/5** | 5/5 |

**Overall:** RF is cheaper than EWMA in **28/35** window–size scenarios, cheaper than Intelligent-Tiering in **30/35**, and cheaper than a fixed Glacier-after-30-days policy in **27/35**. These are descriptive sensitivity cases, not 35 independent statistical trials.

### Sum of seven separate cohort simulations for each size seed

This sum is a descriptive comparison, not a real joint multi-year bill.

| IBM size seed | RF modeled saving vs EWMA | RF modeled saving vs IT | RF wins vs IT (windows) |
|---|---:|---:|---:|
| 17 | +9.24% | +11.71% | 5/7 |
| 29 | +13.20% | +1.84% | 4/7 |
| 43 | +3.85% | +20.04% | 7/7 |
| 71 | +5.37% | +16.00% | 7/7 |
| 5144 (original) | +6.46% | +17.57% | 7/7 |

## Why size assignment changes the result

Only about **27%–34%** of assigned objects in these cohorts meet the 128 KiB auto-tiering/transition eligibility threshold. Assigning a larger object to a frequently read file raises IA/Glacier retrieval charges; assigning a larger object to a genuinely cold file increases potential storage savings. These effects can change which placement policy is cheapest even though the access predictions and access counts are exactly the same.

This is especially important because CLUE contains no true object sizes: IBM sizes are **synthetically paired** with CLUE objects. The reported dollar values should not be interpreted as actual workload-specific costs.

## Fee assumption stress test

A separate targeted experiment uses the original size seed (5144), the 2021-01-01 evaluation window, and changes **one Glacier price at a time** while holding everything else fixed.

| Changed assumption | Multipliers tested | RF savings vs modeled IT |
|---|---|---|
| Glacier per-GB retrieval charge | 0.5× / 1× / 2× | +11.2% / +8.8% / **-12.3%** |
| Glacier per-object transition charge | 0.5× / 1× / 2× | +8.7% / +8.8% / +8.4% |
| Glacier monthly storage charge | 0.5× / 1× / 2× | +17.9% / +8.8% / **-10.8%** |

The fee multipliers are **counterfactual sensitivity tests**, not predicted AWS pricing changes. They show the result is sensitive to Glacier storage and retrieval fees; doubled retrieval/storage rates make IT cheaper in this cohort.

## Extra Random Forest operational overhead

The seven separate cohorts represent **64,296 modeled object-months** per size seed. Before adding any *RF-specific* infrastructure cost, the gap between RF and EWMA provides the following hypothetical break-even budget:

| Seed | Maximum extra RF cost per 1,000 object-months before the summed RF-vs-EWMA advantage disappears |
|---|---:|
| 17 | $0.00573 |
| 29 | $0.01071 |
| 43 | $0.00206 |
| 71 | $0.00295 |
| 5144 | $0.00384 |

This is a **calculated budget**, not a measured AWS controller cost. Even the highest allowance is only about one cent per 1,000 object-months. More detailed instrumentation and a realistic controller deployment would be required to assess net savings.

## Reproducibility

```powershell
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py validate_ibm_size_seeds.py
py stress_aws_price_assumptions.py
```

Outputs:
- `results/size_sensitivity/size_seed_window_results.csv`: each seed and chronological window.
- `results/size_sensitivity/size_seed_window_summary.csv`: min, median, max and win counts.
- `results/size_sensitivity/size_seed_aggregate.csv`: seven-window descriptive totals.
- `results/fee_stress/fee_stress_results.csv`: one-at-a-time fee stress test.
- `AWS_COST_AUDIT.md`: cross-checks against official AWS rules and the remaining unresolved implementation/billing assumptions.

**Recommended paper conclusion:** Random Forest usually improves placement cost over EWMA under the tested size assignments, but the claim that it beats modeled Intelligent-Tiering in every window is not robust; the number and size of frequently accessed objects can reverse the result. Neither the simulated percentage saving nor the predicted overhead budget demonstrates actual AWS net savings.
