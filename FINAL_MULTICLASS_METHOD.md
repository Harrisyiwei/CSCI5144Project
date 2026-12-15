# Final project research extension: cost-aware multi-class placement

**Status: exploratory simulator extension, not an AWS deployment or validated bill.**

## Motivation and research question

The midterm policy predicted future demand with an exponentially weighted moving average (EWMA), but only chose between Standard and Standard-IA. Over long lifetimes, modeled S3 Intelligent-Tiering benefited from an automatic cheaper Archive Instant Access tier. The new extension tests whether **explicit selection among Standard, Standard-IA, and S3 Glacier Instant Retrieval** addresses that limitation, and whether the added complexity is justified against *both* Intelligent-Tiering and simple fixed rules.

## Main implementation

* `multiclass_policy.py`: new policy simulator. The original `simulator.py` and four midterm policies are unchanged.
* `run_multiclass_experiments.py`: synthetic and CLUE + IBM benchmark runner; outputs CSV cost breakdowns, class transitions and metadata.
* `tests/test_multiclass_policy.py`: new unit tests for fees, minima, reproducibility and causal decisions.

Each object starts in Standard. At the start of day **d**, a decision can use only access counts from earlier days. EWMA is updated *after* the day's observed accesses. The policy forecasts `expected_reads = EWMA * 90` and compares projected costs over a **90-day planning horizon**, including storage, request/retrieval charges, migration, and any minimum-duration obligation for an early class exit. It moves only when predicted savings exceed 10%, respecting a 7-day minimum gap between moves and an inactivity threshold of 7 days for Standard-IA / 30 days for Glacier Instant Retrieval. As a conservative guardrail, an object in Standard-IA must remain there for 30 days before a Lifecycle-like transition to Glacier Instant Retrieval is considered.

A `multiclass_no_glacier` **ablation** uses the same cost scoring but cannot select Glacier. Two **simple rule controls** move eligible objects directly from Standard to Glacier Instant Retrieval at age 30 or 90 days. These controls are crucial because better performance against Intelligent-Tiering alone does not prove that an adaptive algorithm is worthwhile.

**Important terminology:** S3 Glacier Instant Retrieval is a separate storage class, distinct from S3 Intelligent-Tiering's internal Archive Instant Access tier. We do *not* assume a user can directly move objects into the latter internal tier.

## Cost model and AWS-related assumptions

This is an extension of Harris's original illustrative 30-day-month/GiB cost model. Existing rates and policy outputs remain unchanged. Added modeled Glacier Instant Retrieval values: **$0.004/GiB-month storage, $0.03/GiB full-object retrieval, $0.01/1,000 GET requests, $0.02/1,000 Lifecycle-like transition requests**. These are scenario assumptions; price components/regions should be verified against official AWS price pages for the final paper. We model the 128 KiB Lifecycle default eligibility, 30-day Standard-IA minimum charge, and 90-day Glacier Instant Retrieval minimum charge. Minimum-duration obligations are settled on early transition or the simulated end-of-horizon deletion.

For Standard -> IA/Glacier and IA -> Glacier, we use a **Lifecycle-like transition request fee**. For moves from cold classes back to warmer classes, we model **source-class per-GB retrieval and a PUT request**, plus early-exit penalties. This is not a faithful simulation of every `CopyObject` or Lifecycle rule configuration. In particular, per-object tag/rule update overhead, asynchronous execution delays, object metadata effects, outbound data transfer, and the cost of collecting detailed per-object access telemetry are **not** included. The default controller fee for the new policy is **zero**, not a measured cost. In real AWS, transitioning into IA or Glacier after dynamic eligibility checks may require operations and rule configurations not modeled here. Any paper claims must say "modeled costs under stated assumptions," not "AWS savings."

AWS documents: https://docs.aws.amazon.com/AmazonS3/latest/userguide/storage-class-intro.html ; https://docs.aws.amazon.com/AmazonS3/latest/userguide/intelligent-tiering-overview.html ; https://docs.aws.amazon.com/AmazonS3/latest/userguide/lifecycle-transition-general-considerations.html ; https://aws.amazon.com/s3/pricing/

## First observed-access results

Same CLUE-LDS IDs / actual observed accesses / IBM-assigned modeled sizes as the midterm. Cohort selection uses only the previous 90 days. All 5,841 objects are hypothetically uploaded on day 0 and assumed stored until the end; actual lifetime is not observed. Costs below are USD for the **entire simulated cohort**, not a real invoice. Comparison windows contain different access events, so changing retention duration is not the only difference.

| Policy | 90 days | 180 days | 365 days |
|---|---:|---:|---:|
| Intelligent-Tiering baseline | 1.6885 | 2.2853 | 3.2192 |
| Original Adaptive EWMA | 1.5175 | 2.9033 | 5.6317 |
| New multi-class adaptive | 1.2670 | 1.9042 | 2.9584 |
| Fixed rule: Glacier IR at day 30 | 1.2658 | 1.7092 | 2.6719 |
| Fixed rule: Glacier IR at day 90 | 2.3444 | 2.9587 | 3.9214 |

The new multi-class policy *beats modeled Intelligent-Tiering* in these illustrative runs by 25.0%, 16.7%, and 8.1%, but **the uncomplicated Glacier-after-30-day rule is cheaper still** on this relatively cold CLUE cohort. So the new algorithm has **not** established an advantage over the strongest simple baseline. Its performance gain over original EWMA is largely the effect of having Glacier IR available; not proof of superior prediction.

## Synthetic workload sanity check (180 days, five random seeds, 240 objects)

| Workload | Intelligent | Original EWMA | New multi-class | Fixed Glacier day 30 |
|---|---:|---:|---:|---:|
| Hot | 8.421 | 8.419 | 8.419 | 179.880 |
| Cold | 4.133 | 5.326 | 3.915 | 3.234 |
| Bursty | 7.924 | 13.083 | 13.384 | 30.482 |
| Cooling | 5.237 | 6.737 | 5.733 | 4.569 |
| Mixed | 5.061 | 6.022 | 4.931 | 41.683 |

The rule-based strategy does very well on sustained cold data, but is extraordinarily costly on hot and mixed/bursty traces because of retrieval. The adaptive strategy avoids the *hot* failure but still does poorly on bursts. Intelligent-Tiering remains a strong robust baseline.

## The cost of added adaptivity: an explicit missing variable

The above multi-class costs assume no added expense for collecting access histories, making daily per-object decisions, or updating Lifecycle tags/rules. Across **5,841 objects**, the extra per-object-month controller cost that would erase the multi-class savings relative to modeled Intelligent-Tiering is approximately:

* **90 days:** $0.024 per 1,000 object-months;
* **180 days:** $0.0109 per 1,000 object-months;
* **365 days:** $0.00367 per 1,000 object-months.

These are **computed break-even budgets**, not measured prices, and their small size is a major caveat. Even modest unmodeled logging or orchestration expenses could reverse the outcome. We should show sensitivity to overhead, retrieval prices, and transition delay before making final claims.

## What this means for the final paper

1. **Gain:** Access-aware multi-class placement reduces estimated storage charges versus a two-class algorithm on the observed CLUE cohort; it avoids the catastrophic cost of a fixed Glacier rule on synthetic hot workloads.
2. **Loss:** Additional migration, retrieval and early-duration charges, plus operational complexity, overhead and sensitivity to bursts.
3. **Trade-off:** The stronger fixed-Glacier control wins on cold-heavy traces, while Intelligent-Tiering is competitive across diverse patterns without bespoke access forecasting.
4. **Next experiment:** Add a burst-aware forecast or more conservative archive entry rule, evaluate on development traces, then verify on **a different held-out time window**. Include object-size seeds and controller overhead sensitivity; don't tune settings on the same CLUE window reported as final test data.
5. **Final interpretation:** These are exploratory simulated policy comparisons. We do not claim production-ready AWS integration, measured cost savings, or that a sophisticated policy must outperform a simple one.

## Commands

Run from the project folder:

```powershell
py -m unittest discover -s tests -v
py run_multiclass_experiments.py --quick
py run_multiclass_experiments.py
```

The full run performs five synthetic seeds and five IBM size assignments at 180 days and can take substantially longer. `results/multiclass` contains machine-readable experiment outputs.


## Later prediction-only comparison

The new forecasting experiment keeps this cost model and tier choices fixed,
and changes only the online forecast (`ewma`, `dual_ewma`, or `burst_aware`).
See `PREDICTION_EXTENSION.md` and `evaluate_predictors.py` for direct
forecast-error and cost comparisons, including results where the new
heuristic is worse.
