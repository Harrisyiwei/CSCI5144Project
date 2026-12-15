# AWS S3 billing audit for the storage-tiering final paper

Date checked: 2026-12-14. Scope: **illustrative S3 pricing for US East (N. Virginia), `us-east-1`**, not an AWS bill.

## 1. Checked assumptions in the code

| Component | In current code | AWS documentation check | Assessment |
|---|---|---|---|
| Standard storage | $0.023 per GiB per modeled 30-day month | Consistent with commonly quoted first storage band for US East; AWS publishes location/volume-sensitive prices. | **Approximate**, not a verified invoice |
| Standard-IA storage | $0.0125 per GiB-month | Consistent with listed US East price; 128 KiB minimum billed. | **Approximate** |
| Glacier Instant Retrieval storage | $0.004 per GiB-month | Consistent with listed US East price; 128 KiB minimum billed. | **Approximate** |
| Intelligent-Tiering Frequent/Infrequent/Archive Instant | $0.023/$0.0125/$0.004 per GiB-month | Consistent with three modeled automatic access tiers. Optional asynchronous tiers **not modeled**. | **Supported simplified design** |
| Standard-IA minimum duration | 30 days | Official AWS minimum storage **billing** duration is 30 days. | **Verified** |
| Glacier Instant Retrieval minimum duration | 90 days | Official AWS minimum storage **billing** duration is 90 days. | **Verified** |
| Intelligent-Tiering auto transitions | 30 days inactive -> Infrequent; 90 days -> Archive Instant | Matches automatic tiers. <128 KiB remains Frequent, no monitoring fee. | **Verified** |
| Per-GB data retrieval | IA $0.01/GiB; Glacier IR $0.03/GiB | Consistent with US East public rate references. Intelligent-Tiering automatic tiers have no data retrieval surcharge. | **Approximate price, correct fee type** |
| Lifecycle transition request | to IA $0.01/1,000; to Glacier IR $0.02/1,000 | Transition fee destination-dependent. AWS Storage Blog confirms $0.02/1,000 to Glacier IR. | **Approximate**, check AWS live rate table when publishing |
| GET request costs | Standard $0.0004/1,000; IA $0.001/1,000; Glacier IR $0.01/1,000 | Common US East pricing. | **Approximate** |
| Intelligent-Tiering monitoring | $0.0025/1,000 eligible object-months | Fee applies only to monitored objects, not <128 KiB. | **Matches documented semantics** |
| S3 Standard to Standard-IA at day 7 | Allowed in simulation after 7 idle days | **AWS July 16, 2026 update** removed prior age-30 prohibition for Lifecycle transition to Standard-IA; 30-day *destination billing* minimum still applies. | **Feasible from age standpoint** |
| Standard-IA to Glacier IR after 30 days in IA | Modeled as Lifecycle transition | Supported direction and respects Standard-IA minimum storage duration. | **Plausible, not live tested** |
| Copy-based promotions back into Standard | Assumes source retrieval-by-GB + destination PUT | AWS charges for COPY requests and applicable retrieval; exact control-plane operations/charges depend on implementation. | **Unvalidated** |

## 2. Important limitations that could change the result

1. **Controller/ML infrastructure is free in the base simulation.** `MultiConfig.controller_cost_per_object_month = 0.0`, and RF training, feature storage, model serving, CloudWatch/Inventory, tag updates, and API calls do not produce AWS bills in our simulator. The previous 7-window RF-versus-EWMA gap was only $0.2466 before those costs.
2. **Transition operation realism is not validated.** The simulator assumes per-object daily decisions and instantaneous moves. Real S3 Lifecycle actions depend on object age/rules/tags and may happen asynchronously, with requests and management overhead not represented. Copy-based upward transitions have additional operational constraints.
3. **AWS pricing is region, tier, volume, and time dependent.** The code has static US-East-like rates but does not query the AWS Price List or AWS Cost Explorer. The specific numeric rates have been cross-checked against published references, not verified by a live 2026 invoice or official machine-readable regional tariff.
4. **Time/storage units are simplified.** `GIB=2**30`, fixed 30-day billing months, and whole-day rather than byte-hour accumulation. Actual AWS S3 bills and month lengths may differ. The paper should state units carefully and avoid claiming cent-perfect AWS charges.
5. **128 KiB eligibility is conservative, not a universal S3 constraint.** Direct PUT of an object below 128 KiB into IA or Glacier IR can be possible and is charged at the 128 KiB minimum; current adaptive policies intentionally leave such objects in Standard, mirroring common/default Lifecycle filters. Don't call it a hard prohibition.
6. **CLUE events are not S3 invoices or guaranteed full-object GETs.** Assigned IBM sizes are independent of observed accesses; the simulator models full-byte retrieval on each read, no partial-range GETs, unknown true deletion/retention, and re-initialized history on day zero.
7. **Intelligent-Tiering comparison omits opt-in deep asynchronous tiers**, which have different retrieval latency, and does not measure performance/service availability. It uses the 3 automatic tiers, matching our low-latency design.
8. **All size seed runs are sensitivity scenarios, not independent real workloads.** Each seed maps a different IBM size to an existing CLUE ID; CLUE access events do not change, and IBM sampling is from a small 543-object sample. Object/cost uncertainty remains substantial.

## 3. Recommended interpretation in the final paper

Refer to results as **modeled storage costs under US-East-like illustrative rates**, not realized AWS bills. Present an ablation showing the change between EWMA and RF *with the same storage choices* and explain the risks of deployment overhead, incorrect cold placement, and strong fixed Glacier baseline. Report across different IBM size seeds and chronological cohorts. Do not average simulated windows as independent statistical replicates.

## 4. Source references

- AWS S3 official pricing and billing rules: https://aws.amazon.com/s3/pricing/
- AWS storage classes and minimum sizes/durations: https://docs.aws.amazon.com/AmazonS3/latest/userguide/storage-class-intro.html
- S3 Intelligent-Tiering internal tier rules: https://docs.aws.amazon.com/AmazonS3/latest/userguide/intelligent-tiering-overview.html
- Lifecycle rules and transitions: https://docs.aws.amazon.com/AmazonS3/latest/userguide/lifecycle-transition-general-considerations.html
- AWS July 16, 2026 removal of age-30 transition restriction for Standard-IA: https://aws.amazon.com/about-aws/whats-new/2026/07/s3-removes-30-day-transitions-standard-ia-one-zone-ia/
- AWS Storage Blog published transition/retrieval US East rates: https://aws.amazon.com/blogs/storage/analyze-access-patterns-and-use-the-most-cost-effective-amazon-s3-storage-class/

**Bottom line:** The broad price/rule structure is plausible; dynamic per-object policy operation and controller cost have not been validated. The model is useful for relative-cost experiments, not a production savings claim.

## 5. Targeted price sensitivity result

In the January 2021 CLUE evaluation cohort with the original IBM size seed, a counterfactual **2× Glacier Instant Retrieval per-GB retrieval fee** reverses Random Forest's modeled 8.8% advantage over Intelligent-Tiering into a 12.3% disadvantage. A **2× Glacier Instant Retrieval storage rate** also reverses it (10.8% disadvantage). These are not actual AWS price changes, but show that baseline ranking is sensitive to the cost model. Transition fee doubling did not reverse the result in this particular cohort.

Full outputs: `results/fee_stress/fee_stress_results.csv`, and explanations in `SIZE_SENSITIVITY_REPORT.md`.
