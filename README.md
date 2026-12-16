# When Does Smarter Storage Tiering Outperform Amazon S3 Intelligent-Tiering?

CSCI 5144 Cloud Computing — Fall 2026  
Jerich Bryant, Hugo Artajona Sazatornil, Harris Li

This project studies when a predictive storage-tiering policy can reduce *modeled* Amazon S3 costs compared with S3 Intelligent-Tiering and simpler fixed rules. We first built a daily Python cost simulator with four baseline policies, then added a cost-aware three-class controller, alternative access predictors, and a Random Forest model. We evaluate the policies using synthetic workloads and observed CLUE-LDS file-access histories paired with sampled IBM object sizes.

**This is a simulation study, not an AWS deployment.** Costs are based on illustrative AWS-like pricing assumptions, not actual S3 bills.

## Setup

Use Python 3.10+ and install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The requirements include NumPy and scikit-learn for the ML experiments and matplotlib for figures. No AWS account or credentials are required. The final branch has **83 passing unit tests**, covering both the original simulator and the extensions.

Run commands below from the repository root. On Windows, use `py` instead of `python` if needed; the project was also tested in Ubuntu/WSL.

## Storage policies

The original `simulator.py` retains four policies:

- **Standard:** keep every object in S3 Standard.
- **Lifecycle:** move eligible objects to Standard-IA at age 30 days, without promoting them later.
- **Modeled Intelligent-Tiering:** use 30- and 90-day inactivity thresholds for Frequent, Infrequent, and Archive Instant Access tiers, with an eligible-object monitoring charge.
- **Adaptive EWMA (two classes):** estimate future access demand using EWMA (alpha = 0.2) and choose between Standard and Standard-IA when the projected savings exceed 10%, subject to inactivity rules.

The final-project extension adds `multiclass_policy.py`. Its cost-aware controller can select among **S3 Standard, Standard-IA, and Glacier Instant Retrieval**, while accounting for request and retrieval costs, transition charges, and minimum billed storage durations. It uses a 90-day cost horizon, a 10% required improvement, and inactivity/residence-time guards. Glacier Instant Retrieval here is a selectable storage class, not Intelligent-Tiering's internal Archive Instant Access tier.

The additional access forecasting methods are:

- **Single EWMA:** the basic access-rate forecast.
- **Dual and burst-aware EWMA:** retain longer-term history to handle recurring activity.
- **Random Forest:** regression on historical read counts, EWMAs, recency, and recent activity. The final experiments use 50 trees, maximum depth 9, and minimum leaf size 12.

The multiclass decision and cost logic stays the same when comparing EWMA and Random Forest; the access forecast is what changes.

## Workloads and evaluation

### Synthetic workloads

The generator in `simulator.py` produces hot, cold, bursty, cooling, and mixed read patterns. The original midterm evaluation covered 466 runs across the main experiment, parameter sweeps, and retention horizons. Final experiments add multiclass comparisons and predictor evaluations on separate training and evaluation seeds.

### Observed access traces

We use a 1/128 hash-bucket sample of **CLUE-LDS** file-access logs: 94,071 observed access events and 14,256 anonymized object IDs. CLUE-LDS does not give us the object sizes needed for the cost model, so sizes are assigned from a separate sample of 543 IBM Cloud Object Storage objects. These are **assigned sizes, not the original CLUE file sizes**.

For each evaluated window, objects are selected using only accesses in the preceding 90 days. They are then modeled as newly uploaded to Standard and retained for the evaluation horizon. Each observed file access is treated as a full-object simulated GET. The January 2019 cohort has 5,841 selected objects and 12,579 observed accesses over 180 days.

The final chronological evaluation uses seven nonoverlapping 180-day windows beginning in January and July of 2019–2021 and January 2022. Random Forest is compared using either a fixed 2018 training model or a model retrained on the preceding calendar year. The size-sensitivity evaluation repeats the seven windows with five independent IBM size assignments (35 combinations). Additional experiments vary Glacier pricing assumptions and compare against simple fixed Glacier-transition rules.

## Reproducing the experiments

After installing dependencies, run the parts you need:

```bash
# Core simulator and original synthetic baselines
python simulator.py --output results

# CLUE + IBM replay of the original four policies
python real_trace.py
python run_real_sensitivity.py

# Final extensions: policies and access predictors
python run_multiclass_experiments.py
python evaluate_predictors.py
python run_ml_experiments.py

# Final-paper validation and robustness experiments
python validate_ml_generalization.py
python validate_ibm_size_seeds.py
python stress_aws_price_assumptions.py

# All unit tests
python -m unittest discover -s tests -v
```

`run_multiclass_experiments.py --quick` is available for a smaller initial run. The full scripts regenerate CSV outputs and figures in their respective subfolders under `results/`. The final-branch repository also includes the experiment CSVs, settings, and figures used to prepare the paper. Timing results depend on the machine and should not be interpreted as AWS infrastructure cost.

Key generated output folders:

| Folder | Contents |
| --- | --- |
| `results/multiclass/` | Three-class comparisons on synthetic and CLUE-based workloads |
| `results/prediction/` | EWMA, dual-EWMA, and burst-aware predictor comparisons |
| `results/ml/` | Random Forest and EWMA cost/forecast experiments |
| `results/ml_validation/` | Seven-cohort chronological validation, timing, and figures |
| `results/size_sensitivity/` | Five IBM size assignments across seven windows |
| `results/fee_stress/` | Hypothetical Glacier pricing sensitivity |

The original core simulator can also import a custom trace:

```bash
python simulator.py --trace results/example_trace --days 180
```

A trace folder should contain `objects.csv` with `id,size_bytes` and `reads.csv` with `day,object_id,count` (zero-based days and nonnegative counts). Generate the example trace with the core simulator first if it is not already present.

## Main findings

- Expanding the adaptive policy to include Glacier Instant Retrieval substantially reduces long-horizon costs in the original cold CLUE-based cohort, but a simple Glacier-after-30-days rule is cheaper in that cohort.
- With the original IBM size assignment, annually retrained Random Forest is cheaper than multiclass EWMA in six of seven chronological windows and cheaper than modeled Intelligent-Tiering in all seven, **before additional ML overhead**.
- Across five IBM size assignments and seven windows, annual Random Forest is cheaper than multiclass EWMA in **28/35** combinations, modeled Intelligent-Tiering in **30/35**, and fixed Glacier at day 30 in **27/35**.
- The original-size seven-window comparison saves only **$0.2466** over multiclass EWMA in aggregate. A small amount of additional controller/ML overhead could eliminate this advantage.
- Rankings change with object-size assignments and Glacier rate assumptions. A more complex predictor is therefore not consistently the cheapest policy.

These figures compare **separately initialized simulated cohorts**. Summing their costs is descriptive, not a continuously measured multi-year bill.

## Important assumptions and limitations

- Prices are illustrative US-East-like inputs in `simulator.py` and `multiclass_policy.py`. The simulator uses 30-day billing months and converts byte counts using `2**30` bytes per modeled GB/GiB unit.
- We model storage, requests, retrieval, migrations, minimum-duration billing, and Intelligent-Tiering monitoring. Some AWS operating charges and actual implementation constraints are outside the model.
- The traces contain file-access events rather than verified S3 GETs. Object sizes, full-object GET behavior, and object lifetimes are modeled assumptions; we do not preserve the real relationship between file size and popularity.
- The custom per-object controller has not been deployed on AWS. Feature collection, training, orchestration, and API/monitoring overhead have not been billed or measured in a production setting.
- Chronological training prevents evaluation-period lookahead in the model, but some evaluation windows were explored during development and should not be called a completely untouched project-wide holdout.

More detail is in `REAL_TRACE_METHOD.md`, `FINAL_MULTICLASS_METHOD.md`, `PREDICTION_EXTENSION.md`, `ML_EXTENSION.md`, `ML_VALIDATION_REPORT.md`, `SIZE_SENSITIVITY_REPORT.md`, and `AWS_COST_AUDIT.md`.

## Main files

- `simulator.py` — original four policies, billing model, synthetic traces, and import/export.
- `real_trace.py` — preparation and replay of CLUE-based evaluation cohorts.
- `multiclass_policy.py` — three-class cost-aware policy and fixed Glacier controls.
- `access_prediction.py` — EWMA-family predictors.
- `ml_access.py` — Random Forest features, training, and online inference.
- `run_*`, `evaluate_predictors.py`, `validate_*`, and `stress_aws_price_assumptions.py` — experiment and validation scripts.
- `tests/` — 83 automated tests of the original and final-project code.

Data sources: [CLUE-LDS (Zenodo)](https://zenodo.org/records/7119953) and [IBM Object Store Traces (SNIA IOTTA)](http://iotta.snia.org/tracetypes/17)
