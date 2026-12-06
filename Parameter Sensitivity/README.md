# Tokenized Equity Parameter Sensitivity Analysis

## 1. Overview

This project performs parameter sensitivity analysis on three tokenized equity models:

1. Custodian-Backed Tracker
2. Central-Depository Model
3. Native On-chain Equity Registry

The experiments use a One-Factor-at-a-Time (OAT) approach to evaluate how changes in key parameters affect settlement performance and secondary market behavior.

## 2. Experiment Settings

- 5 sensitivity experiments
- 5 parameter levels per experiment
- 500 Monte Carlo replications per level
- Random seeds: 1–500
- 50,000 orders per replication
- 3 models evaluated

**Total: 37,500 model runs.**

The five sensitivity experiments are:

| Scenario | Parameter | Tested Values |
|---|---|---|
| High Trading Volume | Arrival Rate (tx/s) | 70, 85, 95, 105, 120 |
| Policy Change | Investor Eligibility Ratio (%) | 70, 80, 88, 95, 100 |
| Operational Failure | Capacity Multiplier | 0.3, 0.4, 0.5, 0.6, 0.7 |
| Market Stress | Market Depth Multiplier | 0.5, 0.6, 0.7, 0.8, 0.9 |
| Market Stress | Spread Multiplier | 1.0, 1.15, 1.25, 1.5, 1.75 |

## 3. Requirements

- Python 3.10+
- NumPy
- Pandas
- Numba

Install the dependencies:

```bash
py -m pip install numpy pandas numba
```

## 4. Input Files

The script requires three model packages as input:

- Central-Depository Model
- Native On-chain Equity Registry
- Custodian-Backed Tracker

Download the corresponding ZIP files from this repository and place them in the same directory as `run_sensitivity_analysis.py`.

**Important:** The ZIP filenames must match the filenames specified in the script. If you rename any ZIP file, update its corresponding filename in `run_sensitivity_analysis.py` as well.

The script automatically extracts the three model packages into the `model_sources` directory before running the experiments.

## 5. How to Run

Run the experiment using:

```bash
py run_sensitivity_analysis.py
```

The script executes all five sensitivity experiments across the three models and saves the results in the `rerun_outputs` directory.

## 6. Output Files

The following CSV files are generated:

- `sensitivity_raw_results.csv` – Raw results from all 37,500 model runs.
- `sensitivity_summary_all_statistics.csv` – Summary statistics for all numerical metrics, including mean, standard deviation, median, P5, and P95.
- `sensitivity_summary_common_metrics.csv` – Summary statistics for key metrics shared across the three models.

## 7. Testing

To verify the experiment:

1. Run the script using the command above.
2. Check that all five sensitivity experiments complete successfully.
3. Confirm that the three CSV output files are generated in `rerun_outputs`.

The full experiment may take several minutes depending on CPU performance.
