# Native On-chain Equity Registry

## 1. Overview

This project implements a Monte Carlo simulation of a Native On-chain Equity Registry model for tokenized equity trading.

The simulation evaluates settlement performance and market behavior under five scenarios:

- Baseline
- High Trading Volume
- Policy Change
- Operational Failure
- Market Stress

Each scenario is tested with 500 simulation runs and 50,000 orders per run.

## 2. Requirements

- Python 3.9+
- NumPy
- Pandas
- Numba

Install the dependencies:

```bash
py -m pip install numpy pandas numba
```

## 3. How to Run

Run the simulation:

```bash
py native_onchain_monte_carlo.py
```

The script automatically executes all five scenarios and generates the result files in the same directory.

No separate compilation or blockchain deployment is required.

## 4. Output Files

The simulation generates three CSV files:

- `native_onchain_monte_carlo_raw_results.csv` – Results from all individual simulation runs.
- `native_onchain_simulation_summary.csv` – Summary statistics, including mean, standard deviation, median, P5, and P95.
- `native_onchain_experiment_parameters.csv` – Simulation parameters used in the experiments.

## 5. Testing

To test the system, run the simulation using the command above.

Check that all five scenarios complete successfully and that the three CSV output files are generated.
