# Custodian-Backed Tracker Simulation

This project implements a Python Monte Carlo simulation of a custodian-backed equity token model. It simulates token transfer processing, simplified secondary market matching, token price tracking, and issuance and redemption through a custodian.

## Files

| File | Description |
|---|---|
| `custodian_tracker_simulation.py` | Custodian simulation code |
| `custodian_compound_parameters.csv` | Complete Custodian parameter table |

The parameter table contains the baseline, four individual stress scenarios, and three compound stress scenarios.

## Requirements

Python 3 with NumPy and pandas is required.

```bash
python -m pip install numpy pandas
```

The simulation runs locally or in Google Colab. No compilation, blockchain deployment, wallet, or external market data is required.

## Run the Simulation

Place the code and parameter file in the same directory. Run the following command from that directory.

```bash
python custodian_tracker_simulation.py --parameters custodian_compound_parameters.csv --output-dir results
```

By default, the program performs 500 runs per scenario using seeds 1 through 500. Each run generates 50,000 orders, as specified in the Custodian parameter file. The complete Custodian experiment contains eight scenarios and produces 4,000 run records.

## Google Colab

Upload `custodian_tracker_simulation.py` and `custodian_compound_parameters.csv` to `/content/` and run the following command in a notebook cell.

```python
!python /content/custodian_tracker_simulation.py --parameters /content/custodian_compound_parameters.csv --output-dir /content/results
```

Download the generated files before ending the Colab session.

## Outputs

| File | Description |
|---|---|
| `custodian_monte_carlo_raw.csv` | Metrics from individual simulation runs |
| `custodian_monte_carlo_summary.csv` | Mean, sample standard deviation, median, and percentile summaries |
| `custodian_parameters_used.csv` | Parameter settings, model version, run count, and seeds used |

The outputs include settlement, compliance, market, price tracking, and custody processing metrics. Running the program again with the same output directory overwrites the corresponding output files.
