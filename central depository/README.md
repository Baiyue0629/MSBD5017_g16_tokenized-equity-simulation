# Central Depository Model Simulator

## 1. Introduction
This project simulates the lifecycle of Central Despository (CSD) equity tokens, from investor order to settlement, and then secondary trading. 500 Monte Carlo simulations are run with seeds 1 to 500, and results are aggregated with mean, standard deviation, median, 5-th percentile and 95-th percentile.

## 2. File Structure
This directory consists of the following files:
* `central_depository_experiment_parameters.csv`: parameters of each scenerio used in our project. Feel free to edit the numbers to test it yourself.  
⚠️ Avoid changing the scenario names as other scripts may depend on the exact scenario names
* `central_depository_simulation.py`: simulation engine, with parameters of the CSD model hardcoded
* `run_simulation.py`: main script for running 500 simulations and summarizing the results

## 3. System Requirements
Python 3.8+ with the following libraries are required:
* Numpy 1.21+
* Pandas 1.3+

To install the dependencies, run in the terminal:  
```pip install numpy pandas```  
or  
```py -m pip install numpy pandas```

## Procedure to Test the Code
Place all the files into the same directory, and then execute  
`py run_simulation.py`

## Outputs
Two CSV files are generated:
| File | Description |
|------|-------------|
|`central_depository_monte_carlo_raw.csv`|Raw output of all 500 runs for each scenario|
|`central_depository_monte_carlo_summary.csv`|Aggregated output across all 500 runs for each scenario|
