# Stakeholder-Weighted Scorer

## 1. Introduction
This project calculates the stakeholder-weighted scores for securities regulators, institutional issuers, and active traders, using the simulation output for different models.

## 2. File Structure
This directory consists of the following files:
| File | Description |
|------|-------------|
|`central_depository_monte_carlo_summary.csv`|Simulation scores of the Central-Depository model|
|`custodian_monte_carlo_summary.csv`|Simulation scores of the Central-Depository model|
|`native_onchain_monte_carlo_summary.csv`|Simulation scores of the Native On-Chain Registry model|
|`stakeholder_weighted_score.py`|Main script for computing the stakeholder-weighted scores|

Feel free to edit the numbers in the CSV files, or directly copy the numeric outputs from the simulation engines. However, note the following points:  
<ul class="warning">
    <li>DO NOT edit the model names and scenario names.</li>
    <li>DO NOT place other CSV files with the word "summary" in their names into the same directory. The program automatically reads all CSV files with the word "summary".</li>
    <li>AVOID directly copying the CSV files from the simulation outputs into this directory, as the format of the simulation outputs may be incompatible with the script.</li>
</ul>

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
`py stakeholder_weighted_score.py`

## Outputs
Two CSV files are generated:
| File | Description |
|------|-------------|
|`stakeholder_overall_ranking.csv`|Weighted scores for each stakeholder with ranking of each model, averaged across all scenarios|
|`stakeholder_scores_by_scenario.csv`|Stakeholder-weighted scores of each scenario|

<style>
    ul.warning {
        list-style: None;
    }

    ul.warning>li:before {
        content: "⚠️";
        padding-right: 5px;
    }
</style>
