"""
Monte Carlo Replication Runner (500 Runs: Seeds 1 to 500)
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from central_depository_simulation import (
    CSDArchitectureParams,
    PairedOrderBookEngine,
    CentralDepositorySimulator,
    load_scenarios_from_csv,
)

def aggregate_monte_carlo_summary(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates raw Monte Carlo runs by (Model, Scenario) into Mean, Std, Median,
    P5, and P95
    """
    group_cols = ["Model", "Scenario"]
    exclude_cols = {"Model", "Scenario", "Seed"}
    metric_cols = [col for col in raw_df.columns if col not in exclude_cols]

    summary_rows: List[Dict[str, object]] = []
    for (model_name, scenario_name), group in raw_df.groupby(group_cols, sort=False):
        row_dict: Dict[str, object] = {
            "Model": model_name,
            "Scenario": scenario_name,
            "Simulation Count": len(group),
        }
        for col in metric_cols:
            series = group[col].dropna()
            if len(series) == 0:
                row_dict[f"{col}_Mean"] = np.nan
                row_dict[f"{col}_Std"] = np.nan
                row_dict[f"{col}_Median"] = np.nan
                row_dict[f"{col}_P5"] = np.nan
                row_dict[f"{col}_P95"] = np.nan
            else:
                row_dict[f"{col}_Mean"] = float(series.mean())
                row_dict[f"{col}_Std"] = float(series.std(ddof=1)) if len(series) > 1 else 0.0
                row_dict[f"{col}_Median"] = float(series.median())
                row_dict[f"{col}_P5"] = float(np.percentile(series, 5))
                row_dict[f"{col}_P95"] = float(np.percentile(series, 95))
        summary_rows.append(row_dict)

    return pd.DataFrame(summary_rows)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    param_csv_path = base_dir / "central_depository_experiment_parameters.csv"

    scenarios = load_scenarios_from_csv(param_csv_path)
    csd_arch = CSDArchitectureParams()
    lob_engine = PairedOrderBookEngine()

    seeds = range(1, 501)
    raw_records: List[Dict[str, object]] = []

    print(f"Running 500 Monte Carlo replications across {len(scenarios)} scenarios...")
    for sc in scenarios:
        for seed in seeds:
            # Instantiate simulator with the exact seed for this replication
            simulator = CentralDepositorySimulator(
                arch=csd_arch,
                market_engine=lob_engine,
                seed=seed,
            )
            run_result = simulator.evaluate_scenario(sc)
            run_result["Seed"] = seed
            raw_records.append(run_result)

        print(f"  Completed scenario: {sc.name} (500 runs)")

    raw_df = pd.DataFrame(raw_records)
    # Reorder columns so Model, Scenario, and Seed appear first
    leading_cols = ["Model", "Scenario", "Seed"]
    remaining_cols = [c for c in raw_df.columns if c not in leading_cols]
    raw_df = raw_df[leading_cols + remaining_cols]

    summary_df = aggregate_monte_carlo_summary(raw_df)

    raw_path = base_dir / "central_depository_monte_carlo_raw.csv"
    summary_path = base_dir / "central_depository_monte_carlo_summary.csv"

    raw_df.to_csv(raw_path, index=False, float_format="%.6f")
    summary_df.to_csv(summary_path, index=False, float_format="%.6f")

    print(f"\n=== Completed 500-Run Monte Carlo Simulation ({csd_arch.model_name}) ===")
    print(f"Raw runs saved to     : {raw_path} ({len(raw_df)} rows)")
    print(f"Summary stats saved to: {summary_path} ({len(summary_df)} rows)")


if __name__ == "__main__":
    main()