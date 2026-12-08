"""
Stakeholder-Weighted Scoring Engine for Equity Tokenization Models
- Loads summary.csv files from multiple tokenization models
- Normalizes 6 common metrics (0-100) within each scenario using Min-Max scaling
- Computes weighted composite scores across 3 stakeholder profiles:
    1. Securities Regulator
    2. Institutional Issuer / Custodian
    3. Active / Retail Trader
- Exports detailed and overall ranking tables to CSV
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd


# ==========================================
# 1. INPUT FILES & STAKEHOLDER WEIGHTS
# ==========================================
# Automatically loads any "*summary*.csv" in the folder, or specify exact filenames here:
AUTO_DISCOVER_PATTERN = "*summary*.csv"

# Ordering of output
MODEL_ORDER = [
    "Custodian-Backed Tracker",
    "Central-Depository Model",
    "Native On-chain Equity Registry",
]

SCENARIO_ORDER = [
    "Baseline",
    "High Trading Volume",
    "Policy Change",
    "Operational Failure",
    "Market Stress",
]

# Target ineligible investor rate in Policy Change scenario
# 1 - investor_eligibility_ratio = 1 - 0.88 = 12.0%
POLICY_CHANGE_TARGET_REJECTION_PCT = 12.0

# weights assigned to each criterion by each stakeholder
# sum of weights = 1 for each stakeholder
STAKEHOLDER_PROFILES: Dict[str, Dict[str, float]] = {
    # regulators prioritize systematic stability and compilance
    "Securities Regulator": {
        "score_latency": 0.10,
        "score_reliability": 0.35,
        "score_cost": 0.05,
        "score_liquidity": 0.10,
        "score_spread": 0.05,
        "score_compliance": 0.35,
    },
    # issuers care about operational certainty and operating fees
    "Institutional Issuer": {
        "score_latency": 0.15,
        "score_reliability": 0.30,
        "score_cost": 0.30,
        "score_liquidity": 0.10,
        "score_spread": 0.05,
        "score_compliance": 0.10,
    },
    # traders optimize instant execution, tight bid-ask spread and low fees
    "Active Trader": {
        "score_latency": 0.30,
        "score_reliability": 0.10,
        "score_cost": 0.30,
        "score_liquidity": 0.15,
        "score_spread": 0.15,
        "score_compliance": 0.00,
    },
}


# ==========================================
# 2. NORMALIZATION & SCORING FUNCTIONS
# ==========================================
def min_max_normalize(series: pd.Series, higher_is_better: bool) -> pd.Series:
    """Normalizes a numeric series onto a 0-100 scale. Ties default to 100.0."""
    min_val = series.min()
    max_val = series.max()
    if np.isclose(max_val, min_val) or pd.isna(min_val) or pd.isna(max_val):
        return pd.Series(100.0, index=series.index)
    if higher_is_better:
        return ((series - min_val) / (max_val - min_val)) * 100.0
    return ((max_val - series) / (max_val - min_val)) * 100.0


def compute_normalized_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Computes normalized 0-100 KPI sub-scores within each Scenario."""
    scored_groups: List[pd.DataFrame] = []

    for scenario_name, group in df.groupby("Scenario", sort=False):
        g = group.copy()

        # 1. Latency (lower is better)
        g["score_latency"] = min_max_normalize(
            g["Average Settlement Time (s)_Mean"], higher_is_better=False
        )

        # 2. Reliability (lower failed settlement rate is better)
        g["score_reliability"] = min_max_normalize(
            g["Failed Settlement Rate (%)_Mean"], higher_is_better=False
        )

        # 3. Cost Efficiency (lower transaction cost is better)
        g["score_cost"] = min_max_normalize(
            g["Average Transaction Cost per Successful Settlement (USD)_Mean"],
            higher_is_better=False,
        )

        # 4. Secondary Liquidity (higher trading volume is better)
        g["score_liquidity"] = min_max_normalize(
            g["Secondary Market Trading Volume (shares)_Mean"], higher_is_better=True
        )

        # 5. Execution Quality (tighter bid-ask spread is better)
        g["score_spread"] = min_max_normalize(
            g["Bid-Ask Spread (%)_Mean"], higher_is_better=False
        )

        # 6. Compliance Enforcement Accuracy
        # In Policy Change, target rejection is 12.0%; in other scenarios, target is 0.0%
        target_rej = (
            POLICY_CHANGE_TARGET_REJECTION_PCT
            if str(scenario_name).strip().lower() == "policy change"
            else 0.0
        )
        rejection_error = (g["Compliance Rejection Rate (%)_Mean"] - target_rej).abs()
        g["score_compliance"] = min_max_normalize(rejection_error, higher_is_better=False)

        scored_groups.append(g)

    return pd.concat(scored_groups, ignore_index=True)


def apply_stakeholder_weights(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Applies stakeholder weight dictionaries to normalized sub-scores."""
    result = scored_df[
        [
            "Model",
            "Scenario",
            "score_latency",
            "score_reliability",
            "score_cost",
            "score_liquidity",
            "score_spread",
            "score_compliance",
        ]
    ].copy()

    for stakeholder, weights in STAKEHOLDER_PROFILES.items():
        weighted_sum = sum(
            result[metric] * weight for metric, weight in weights.items()
        )
        result[f"{stakeholder} Score"] = weighted_sum.round(2)

    # Round sub-scores for clean presentation
    sub_cols = [c for c in result.columns if c.startswith("score_")]
    result[sub_cols] = result[sub_cols].round(2)
    return result

# ==========================================
# 3. SORT BY MODEL AND SCENARIO
# ==========================================
def apply_custom_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Sorts DataFrame by predefined Model and Scenario order."""
    out = df.copy()
    if "Model" in out.columns:
        out["Model"] = pd.Categorical(out["Model"], categories=MODEL_ORDER, ordered=True)
    if "Scenario" in out.columns:
        out["Scenario"] = pd.Categorical(out["Scenario"], categories=SCENARIO_ORDER, ordered=True)
    sort_cols = [c for c in ["Model", "Scenario"] if c in out.columns]
    return out.sort_values(sort_cols).reset_index(drop=True)

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_files = sorted(base_dir.glob(AUTO_DISCOVER_PATTERN))

    # Exclude output files if re-running in the same directory
    csv_files = [
        f for f in csv_files if not f.name.startswith("stakeholder_")
    ]

    if not csv_files:
        raise FileNotFoundError(
            f"No summary CSV files matching '{AUTO_DISCOVER_PATTERN}' found in {base_dir}"
        )

    print("Loading model summary CSVs:")
    dfs = []
    for f in csv_files:
        print(f"  - {f.name}")
        dfs.append(pd.read_csv(f))

    combined_df = pd.concat(dfs, ignore_index=True)
    # Deduplicate in case the same model summary was loaded twice
    combined_df = combined_df.drop_duplicates(subset=["Model", "Scenario"], keep="last")

    normalized_df = compute_normalized_kpis(combined_df)
    detailed_scores_df = apply_stakeholder_weights(normalized_df)

    # Compute overall cross-scenario average score per model
    score_cols = [f"{s} Score" for s in STAKEHOLDER_PROFILES.keys()]
    overall_df = (
        detailed_scores_df.groupby("Model", sort=False)[score_cols]
        .mean()
        .round(2)
        .reset_index()
    )

    # Add rank columns (1 = Best)
    for col in score_cols:
        overall_df[f"{col} Rank"] = (
            overall_df[col].rank(ascending=False, method="min").astype(int)
        )

    detailed_scores_df = apply_custom_sort(detailed_scores_df)
    overall_df = apply_custom_sort(overall_df)

    detailed_path = base_dir / "stakeholder_scores_by_scenario.csv"
    overall_path = base_dir / "stakeholder_overall_ranking.csv"

    detailed_scores_df.to_csv(detailed_path, index=False)
    overall_df.to_csv(overall_path, index=False)

    print(f"\nSaved detailed scores : {detailed_path}")
    print(f"Saved overall rankings: {overall_path}")


if __name__ == "__main__":
    main()
