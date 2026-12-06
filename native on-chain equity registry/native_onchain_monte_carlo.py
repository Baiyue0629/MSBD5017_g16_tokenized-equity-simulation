"""
Native On-chain Equity Registry: Monte Carlo simulation (Five-Scenario Plan)

Requirements:
    py -m pip install numpy pandas numba
    py native_onchain_monte_carlo.py

IMPORTANT:
- All numeric parameters are illustrative assumptions, not measured blockchain benchmarks.
- Common market settings follow Group Experiment Plan V1.0:
    * 50,000 submitted market orders per run; 500 runs per scenario
    * Arrival rates: 20 tx/s (normal) and 95 tx/s (high volume)
    * Baseline: fully eligible investors, normal market, stable stock price, no operational failure
    * Random seeds 1-500 for each scenario; report mean, sample standard deviation, median, P5, and P95.\n    * Five scenarios: Baseline, High Trading Volume, Policy Change,
      Operational Failure, and Market Stress
    * Equal initial buy/sell order proportions
- Native On-chain model-specific assumptions:
    * Normal network capacity: 100 tx/s
    * 2-second block interval, 2 confirmation blocks
    * Base network fee: $0.15; compliance cost: $0.05
    * Base quoted bid-ask spread: 0.20%
    * Reference equity/token price: $100
- This is a simplified educational simulation, not a production blockchain or exchange.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

N_ORDERS = 50_000
N_RUNS = 500
RANDOM_SEEDS = range(1, N_RUNS + 1)


@njit
def calculate_finish_times(arrivals, service_times):
    """FCFS single-server queue completion times (compiled for speed)."""
    n = len(arrivals)
    finish_times = np.empty(n)
    previous_finish = 0.0
    for i in range(n):
        start_time = max(arrivals[i], previous_finish)
        previous_finish = start_time + service_times[i]
        finish_times[i] = previous_finish
    return finish_times

# Native On-chain model-specific parameters (illustrative)
NORMAL_NETWORK_CAPACITY_TPS = 100.0
BLOCK_INTERVAL_SEC = 2.0
CONFIRMATION_BLOCKS = 2
FINALITY_DELAY_SEC = BLOCK_INTERVAL_SEC * CONFIRMATION_BLOCKS
BASE_TX_FEE_USD = 0.15
COMPLIANCE_COST_USD = 0.05

# Simplified secondary-market assumptions (illustrative)
REFERENCE_PRICE_USD = 100.0
BASE_BID_ASK_SPREAD_PCT = 0.002       # 0.20% relative spread
ORDER_SIZE_MIN = 1
ORDER_SIZE_MAX = 100                 # shares per order
BASE_MARKET_DEPTH_SHARES = 20_000.0
BUY_SELL_RATIO = 0.50                 # 50% buy orders, 50% sell orders
BASE_LIMIT_PRICE_VOLATILITY = 0.002   # 0.20% around reference price

SCENARIOS = {
    "Baseline": {
        "arrival_rate_tps": 20.0,
        "eligible_investor_ratio": 1.00,
        "transaction_failure_probability": 0.0,
        "false_rejection_probability": 0.0,
        "capacity_multiplier": 1.00,
        "market_depth_multiplier": 1.00,
        "spread_multiplier": 1.00,
        "extra_operational_delay_sec": 0.0,
        "underlying_price_volatility": 0.0,
    },
    "High Trading Volume": {
        "arrival_rate_tps": 95.0,
        "eligible_investor_ratio": 1.00,
        "transaction_failure_probability": 0.015,
        "false_rejection_probability": 0.0,
        "capacity_multiplier": 1.00,
        "market_depth_multiplier": 1.00,
        "spread_multiplier": 1.00,
        "extra_operational_delay_sec": 0.0,
        "underlying_price_volatility": 0.0,
    },
    "Policy Change": {
        "arrival_rate_tps": 20.0,
        "eligible_investor_ratio": 0.88,
        "transaction_failure_probability": 0.005,
        "false_rejection_probability": 0.005,
        "capacity_multiplier": 1.00,
        "market_depth_multiplier": 1.00,
        "spread_multiplier": 1.00,
        "extra_operational_delay_sec": 0.0,
        "underlying_price_volatility": 0.0,
    },
    "Operational Failure": {
        "arrival_rate_tps": 20.0,
        "eligible_investor_ratio": 1.00,
        "transaction_failure_probability": 0.03,
        "false_rejection_probability": 0.0,
        "capacity_multiplier": 0.50,
        "market_depth_multiplier": 1.00,
        "spread_multiplier": 1.00,
        "extra_operational_delay_sec": 2.0,
        "underlying_price_volatility": 0.0,
    },
    "Market Stress": {
        "arrival_rate_tps": 20.0,
        "eligible_investor_ratio": 1.00,
        "transaction_failure_probability": 0.005,
        "false_rejection_probability": 0.0,
        "capacity_multiplier": 1.00,
        "market_depth_multiplier": 0.70,
        "spread_multiplier": 1.25,
        "extra_operational_delay_sec": 0.0,
        "underlying_price_volatility": 0.01,
    },
}


def simulate_secondary_market(n_orders, scenario, rng, successful_order_mask):
    """
    Simplified paired-order limit-order-book approximation:
    - Orders are split equally into buy and sell sides.
    - Each buy/sell pair can trade if bid >= ask.
    - Execution price is the midpoint of the two submitted limit prices.
    - Market depth and quoted spread vary by scenario.
    This is a deliberately simplified matching model, not a full exchange LOB.
    """
    n_pairs = n_orders // 2
    underlying_returns = rng.normal(
        0.0, scenario["underlying_price_volatility"], n_pairs
    )
    pair_reference_prices = REFERENCE_PRICE_USD * (1.0 + underlying_returns)
    buy_limits = pair_reference_prices * (
        1.0 + rng.normal(0.0, BASE_LIMIT_PRICE_VOLATILITY, n_pairs)
    )
    sell_limits = pair_reference_prices * (
        1.0 + rng.normal(0.0, BASE_LIMIT_PRICE_VOLATILITY, n_pairs)
    )

    buy_sizes = rng.integers(ORDER_SIZE_MIN, ORDER_SIZE_MAX + 1, n_pairs)
    sell_sizes = rng.integers(ORDER_SIZE_MIN, ORDER_SIZE_MAX + 1, n_pairs)
    # Pair order i on the buy side with order i on the sell side.
    # A pair can trade only if both orders passed compliance and settlement.
    pair_success = (
        successful_order_mask[:n_pairs]
        & successful_order_mask[n_pairs:2 * n_pairs]
    )
    matched = (buy_limits >= sell_limits) & pair_success

    traded_sizes = np.minimum(buy_sizes, sell_sizes)[matched]
    execution_prices = (
        (buy_limits[matched] + sell_limits[matched]) / 2.0
    )

    depth = BASE_MARKET_DEPTH_SHARES * scenario["market_depth_multiplier"]
    total_volume = float(traded_sizes.sum())

    # Simple square-root-style impact proxy; explicitly a toy assumption.
    price_impact = (
        0.0 if total_volume == 0
        else min(0.05, 0.001 * np.sqrt(total_volume / max(depth, 1.0)))
    )

    quoted_spread = (
        BASE_BID_ASK_SPREAD_PCT * scenario["spread_multiplier"]
        + 2.0 * price_impact
    )
    avg_execution_price = (
        float(execution_prices.mean()) if len(execution_prices) else np.nan
    )

    return {
        "Matched Order Pairs": int(matched.sum()),
        "Secondary Market Trading Volume (shares)": total_volume,
        "Bid-Ask Spread (%)": quoted_spread * 100.0,
        "Price Impact (%)": price_impact * 100.0,
        "Average Execution Price (USD)": avg_execution_price,
        "Market Depth Assumption (shares)": depth,
    }


def simulate_scenario(name, p, rng):
    n = N_ORDERS

    # Generate common market order arrivals.
    all_arrivals = np.cumsum(
        rng.exponential(1.0 / p["arrival_rate_tps"], size=n)
    )

    # Investor eligibility screening happens before network submission.
    eligible = rng.random(n) < p["eligible_investor_ratio"]
    false_rejected = eligible & (
        rng.random(n) < p["false_rejection_probability"]
    )
    submitted_mask = eligible & (~false_rejected)
    submitted_arrivals = all_arrivals[submitted_mask]
    submitted_n = len(submitted_arrivals)

    # Model-specific network capacity; Operational Failure reduces it by 50%.
    network_capacity = (
        NORMAL_NETWORK_CAPACITY_TPS * p["capacity_multiplier"]
    )

    # FCFS single-server queue with exponential service times.
    service_times = rng.exponential(1.0 / network_capacity, size=submitted_n)
    finish_times = calculate_finish_times(submitted_arrivals, service_times)

    latency = (
        finish_times - submitted_arrivals
        + FINALITY_DELAY_SEC
        + p["extra_operational_delay_sec"]
    )

    failed = (
        rng.random(submitted_n)
        < p["transaction_failure_probability"]
    )
    successful = ~failed

    # Map submitted-order outcomes back to the original 50,000-order set.
    successful_order_mask = np.zeros(n, dtype=bool)
    submitted_indices = np.flatnonzero(submitted_mask)
    successful_order_mask[submitted_indices[successful]] = True
    successful_latency = latency[successful]

    rejected_count = int((~eligible).sum() + false_rejected.sum())
    simulation_duration = float(all_arrivals[-1])

    effective_arrival_rate = submitted_n / simulation_duration
    utilization = effective_arrival_rate / network_capacity

    # Illustrative congestion fee function; not a real blockchain fee schedule.
    fee_multiplier = 1.0 + 4.0 * min(utilization, 1.5) ** 3
    average_tx_fee = BASE_TX_FEE_USD * fee_multiplier
    average_total_cost = average_tx_fee + COMPLIANCE_COST_USD

    # Secondary market is run over the same 50,000 generated orders.
    market = simulate_secondary_market(n, p, rng, successful_order_mask)

    successful_count = int(successful.sum())
    successful_throughput = (
        successful_count / simulation_duration if simulation_duration > 0 else 0.0
    )

    # Transaction cost metric is cost per successful settled transaction.
    # Failed submitted transactions may still incur network fee, so the
    # reported average is a simplified cost allocation over successful trades.
    average_cost_per_success = (
        average_total_cost * submitted_n / successful_count
        if successful_count > 0 else np.nan
    )

    return {
        "Scenario": name,
        "Orders Generated": n,
        "Arrival Rate (tx/s)": p["arrival_rate_tps"],
        "Network Capacity (tx/s)": network_capacity,
        "Network Utilization (%)": utilization * 100.0,
        "Average Settlement Time (s)": (
            float(successful_latency.mean()) if len(successful_latency) else np.nan
        ),
        "P95 Settlement Time (s)": (
            float(np.quantile(successful_latency, 0.95))
            if len(successful_latency) else np.nan
        ),
        "Failed Settlement Rate (%)": (
            float(failed.mean() * 100.0) if submitted_n else 0.0
        ),
        "Successful Throughput (tx/s)": successful_throughput,
        "Average Transaction Cost per Successful Settlement (USD)": average_cost_per_success,
        "Compliance Rejection Rate (%)": rejected_count / n * 100.0,
        "Submitted Transactions": submitted_n,
        "Successful Settlements": successful_count,
        "Compliance Rejections": rejected_count,
        **market,
    }


def build_parameter_table():
    rows = []
    for scenario, p in SCENARIOS.items():
        rows.append({
            "Scenario": scenario,
            "Orders per Run": N_ORDERS,
            "Runs per Scenario": N_RUNS,
            "Random Seeds": "1-500",
            "Arrival Rate (tx/s)": p["arrival_rate_tps"],
            "Investor Eligibility Ratio (%)": p["eligible_investor_ratio"] * 100,
            "Normal Network Capacity (tx/s)": NORMAL_NETWORK_CAPACITY_TPS,
            "Capacity Multiplier": p["capacity_multiplier"],
            "Effective Network Capacity (tx/s)": (
                NORMAL_NETWORK_CAPACITY_TPS * p["capacity_multiplier"]
            ),
            "Transaction Failure Probability (%)": (
                p["transaction_failure_probability"] * 100
            ),
            "False Rejection Probability (%)": (
                p["false_rejection_probability"] * 100
            ),
            "Market Depth (shares)": (
                BASE_MARKET_DEPTH_SHARES * p["market_depth_multiplier"]
            ),
            "Spread Multiplier": p["spread_multiplier"],
            "Underlying Stock Price Volatility (%)": (
                p["underlying_price_volatility"] * 100
            ),
            "Additional Operational Delay (s)": p["extra_operational_delay_sec"],
        })
    return pd.DataFrame(rows)


def run_monte_carlo():
    all_runs = []
    total = len(SCENARIOS) * N_RUNS
    completed = 0

    # Each scenario uses the same seed range (1-500), making the experiment
    # reproducible and allowing seed-by-seed comparisons across scenarios.
    for scenario_name, params in SCENARIOS.items():
        for seed in RANDOM_SEEDS:
            rng = np.random.default_rng(seed)
            result = simulate_scenario(scenario_name, params, rng)
            result["Seed"] = seed
            all_runs.append(result)
            completed += 1
            if completed % 50 == 0 or completed == total:
                print(f"Completed {completed}/{total} simulations")

    return pd.DataFrame(all_runs)


def summarize_results(raw_df):
    # Summarize every numeric output metric across the 500 runs in each scenario.
    # Standard deviation uses the sample definition (ddof=1).
    excluded = {"Seed", "Orders Generated"}
    metric_columns = [
        col for col in raw_df.select_dtypes(include=[np.number]).columns
        if col not in excluded
    ]

    summary_rows = []
    for scenario_name, group in raw_df.groupby("Scenario", sort=False):
        for metric in metric_columns:
            values = group[metric].dropna()
            summary_rows.append({
                "Scenario": scenario_name,
                "Metric": metric,
                "Mean": values.mean(),
                "Standard Deviation": values.std(ddof=1),
                "Median": values.median(),
                "P5": values.quantile(0.05),
                "P95": values.quantile(0.95),
                "Valid Runs": int(values.count()),
            })
    return pd.DataFrame(summary_rows)


def main():
    output_dir = Path(__file__).resolve().parent

    print("Running 500 Monte Carlo repetitions for each of 5 scenarios.")
    print("Random seeds: 1-500")
    raw_df = run_monte_carlo()
    summary_df = summarize_results(raw_df)
    params_df = build_parameter_table()

    raw_path = output_dir / "native_onchain_monte_carlo_raw_results.csv"
    summary_path = output_dir / "native_onchain_simulation_summary.csv"
    params_path = output_dir / "native_onchain_experiment_parameters.csv"

    raw_df.to_csv(raw_path, index=False, float_format="%.8f")
    summary_df.to_csv(summary_path, index=False, float_format="%.8f")
    params_df.to_csv(params_path, index=False, float_format="%.6f")

    # Also print the key metrics in a compact, readable form.
    key_metrics = [
        "Average Settlement Time (s)",
        "P95 Settlement Time (s)",
        "Failed Settlement Rate (%)",
        "Successful Throughput (tx/s)",
        "Average Transaction Cost per Successful Settlement (USD)",
        "Compliance Rejection Rate (%)",
        "Secondary Market Trading Volume (shares)",
        "Bid-Ask Spread (%)",
        "Price Impact (%)",
    ]
    print("\\n=== Monte Carlo Summary (Mean / SD / Median / P5 / P95) ===")
    print(summary_df[summary_df["Metric"].isin(key_metrics)].round(5).to_string(index=False))
    print(f"\\nSaved raw runs: {raw_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved parameters: {params_path}")


if __name__ == "__main__":
    main()
