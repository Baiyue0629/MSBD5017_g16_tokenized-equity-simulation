from pathlib import Path
import argparse
import csv
import numpy as np

N_REPLICATIONS = 500

REFERENCE_PRICE_USD = 100.0
BASE_FINALITY_DELAY_SEC = 4.0
BASE_LIMIT_PRICE_VOLATILITY = 0.002
ORDER_SIZE_MIN = 1
ORDER_SIZE_MAX = 100
MODEL_VERSION = "2.0"
SCENARIO_SET_VERSION = "2"
DEFAULT_PRICE_ADJUSTMENT_SPEED = 0.5


def load_scenarios(csv_path):
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    required = [
        "Scenario", "Orders per Scenario", "Arrival Rate (tx/s)",
        "Investor Eligibility Ratio (%)", "Normal Network Capacity (tx/s)",
        "Capacity Multiplier", "Effective Network Capacity (tx/s)",
        "Transaction Failure Probability (%)", "Market Depth (shares)",
        "Spread Multiplier", "Underlying Stock Price Volatility (%)",
        "Additional Operational Delay (s)", "Secondary Market Trading Fee Rate (%)",
        "alpha", "liquidity", "primary_market_eligibility",
        "correction_strength", "request_sensitivity",
        "processing_delay_days", "daily_processing_capacity",
        "custodian_failure_probability", "issuance_fee_rate", "redemption_fee_rate",
        "initial_custodied_shares", "initial_outstanding_tokens",
        "base_bid_ask_spread_pct", "price_impact_coefficient",
        "order_imbalance_volatility", "trading_periods"
    ]
    missing = [c for c in required if c not in columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    scenarios = []
    for row in rows:
        p = dict(row)
        p["Orders per Scenario"] = int(p["Orders per Scenario"])
        for key in [
            "Investor Eligibility Ratio (%)",
            "Transaction Failure Probability (%)",
            "Underlying Stock Price Volatility (%)",
            "Secondary Market Trading Fee Rate (%)"
        ]:
            p[key] = float(p[key]) / 100.0
        p["price_adjustment_speed"] = float(
            p.get("price_adjustment_speed", DEFAULT_PRICE_ADJUSTMENT_SPEED)
        )
        if not 0.0 <= p["price_adjustment_speed"] <= 1.0:
            raise ValueError("price_adjustment_speed must be between 0 and 1")
        if int(p["Orders per Scenario"]) <= 0 or int(p["Orders per Scenario"]) % 2:
            raise ValueError("Orders per Scenario must be a positive even integer")
        for key in ["Arrival Rate (tx/s)", "Effective Network Capacity (tx/s)",
                    "Market Depth (shares)", "liquidity"]:
            if not np.isfinite(float(p[key])) or float(p[key]) <= 0:
                raise ValueError(f"{key} must be positive and finite")
        for key in ["trading_periods", "processing_delay_days"]:
            if float(p[key]) != int(p[key]) or int(p[key]) < (1 if key == "trading_periods" else 0):
                raise ValueError(f"Invalid integer value for {key}")
        for key in ["Investor Eligibility Ratio (%)", "Transaction Failure Probability (%)",
                    "primary_market_eligibility", "custodian_failure_probability"]:
            if not 0.0 <= float(p[key]) <= 1.0:
                raise ValueError(f"{key} must be between 0 and 1")
        for key in ["daily_processing_capacity", "correction_strength", "request_sensitivity",
                    "issuance_fee_rate", "redemption_fee_rate", "base_bid_ask_spread_pct",
                    "Spread Multiplier", "Secondary Market Trading Fee Rate (%)"]:
            if not np.isfinite(float(p[key])) or float(p[key]) < 0:
                raise ValueError(f"{key} must be nonnegative and finite")
        if float(p["initial_outstanding_tokens"]) <= 0:
            raise ValueError("initial_outstanding_tokens must be positive")
        if float(p["initial_custodied_shares"]) < 0:
            raise ValueError("initial_custodied_shares must be nonnegative")
        scenarios.append(p)

    return scenarios


def simulate_order_processing(p, rng):
    n = p["Orders per Scenario"]
    arrival_rate = float(p["Arrival Rate (tx/s)"])
    capacity = float(p["Effective Network Capacity (tx/s)"])
    periods = int(p["trading_periods"])

    eligible = rng.random(n) < p["Investor Eligibility Ratio (%)"]
    submitted_indices = np.flatnonzero(eligible)
    successful_order_mask = np.zeros(n, dtype=bool)
    latency_by_order = np.full(n, np.nan)
    failed_by_order = np.zeros(n, dtype=bool)
    order_groups = np.array_split(np.arange(n), periods)
    total_duration = 0.0
    previous_finish = 0.0

    for group in order_groups:
        arrivals = total_duration + np.cumsum(
            rng.exponential(1.0 / arrival_rate, size=len(group))
        )
        total_duration = float(arrivals[-1]) if len(arrivals) else total_duration
        group_eligible = eligible[group]
        group_submitted_indices = group[group_eligible]
        submitted_arrivals = arrivals[group_eligible]
        submitted_n = len(submitted_arrivals)

        if submitted_n == 0:
            continue

        service_times = rng.exponential(1.0 / capacity, size=submitted_n)
        finish_times = np.empty(submitted_n)

        for i in range(submitted_n):
            previous_finish = max(
                submitted_arrivals[i], previous_finish
            ) + service_times[i]
            finish_times[i] = previous_finish

        latency_by_order[group_submitted_indices] = (
            finish_times - submitted_arrivals
            + BASE_FINALITY_DELAY_SEC
            + float(p["Additional Operational Delay (s)"])
        )

        failed = (
            rng.random(submitted_n)
            < float(p["Transaction Failure Probability (%)"])
        )
        failed_by_order[group_submitted_indices] = failed
        successful_order_mask[group_submitted_indices] = ~failed

    submitted_n = len(submitted_indices)
    successful_count = int(successful_order_mask.sum())
    failed_count = int(failed_by_order.sum())
    utilization = (
        submitted_n / total_duration / capacity
        if total_duration > 0 and capacity > 0 else 0.0
    )
    successful_latencies = latency_by_order[successful_order_mask]
    completion_time = (
        previous_finish + BASE_FINALITY_DELAY_SEC
        + float(p["Additional Operational Delay (s)"])
        if submitted_n else 0.0
    )
    observation_duration = max(total_duration, completion_time)

    metrics = {
        "Orders Generated": n,
        "Arrival Rate (tx/s)": arrival_rate,
        "Network Capacity (tx/s)": capacity,
        "Network Utilization (%)": utilization * 100.0,
        "Average Settlement Time (s)": (
            float(successful_latencies.mean())
            if successful_count else np.nan
        ),
        "P95 Settlement Time (s)": (
            float(np.quantile(successful_latencies, 0.95))
            if successful_count else np.nan
        ),
        "Failed Settlement Rate (%)": (
            failed_count / submitted_n * 100.0
            if submitted_n else 0.0
        ),
        "Successful Throughput (tx/s)": (
            successful_count / observation_duration
            if observation_duration > 0 else 0.0
        ),
        "Successful Settlements / Arrival Window (tx/s)": (
            successful_count / total_duration
            if total_duration > 0 else 0.0
        ),
        "Average Transaction Cost per Successful Settlement (USD)": np.nan,
        "Compliance Rejection Rate (%)": float(
            (~eligible).mean() * 100.0
        ),
        "Submitted Transactions": submitted_n,
        "Successful Settlements": successful_count,
        "Compliance Rejections": int((~eligible).sum()),
        "Network Workload Completion Time (s)": completion_time,
        "Throughput Observation Duration (s)": observation_duration,
    }

    return successful_order_mask, total_duration, metrics


def generate_stock_path(p, rng):
    periods = int(p["trading_periods"])
    volatility = float(p["Underlying Stock Price Volatility (%)"])
    daily_returns = rng.normal(0.0, volatility, periods)
    stock_prices = np.empty(periods + 1)
    stock_prices[0] = REFERENCE_PRICE_USD

    for t in range(1, periods + 1):
        stock_prices[t] = (
            stock_prices[t - 1] * (1.0 + daily_returns[t - 1])
        )

    if np.any(stock_prices <= 0) or not np.all(np.isfinite(stock_prices)):
        raise ValueError("Stock path must remain positive and finite")

    return stock_prices


def simulate_order_book(p, successful_order_mask, stock_prices, rng):
    n = int(p["Orders per Scenario"])
    n_pairs = n // 2
    periods = int(p["trading_periods"])
    pair_reference_prices = np.empty(n_pairs)
    pair_groups = np.array_split(np.arange(n_pairs), periods)

    for t, idx in enumerate(pair_groups):
        pair_reference_prices[idx] = stock_prices[t + 1]

    buy_limits = pair_reference_prices * (
        1.0 + rng.normal(0.0, BASE_LIMIT_PRICE_VOLATILITY, n_pairs)
    )
    sell_limits = pair_reference_prices * (
        1.0 + rng.normal(0.0, BASE_LIMIT_PRICE_VOLATILITY, n_pairs)
    )
    buy_sizes = rng.integers(
        ORDER_SIZE_MIN, ORDER_SIZE_MAX + 1, n_pairs
    )
    sell_sizes = rng.integers(
        ORDER_SIZE_MIN, ORDER_SIZE_MAX + 1, n_pairs
    )

    pair_success = (
        successful_order_mask[:n_pairs]
        & successful_order_mask[n_pairs:2 * n_pairs]
    )
    matched = (buy_limits >= sell_limits) & pair_success
    traded_sizes = np.minimum(buy_sizes, sell_sizes)[matched]
    execution_prices = (
        buy_limits[matched] + sell_limits[matched]
    ) / 2.0
    total_volume = float(traded_sizes.sum())
    depth = float(p["Market Depth (shares)"])

    price_impact = (
        0.0 if total_volume == 0
        else min(
            0.05,
            0.001 * np.sqrt(total_volume / max(depth, 1.0))
        )
    )

    quoted_spread = (
        float(p["base_bid_ask_spread_pct"])
        * float(p["Spread Multiplier"])
        + 2.0 * price_impact
    )

    fee_rate = float(p["Secondary Market Trading Fee Rate (%)"])
    traded_notional = float(
        np.sum(traded_sizes * execution_prices)
    )
    total_secondary_fees = traded_notional * 2.0 * fee_rate
    executed_order_count = int(matched.sum()) * 2

    average_fee_per_executed_order = (
        total_secondary_fees / executed_order_count
        if executed_order_count > 0 else 0.0
    )

    return {
        "Matched Order Pairs": int(matched.sum()),
        "Secondary Market Trading Volume (shares)": total_volume,
        "Bid-Ask Spread (%)": quoted_spread * 100.0,
        "Price Impact (%)": price_impact * 100.0,
        "Average Execution Price (USD)": (
            float(execution_prices.mean())
            if len(execution_prices) else np.nan
        ),
        "Market Depth Assumption (shares)": depth,
        "Secondary Market Fee Rate (%)": fee_rate * 100.0,
        "Total Secondary Market Fees (USD)": total_secondary_fees,
        "Average Secondary Market Fee per Executed Order (USD)": (
            average_fee_per_executed_order
        ),
    }, buy_sizes, sell_sizes, pair_success, matched


def simulate_stock_and_custody(
    p, buy_sizes, sell_sizes, pair_success, matched, stock_prices, rng
):
    periods = int(p["trading_periods"])
    n_pairs = len(buy_sizes)
    pair_groups = np.array_split(np.arange(n_pairs), periods)
    outstanding = float(p["initial_outstanding_tokens"])
    custodied = float(p["initial_custodied_shares"])
    initial_outstanding = outstanding
    queue = []

    total_issuance_requested = 0.0
    total_redemption_requested = 0.0
    total_issuance_completed = 0.0
    total_redemption_completed = 0.0
    total_issuance_failed = 0.0
    total_redemption_failed = 0.0
    total_issuance_attempted = 0.0
    total_redemption_attempted = 0.0

    issuance_fee_total = 0.0
    redemption_fee_total = 0.0
    issuance_delay_weighted = 0.0
    redemption_delay_weighted = 0.0
    issuance_completed_for_delay = 0.0
    redemption_completed_for_delay = 0.0

    primary_delay_weighted = 0.0
    primary_attempted_for_delay = 0.0

    deviations = np.zeros(periods + 1)
    token_prices = np.zeros(periods + 1)
    token_prices[0] = REFERENCE_PRICE_USD
    daily_volume = np.zeros(periods)
    pending_history = np.zeros(periods)
    overdue_history = np.zeros(periods)
    capacity_bound_days = 0
    completed_delays = []
    completed_delay_weights = []
    pre_correction_errors = np.zeros(periods)

    capacity = float(p["daily_processing_capacity"])
    delay = int(p["processing_delay_days"])
    custodian_failure = float(p["custodian_failure_probability"])
    adjustment_speed = float(p.get(
        "price_adjustment_speed", DEFAULT_PRICE_ADJUSTMENT_SPEED
    ))

    for t in range(periods):
        idx = pair_groups[t]

        if len(idx):
            buy_volume = float(
                buy_sizes[idx][pair_success[idx]].sum()
            )
            sell_volume = float(
                sell_sizes[idx][pair_success[idx]].sum()
            )
            gross_flow = buy_volume + sell_volume
            net_flow = buy_volume - sell_volume
            imbalance = (
                net_flow / gross_flow if gross_flow > 0 else 0.0
            )
            market_shock = (
                imbalance * float(p["order_imbalance_volatility"])
            )
            daily_volume[t] = float(
                np.minimum(buy_sizes[idx], sell_sizes[idx])[
                    matched[idx]
                ].sum()
            )
        else:
            net_flow = 0.0
            market_shock = 0.0

        price_impact = (
            float(p["price_impact_coefficient"])
            * net_flow
            / max(float(p["Market Depth (shares)"]), 1.0)
        )

        order_shock = (
            float(p["alpha"])
            * market_shock
            / max(float(p["liquidity"]), 1e-9)
            + price_impact
        )
        provisional_price = token_prices[t] * (1.0 + np.clip(order_shock, -0.5, 0.5))
        adjusted_price = (
            provisional_price
            + adjustment_speed * (stock_prices[t + 1] - provisional_price)
        )
        deviations[t + 1] = adjusted_price / stock_prices[t + 1] - 1.0
        deviations[t + 1] = float(
            np.clip(deviations[t + 1], -0.5, 0.5)
        )
        token_prices[t + 1] = (
            stock_prices[t + 1] * (1.0 + deviations[t + 1])
        )
        pre_correction_errors[t] = abs(deviations[t + 1])

        daily_impact = min(
            0.05, 0.001 * np.sqrt(
                daily_volume[t] / max(float(p["Market Depth (shares)"]), 1.0)
            )
        )
        half_spread = (
            0.5 * float(p["base_bid_ask_spread_pct"])
            * float(p["Spread Multiplier"]) + daily_impact
        )
        secondary_fee = float(p["Secondary Market Trading Fee Rate (%)"])
        issuance_threshold = float(p["issuance_fee_rate"]) + secondary_fee + half_spread
        redemption_threshold = float(p["redemption_fee_rate"]) + secondary_fee + half_spread

        issuance_request = (
            outstanding
            * float(p["request_sensitivity"])
            * float(p["primary_market_eligibility"])
            * max(deviations[t + 1] - issuance_threshold, 0.0)
        )

        pending_redemptions = sum(
            item["remaining"] for item in queue
            if item["type"] == "redemption"
        )
        redemption_capacity = max(
            0.0, outstanding - pending_redemptions
        )
        redemption_request = min(
            outstanding
            * float(p["request_sensitivity"])
            * float(p["primary_market_eligibility"])
            * max(-deviations[t + 1] - redemption_threshold, 0.0),
            redemption_capacity,
        )

        total_issuance_requested += issuance_request
        total_redemption_requested += redemption_request

        if issuance_request > 0:
            queue.append({
                "type": "issuance",
                "request_day": t,
                "due_day": t + delay,
                "remaining": issuance_request
            })

        if redemption_request > 0:
            queue.append({
                "type": "redemption",
                "request_day": t,
                "due_day": t + delay,
                "remaining": redemption_request
            })

        remaining_capacity = capacity
        pending_history[t] = sum(item["remaining"] for item in queue)
        completed_issuance_today = 0.0
        completed_redemption_today = 0.0

        for item in queue:
            if remaining_capacity <= 0:
                break
            if (
                item["remaining"] <= 1e-12
                or item["due_day"] > t
            ):
                continue

            attempted = min(item["remaining"], remaining_capacity)
            attempted_integer = int(np.floor(attempted))
            fractional_volume = attempted - attempted_integer
            failed_volume = float(rng.binomial(attempted_integer, custodian_failure))
            failed_volume += fractional_volume * float(rng.random() < custodian_failure)
            completed_volume = max(0.0, attempted - failed_volume)
            if completed_volume > 0:
                completed_delays.append(t - item["request_day"])
                completed_delay_weights.append(completed_volume)

            item["remaining"] -= attempted
            remaining_capacity -= attempted

            total_primary_attempted = attempted
            primary_attempted_for_delay += total_primary_attempted
            primary_delay_weighted += (
                total_primary_attempted
                * (t - item["request_day"])
            )

            if item["type"] == "issuance":
                total_issuance_attempted += attempted
                total_issuance_failed += failed_volume
                total_issuance_completed += completed_volume
                completed_issuance_today += completed_volume
                issuance_fee_total += (
                    completed_volume
                    * float(p["issuance_fee_rate"])
                    * stock_prices[t + 1]
                )
                issuance_delay_weighted += (
                    completed_volume * (t - item["request_day"])
                )
                issuance_completed_for_delay += completed_volume
            else:
                total_redemption_attempted += attempted
                total_redemption_failed += failed_volume
                total_redemption_completed += completed_volume
                completed_redemption_today += completed_volume
                redemption_fee_total += (
                    completed_volume
                    * float(p["redemption_fee_rate"])
                    * stock_prices[t + 1]
                )
                redemption_delay_weighted += (
                    completed_volume * (t - item["request_day"])
                )
                redemption_completed_for_delay += completed_volume

        if capacity > 0 and capacity - remaining_capacity >= capacity - 1e-9:
            capacity_bound_days += 1
        overdue_history[t] = sum(
            item["remaining"] for item in queue if item["due_day"] <= t
        )
        outstanding += (
            completed_issuance_today - completed_redemption_today
        )
        custodied += (
            completed_issuance_today - completed_redemption_today
        )

        if outstanding > 0:
            correction = (
                float(p["correction_strength"])
                * (
                    completed_issuance_today
                    - completed_redemption_today
                )
                / max(outstanding, 1.0)
            )
            current_deviation = deviations[t + 1]
            if current_deviation * correction > 0:
                deviations[t + 1] -= np.sign(correction) * min(
                    abs(correction), abs(current_deviation)
                )
            token_prices[t + 1] = (
                stock_prices[t + 1]
                * (1.0 + deviations[t + 1])
            )
        queue = [item for item in queue if item["remaining"] > 1e-12]

    pending_issuance = sum(
        item["remaining"] for item in queue
        if item["type"] == "issuance"
    )
    pending_redemption = sum(
        item["remaining"] for item in queue
        if item["type"] == "redemption"
    )

    total_primary_requested = (
        total_issuance_requested + total_redemption_requested
    )
    total_primary_completed = (
        total_issuance_completed + total_redemption_completed
    )
    total_primary_failed = (
        total_issuance_failed + total_redemption_failed
    )
    total_primary_attempted = (
        total_issuance_attempted + total_redemption_attempted
    )
    total_pending_primary = pending_issuance + pending_redemption

    total_available_capacity = capacity * periods
    capacity_utilization = (
        total_primary_attempted / total_available_capacity * 100.0
        if total_available_capacity > 0 else 0.0
    )

    abs_errors = np.abs(deviations[1:])
    backing_ratio = (
        custodied / outstanding if outstanding > 0 else np.nan
    )
    if completed_delays:
        delay_order = np.argsort(completed_delays)
        sorted_delays = np.asarray(completed_delays)[delay_order]
        delay_weights = np.asarray(completed_delay_weights)[delay_order]
        p95_delay = float(sorted_delays[np.searchsorted(
            np.cumsum(delay_weights), 0.95 * delay_weights.sum()
        )])
    else:
        p95_delay = np.nan

    return {
        "Initial Custodied Shares": float(
            p["initial_custodied_shares"]
        ),
        "Final Custodied Shares": custodied,
        "Initial Outstanding Tokens": initial_outstanding,
        "Final Outstanding Tokens": outstanding,
        "Final Backing Ratio (%)": backing_ratio * 100.0,

        "Issuance Requests": total_issuance_requested,
        "Issuance Completed": total_issuance_completed,
        "Issuance Failed Volume": total_issuance_failed,
        "Issuance Completion Rate (%)": (
            total_issuance_completed / total_issuance_requested * 100.0
            if total_issuance_requested > 0 else np.nan
        ),
        "Pending Issuance Volume": pending_issuance,
        "Average Issuance Delay (days)": (
            issuance_delay_weighted / issuance_completed_for_delay
            if issuance_completed_for_delay > 0 else np.nan
        ),

        "Redemption Requests": total_redemption_requested,
        "Redemption Completed": total_redemption_completed,
        "Redemption Failed Volume": total_redemption_failed,
        "Redemption Completion Rate (%)": (
            total_redemption_completed / total_redemption_requested * 100.0
            if total_redemption_requested > 0 else np.nan
        ),
        "Pending Redemption Volume": pending_redemption,
        "Average Redemption Delay (days)": (
            redemption_delay_weighted / redemption_completed_for_delay
            if redemption_completed_for_delay > 0 else np.nan
        ),

        "Total Primary Requests": total_primary_requested,
        "Total Primary Attempted": total_primary_attempted,
        "Total Primary Completed": total_primary_completed,
        "Total Primary Failed": total_primary_failed,
        "Total Pending Primary Volume": total_pending_primary,
        "Maximum Pending Primary Volume": float(pending_history.max()),
        "Maximum Overdue Primary Volume": float(overdue_history.max()),
        "Final Overdue Primary Volume": float(overdue_history[-1]),
        "Custodian Capacity Binding Days (%)": capacity_bound_days / periods * 100.0,
        "P95 Completed Primary Processing Time (days)": p95_delay,
        "Price Adjustment Speed": adjustment_speed,
        "Average Pre-Correction Price Tracking Error (%)": float(
            pre_correction_errors.mean() * 100.0
        ),
        "Primary Processing Failure Rate (%)": (
            total_primary_failed / total_primary_attempted * 100.0
            if total_primary_attempted > 0 else np.nan
        ),
        "Custodian Processing Capacity (tokens/day)": capacity,
        "Configured Custodian Delay (days)": delay,
        "Custodian Capacity Utilization (%)": capacity_utilization,
        "Average Primary Processing Time (days)": (
            primary_delay_weighted / primary_attempted_for_delay
            if primary_attempted_for_delay > 0 else np.nan
        ),

        "Average Price Tracking Error (%)": float(
            abs_errors.mean() * 100.0
        ),
        "Maximum Price Deviation (%)": float(
            abs_errors.max() * 100.0
        ),
        "Average Daily Secondary Market Volume (shares)": float(
            daily_volume.mean()
        ),
        "Total Issuance Fees (USD)": issuance_fee_total,
        "Total Redemption Fees (USD)": redemption_fee_total,
        "Total Primary Market Fees (USD)": (
            issuance_fee_total + redemption_fee_total
        ),
        "Final TSLA Reference Price (USD)": float(stock_prices[-1]),
        "Final Token Price (USD)": float(token_prices[-1]),
    }


def run_scenario(p, seed):
    order_rng = np.random.default_rng(seed)
    market_rng = np.random.default_rng(seed + 1)
    custodian_rng = np.random.default_rng(seed + 2)

    successful_mask, duration, order_metrics = (
        simulate_order_processing(p, order_rng)
    )
    stock_prices = generate_stock_path(p, market_rng)

    market_metrics, buy_sizes, sell_sizes, pair_success, matched = (
        simulate_order_book(
            p, successful_mask, stock_prices, market_rng
        )
    )

    custody_metrics = simulate_stock_and_custody(
        p, buy_sizes, sell_sizes, pair_success, matched,
        stock_prices, custodian_rng
    )

    order_metrics["Simulation Duration (s)"] = duration
    order_metrics["Average Transaction Cost per Successful Settlement (USD)"] = (
        market_metrics["Total Secondary Market Fees (USD)"]
        / order_metrics["Successful Settlements"]
        if order_metrics["Successful Settlements"] > 0 else np.nan
    )

    return {
        "Model": "Custodian-Backed Tracker",
        "Model Version": MODEL_VERSION,
        "Scenario Set Version": SCENARIO_SET_VERSION,
        "Scenario": p["Scenario"],
        **order_metrics,
        **market_metrics,
        **custody_metrics,
    }


def generate_summary(raw_df):
    import pandas as pd
    excluded_columns = {
        "Replication",
        "Random Seed"
    }

    numeric_columns = [
        col for col in raw_df.select_dtypes(include=[np.number]).columns
        if col not in excluded_columns
    ]

    summary_rows = []

    for (model, scenario), group in raw_df.groupby(
        ["Model", "Scenario"], sort=False
    ):
        row = {
            "Model": model,
            "Scenario": scenario,
            "Simulation Count": len(group)
        }

        for col in numeric_columns:
            values = group[col].dropna()

            if len(values) == 0:
                row[f"{col}_Mean"] = np.nan
                row[f"{col}_Std"] = np.nan
                row[f"{col}_Median"] = np.nan
                row[f"{col}_P5"] = np.nan
                row[f"{col}_P95"] = np.nan
            else:
                row[f"{col}_Mean"] = float(values.mean())
                row[f"{col}_Std"] = float(values.std(ddof=1))
                row[f"{col}_Median"] = float(values.median())
                row[f"{col}_P5"] = float(
                    np.percentile(values, 5)
                )
                row[f"{col}_P95"] = float(
                    np.percentile(values, 95)
                )

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def main():
    base_dir = Path(__file__).resolve().parent
    organized_parameters = (
        base_dir.parent / "parameters" / "custodian_compound_parameters.csv"
    )
    default_parameters = (
        organized_parameters if organized_parameters.exists()
        else base_dir / "custodian_compound_parameters.csv"
    )
    default_output = (
        base_dir.parent / "results" if organized_parameters.exists() else base_dir
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameters", type=Path,
                        default=default_parameters)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--runs", type=int, default=N_REPLICATIONS)
    parser.add_argument("--price-adjustment-speed", type=float)
    args = parser.parse_args()
    if args.runs <= 0:
        parser.error("--runs must be positive")
    if args.price_adjustment_speed is not None and not 0 <= args.price_adjustment_speed <= 1:
        parser.error("--price-adjustment-speed must be between 0 and 1")
    import pandas as pd

    parameter_path = args.parameters.resolve()

    scenarios = load_scenarios(parameter_path)
    if not scenarios:
        raise ValueError("Parameter CSV must contain at least one scenario")
    if args.price_adjustment_speed is not None:
        for p in scenarios:
            p["price_adjustment_speed"] = args.price_adjustment_speed
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    total_runs = len(scenarios) * args.runs
    completed_runs = 0

    print("\n=== Custodian-Backed Tracker Monte Carlo Simulation ===")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Replications per scenario: {args.runs}")
    print(f"Total simulations: {total_runs}")
    print(f"Random seeds: 1 to {args.runs}")
    print("\nStarting simulations...\n")

    for seed in range(1, args.runs + 1):
        for p in scenarios:
            result = run_scenario(p, seed)
            result["Replication"] = seed
            result["Random Seed"] = seed
            all_results.append(result)

            completed_runs += 1

        if seed % 25 == 0 or seed == args.runs:
            print(
                f"Progress: {completed_runs}/{total_runs} "
                f"simulations completed "
                f"({completed_runs / total_runs * 100:.1f}%)"
            )

    raw_df = pd.DataFrame(all_results)
    summary_df = generate_summary(raw_df)

    raw_output_path = (
        args.output_dir / "custodian_monte_carlo_raw.csv"
    )
    summary_output_path = (
        args.output_dir / "custodian_monte_carlo_summary.csv"
    )

    raw_df.to_csv(
        raw_output_path,
        index=False,
        float_format="%.6f"
    )
    summary_df.to_csv(
        summary_output_path,
        index=False,
        float_format="%.6f"
    )
    parameter_snapshot = args.output_dir / "custodian_parameters_used.csv"
    parameter_rows = []
    percentage_columns = [
        "Investor Eligibility Ratio (%)", "Transaction Failure Probability (%)",
        "Underlying Stock Price Volatility (%)", "Secondary Market Trading Fee Rate (%)"
    ]
    for p in scenarios:
        row = dict(p)
        for key in percentage_columns:
            row[key] *= 100.0
        row["Model Version"] = MODEL_VERSION
        row["Scenario Set Version"] = SCENARIO_SET_VERSION
        row["Runs per Scenario"] = args.runs
        row["Random Seeds"] = f"1-{args.runs}"
        parameter_rows.append(row)
    pd.DataFrame(parameter_rows).to_csv(parameter_snapshot, index=False)

    print("\n=== Monte Carlo Simulation Completed ===")
    print(f"Total simulations: {len(raw_df)}")
    print(f"Scenarios: {raw_df['Scenario'].nunique()}")
    print(
        "Replications per scenario:\n"
        + raw_df.groupby("Scenario")["Replication"].count().to_string()
    )

    print("\n=== Monte Carlo Summary ===")
    print(
        summary_df[
            [
                "Model",
                "Scenario",
                "Simulation Count",
                "Average Settlement Time (s)_Mean",
                "Failed Settlement Rate (%)_Mean",
                "Average Price Tracking Error (%)_Mean",
                "Average Price Tracking Error (%)_Std",
                "Average Price Tracking Error (%)_P5",
                "Average Price Tracking Error (%)_P95"
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nSaved raw results: {raw_output_path}")
    print(f"Saved summary results: {summary_output_path}")
    print(f"Saved parameters used: {parameter_snapshot}")


if __name__ == "__main__":
    main()
