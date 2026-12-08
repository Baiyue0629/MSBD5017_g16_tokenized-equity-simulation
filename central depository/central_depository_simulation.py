"""
Central-Depository (CSD) Equity Token Simulation
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd


# ==========================================
# 1. ARCHITECTURE & SCENARIO DATA CLASSES
# ==========================================
@dataclass(frozen=True)
class CSDArchitectureParams:
    model_name: str = "Central-Depository Model"
    # Pre-settlement & Batch Clearing Mechanics
    validation_capacity_tps: float = 200.0   # Permissioned front-end screening throughput
    batch_interval_sec: float = 600.0        # 10-minute CSD intraday batch clearing cycle
    base_batch_capacity_tx: int = 15_000     # Max transactions cleared per normal batch
    post_batch_finality_sec: float = 15.0    # Legal registry synchronization lag

    # Cost Structure (Flat Institutional Pricing)
    base_settlement_fee_usd: float = 1.50    # Predictable CSD clearing fee
    compliance_check_fee_usd: float = 0.10   # KYC/AML registry verification cost

    # Resilience & Outage Behavior
    failure_rate_discount: float = 0.25      # Regulated CSD suffers 75% fewer random tx failures
    safe_pause_recovery_sec: float = 30.0    # Administrative recovery lag during outages

    # Technical Compliance Flexibility
    rule_update_speed_mins: float = 180.0    # Governance approval time for policy changes
    revocation_capability: float = 1.00      # Full statutory ability to freeze/clawback (0-1)
    audit_preservation: float = 1.00         # Complete CSD + DLT audit trail (0-1)
    admin_change_cost_usd: float = 5000.0    # Administrative change-management cost


@dataclass(frozen=True)
class ScenarioShock:
    name: str
    num_orders: int
    arrival_rate_tps: float
    eligible_investor_ratio: float
    normal_network_capacity_tps: float
    capacity_multiplier: float
    effective_network_capacity_tps: float
    tx_failure_prob: float
    false_rejection_prob: float
    market_depth_shares: float
    spread_multiplier: float
    underlying_price_volatility: float
    extra_operational_delay_sec: float

    @classmethod
    def from_csv_row(cls, row: pd.Series) -> "ScenarioShock":
        """Factory constructor to map a CSV parameter row into a ScenarioShock."""
        return cls(
            name=str(row["Scenario"]),
            num_orders=int(row["Orders per Scenario"]),
            arrival_rate_tps=float(row["Arrival Rate (tx/s)"]),
            eligible_investor_ratio=float(row["Investor Eligibility Ratio (%)"]) / 100.0,
            normal_network_capacity_tps=float(row["Normal Network Capacity (tx/s)"]),
            capacity_multiplier=float(row["Capacity Multiplier"]),
            effective_network_capacity_tps=float(row["Effective Network Capacity (tx/s)"]),
            tx_failure_prob=float(row["Transaction Failure Probability (%)"]) / 100.0,
            false_rejection_prob=float(row["False Rejection Probability (%)"]) / 100.0,
            market_depth_shares=float(row["Market Depth (shares)"]),
            spread_multiplier=float(row["Spread Multiplier"]),
            underlying_price_volatility=float(row["Underlying Stock Price Volatility (%)"]) / 100.0,
            extra_operational_delay_sec=float(row["Additional Operational Delay (s)"]),
        )


# ==========================================
# 2. SECONDARY MARKET MATCHING ENGINE
# ==========================================
class PairedOrderBookEngine:
    def __init__(
        self,
        reference_price: float = 100.0,
        base_spread_pct: float = 0.002,
        limit_price_vol: float = 0.002,
        min_size: int = 1,
        max_size: int = 100,
    ):
        self.reference_price = reference_price
        self.base_spread_pct = base_spread_pct
        self.limit_price_vol = limit_price_vol
        self.min_size = min_size
        self.max_size = max_size

    def execute_market(
        self, scenario: ScenarioShock, settled_mask: np.ndarray, rng: np.random.Generator
    ) -> Dict[str, float]:
        n_pairs = scenario.num_orders // 2
        returns = rng.normal(0.0, scenario.underlying_price_volatility, n_pairs)
        ref_prices = self.reference_price * (1.0 + returns)

        buy_limits = ref_prices * (1.0 + rng.normal(0.0, self.limit_price_vol, n_pairs))
        sell_limits = ref_prices * (1.0 + rng.normal(0.0, self.limit_price_vol, n_pairs))

        buy_sizes = rng.integers(self.min_size, self.max_size + 1, n_pairs)
        sell_sizes = rng.integers(self.min_size, self.max_size + 1, n_pairs)

        both_settled = settled_mask[:n_pairs] & settled_mask[n_pairs : 2 * n_pairs]
        matched = (buy_limits >= sell_limits) & both_settled

        traded_volume = float(np.minimum(buy_sizes, sell_sizes)[matched].sum())
        exec_prices = (buy_limits[matched] + sell_limits[matched]) / 2.0

        depth = scenario.market_depth_shares
        price_impact = (
            0.0
            if traded_volume == 0
            else min(0.05, 0.001 * np.sqrt(traded_volume / max(depth, 1.0)))
        )
        quoted_spread = (self.base_spread_pct * scenario.spread_multiplier) + (2.0 * price_impact)

        return {
            "Matched Order Pairs": int(matched.sum()),
            "Secondary Market Trading Volume (shares)": traded_volume,
            "Bid-Ask Spread (%)": quoted_spread * 100.0,
            "Price Impact (%)": price_impact * 100.0,
            "Average Execution Price (USD)": float(exec_prices.mean()) if len(exec_prices) else np.nan,
            "Market Depth Assumption (shares)": depth,
        }


# ==========================================
# 3. CENTRAL-DEPOSITORY LIFECYCLE SIMULATOR
# ==========================================
class CentralDepositorySimulator:
    def __init__(self, arch: CSDArchitectureParams, market_engine: PairedOrderBookEngine, seed: int = 5017):
        self.arch = arch
        self.market_engine = market_engine
        self.rng = np.random.default_rng(seed)

    def _simulate_validation_queue(self, arrivals: np.ndarray, capacity_tps: float) -> np.ndarray:
        """Stage 3: FCFS pre-settlement validation on permissioned ledger."""
        n_sub = len(arrivals)
        service_times = self.rng.exponential(1.0 / capacity_tps, size=n_sub)
        finish_times = np.empty(n_sub)
        cursor = 0.0
        for i in range(n_sub):
            cursor = max(arrivals[i], cursor) + service_times[i]
            finish_times[i] = cursor
        return finish_times

    def _assign_csd_batches(self, validation_times: np.ndarray, effective_batch_cap: int) -> np.ndarray:
        """Stage 4: Periodic CSD batch clearing with capacity overflow spillover."""
        raw_batches = np.floor(validation_times / self.arch.batch_interval_sec).astype(int)
        assigned_batches = np.empty_like(raw_batches)
        occupancy: Dict[int, int] = {}

        for idx, b_id in enumerate(raw_batches):
            target = int(b_id)
            while occupancy.get(target, 0) >= effective_batch_cap:
                target += 1
            occupancy[target] = occupancy.get(target, 0) + 1
            assigned_batches[idx] = target

        return (assigned_batches + 1) * self.arch.batch_interval_sec

    def evaluate_scenario(self, scenario: ScenarioShock) -> Dict:
        n = scenario.num_orders

        # Stage 1: Order Arrival Process
        arrivals = np.cumsum(self.rng.exponential(1.0 / scenario.arrival_rate_tps, size=n))

        # Stage 2: Compliance & Eligibility Screening
        eligible = self.rng.random(n) < scenario.eligible_investor_ratio
        blocked_ineligible = (~eligible) & (self.rng.random(n) < self.arch.revocation_capability)
        false_blocked = eligible & (self.rng.random(n) < scenario.false_rejection_prob)

        submitted_mask = (~blocked_ineligible) & (~false_blocked)
        submitted_arrivals = arrivals[submitted_mask]
        n_sub = len(submitted_arrivals)
        rejected_count = int(blocked_ineligible.sum() + false_blocked.sum())

        # Stage 3 & 4: Validation Queue + CSD Batch Settlement
        # Scale capacity dynamically using the scenario's effective vs. normal network capacity ratio
        cap_ratio = (
            scenario.effective_network_capacity_tps / scenario.normal_network_capacity_tps
            if scenario.normal_network_capacity_tps > 0
            else scenario.capacity_multiplier
        )
        eff_validation_tps = self.arch.validation_capacity_tps * cap_ratio
        eff_batch_capacity = max(1, int(self.arch.base_batch_capacity_tx * cap_ratio))

        val_finish = self._simulate_validation_queue(submitted_arrivals, eff_validation_tps)
        batch_clear_times = self._assign_csd_batches(val_finish, eff_batch_capacity)

        outage_lag = self.arch.safe_pause_recovery_sec if scenario.extra_operational_delay_sec > 0 else 0.0
        total_latency = (
            (batch_clear_times - submitted_arrivals)
            + self.arch.post_batch_finality_sec
            + scenario.extra_operational_delay_sec
            + outage_lag
        )

        # Settlement Reliability Check
        eff_fail_prob = scenario.tx_failure_prob * self.arch.failure_rate_discount
        failed_mask = self.rng.random(n_sub) < eff_fail_prob
        success_mask = ~failed_mask

        settled_global_mask = np.zeros(n, dtype=bool)

        settled_global_mask[np.flatnonzero(submitted_mask)[success_mask]] = True
        settled_latency = total_latency[success_mask]

        # Stage 5: Secondary Market Execution
        market_metrics = self.market_engine.execute_market(scenario, settled_global_mask, self.rng)

        # Aggregate KPIs
        sim_duration = float(arrivals[-1])
        n_settled = int(success_mask.sum())
        unit_fee = self.arch.base_settlement_fee_usd + self.arch.compliance_check_fee_usd
        cost_per_settled = (unit_fee * n_sub / n_settled) if n_settled > 0 else np.nan
        effective_arrival_rate = n_sub / sim_duration if sim_duration > 0 else 0.0
        utilization = effective_arrival_rate / scenario.effective_network_capacity_tps
        return {
            "Model": self.arch.model_name,
            "Scenario": scenario.name,
            "Orders Generated": n,
            "Arrival Rate (tx/s)": scenario.arrival_rate_tps,
            "Network Capacity (tx/s)": scenario.effective_network_capacity_tps,
            "Network Utilization (%)": utilization * 100.0,
            "Average Settlement Time (s)": float(settled_latency.mean()) if len(settled_latency) else np.nan,
            "P95 Settlement Time (s)": float(np.quantile(settled_latency, 0.95)) if len(settled_latency) else np.nan,
            "Failed Settlement Rate (%)": float(failed_mask.mean() * 100.0) if n_sub else 0.0,
            "Successful Throughput (tx/s)": n_settled / sim_duration if sim_duration > 0 else 0.0,
            "Average Transaction Cost per Successful Settlement (USD)": cost_per_settled,
            "Compliance Rejection Rate (%)": (rejected_count / n) * 100.0,
            "Submitted Transactions": n_sub,
            "Successful Settlements": n_settled,
            "Compliance Rejections": rejected_count,
            **market_metrics,
        }

# ==========================================
# 4. DYNAMIC CSV LOADER
# ==========================================

def load_scenarios_from_csv(csv_path: Path) -> List[ScenarioShock]:
    """Reads scenario parameters dynamically from CSV into ScenarioShock objects."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Scenario parameter CSV not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    return [ScenarioShock.from_csv_row(row) for _, row in df.iterrows()]