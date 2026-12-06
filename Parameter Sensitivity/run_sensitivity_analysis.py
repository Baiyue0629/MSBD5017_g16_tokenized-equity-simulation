
from pathlib import Path
import sys, os, time, copy, importlib.util
from dataclasses import replace
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "model_sources"
ROOT.mkdir(exist_ok=True)
import zipfile
# Extract the three supplied model packages into a local model_sources directory.
with zipfile.ZipFile(Path(__file__).resolve().parent / "central_depository_model_500_runs.zip") as z: z.extractall(ROOT / "central_depository_model_500_runs")
with zipfile.ZipFile(Path(__file__).resolve().parent / "native_onchain_five_scenarios_mc500(1).zip") as z: z.extractall(ROOT / "native_onchain_five_scenarios_mc500")
with zipfile.ZipFile(Path(__file__).resolve().parent / "Custodian-backed Simulation.zip") as z: z.extractall(ROOT / "Custodian-backed_Simulation")
NATIVE_DIR = ROOT / "native_onchain_five_scenarios_mc500"
CSD_DIR = ROOT / "central_depository_model_500_runs"
CUST_DIR = ROOT / "Custodian-backed_Simulation" / "Custodian-backed Simulation"
OUT = Path(__file__).resolve().parent / "rerun_outputs"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(NATIVE_DIR))
sys.path.insert(0, str(CSD_DIR))
import native_onchain_monte_carlo as native
import central_depository_simulation as csd

spec = importlib.util.spec_from_file_location("custodian_model", CUST_DIR / "custodian_tracker_simulation.py")
cust = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cust)

# Five one-at-a-time sensitivity experiments. Each includes its scenario's current setting.
EXPERIMENTS = [
    ("High Trading Volume", "Arrival Rate (tx/s)", [70, 85, 95, 105, 120], 95),
    ("Policy Change", "Investor Eligibility Ratio (%)", [70, 80, 88, 95, 100], 88),
    ("Operational Failure", "Capacity Multiplier", [0.3, 0.4, 0.5, 0.6, 0.7], 0.5),
    ("Market Stress", "Market Depth Multiplier", [0.5, 0.6, 0.7, 0.8, 0.9], 0.7),
    ("Market Stress", "Spread Multiplier", [1.0, 1.15, 1.25, 1.5, 1.75], 1.25),
]
SEEDS = range(1, 501)

native_base = native.SCENARIOS
csd_csv = CSD_DIR / "central_depository_experiment_parameters.csv"
csd_scenarios = csd.load_scenarios_from_csv(csd_csv)
cust_csv = CUST_DIR / "custodian_experiment_parameters.csv"
cust_scenarios = cust.load_scenarios(cust_csv)

def update_native(scenario, parameter, value):
    p = dict(native_base[scenario])
    if parameter == "Arrival Rate (tx/s)":
        p["arrival_rate_tps"] = float(value)
    elif parameter == "Investor Eligibility Ratio (%)":
        p["eligible_investor_ratio"] = float(value) / 100
    elif parameter == "Capacity Multiplier":
        p["capacity_multiplier"] = float(value)
    elif parameter == "Market Depth Multiplier":
        p["market_depth_multiplier"] = float(value)  # relative to 20,000-share base
    elif parameter == "Spread Multiplier":
        p["spread_multiplier"] = float(value)
    return p

def update_csd(scenario_obj, parameter, value):
    s = scenario_obj
    changes = {}
    if parameter == "Arrival Rate (tx/s)":
        changes["arrival_rate_tps"] = float(value)
    elif parameter == "Investor Eligibility Ratio (%)":
        changes["eligible_investor_ratio"] = float(value) / 100
    elif parameter == "Capacity Multiplier":
        changes["capacity_multiplier"] = float(value)
        changes["effective_network_capacity_tps"] = s.normal_network_capacity_tps * float(value)
    elif parameter == "Market Depth Multiplier":
        changes["market_depth_shares"] = 20000.0 * float(value)
    elif parameter == "Spread Multiplier":
        changes["spread_multiplier"] = float(value)
    return replace(s, **changes)

def update_custodian(p0, parameter, value):
    p = copy.deepcopy(p0)
    if parameter == "Arrival Rate (tx/s)":
        p["Arrival Rate (tx/s)"] = float(value)
    elif parameter == "Investor Eligibility Ratio (%)":
        p["Investor Eligibility Ratio (%)"] = float(value) / 100
    elif parameter == "Capacity Multiplier":
        p["Capacity Multiplier"] = float(value)
        p["Effective Network Capacity (tx/s)"] = p["Normal Network Capacity (tx/s)"] * float(value)
    elif parameter == "Market Depth Multiplier":
        p["Market Depth (shares)"] = 20000.0 * float(value)
    elif parameter == "Spread Multiplier":
        p["Spread Multiplier"] = float(value)
    return p

records=[]
t0=time.time()
total=len(EXPERIMENTS)*5*500*3
done=0
for scenario, parameter, levels, nominal in EXPERIMENTS:
    print(f"\n=== {scenario} | {parameter} ===", flush=True)
    base_csd = next(s for s in csd_scenarios if s.name == scenario)
    base_cust = next(p for p in cust_scenarios if p["Scenario"] == scenario)
    for level in levels:
        # All three models use the same 1..500 seed set at each sensitivity level.
        p_native = update_native(scenario, parameter, level)
        s_csd = update_csd(base_csd, parameter, level)
        p_cust = update_custodian(base_cust, parameter, level)
        for seed in SEEDS:
            nr = native.simulate_scenario(scenario, p_native, np.random.default_rng(seed))
            nr.update({"Model":"Native On-chain Registry","Scenario":scenario,"Sensitivity Parameter":parameter,"Parameter Value":level,"Nominal Value":nominal,"Seed":seed})
            records.append(nr)

            cr = csd.CentralDepositorySimulator(
                arch=csd.CSDArchitectureParams(),
                market_engine=csd.PairedOrderBookEngine(),
                seed=seed
            ).evaluate_scenario(s_csd)
            cr.update({"Sensitivity Parameter":parameter,"Parameter Value":level,"Nominal Value":nominal,"Seed":seed})
            records.append(cr)

            ur = cust.run_scenario(p_cust, seed)
            ur.update({"Sensitivity Parameter":parameter,"Parameter Value":level,"Nominal Value":nominal,"Seed":seed})
            records.append(ur)

            done += 3
        print(f"  level={level}: completed 1500 model-runs; total progress {done}/{total}", flush=True)

raw=pd.DataFrame(records)
raw_path=OUT/"sensitivity_raw_results.csv"
raw.to_csv(raw_path,index=False,float_format="%.8f")

# Summarize each model x scenario x parameter x level using the same five statistics.
meta={"Model","Scenario","Sensitivity Parameter","Parameter Value","Nominal Value","Seed","Replication","Random Seed"}
numeric=[c for c in raw.select_dtypes(include=[np.number]).columns if c not in meta]
rows=[]
for keys,g in raw.groupby(["Model","Scenario","Sensitivity Parameter","Parameter Value","Nominal Value"],dropna=False,sort=False):
    row=dict(zip(["Model","Scenario","Sensitivity Parameter","Parameter Value","Nominal Value"],keys))
    row["Simulation Count"]=len(g)
    for c in numeric:
        vals=g[c].dropna()
        if len(vals):
            row[c+"_Mean"]=vals.mean()
            row[c+"_Std"]=vals.std(ddof=1)
            row[c+"_Median"]=vals.median()
            row[c+"_P5"]=np.percentile(vals,5)
            row[c+"_P95"]=np.percentile(vals,95)
        else:
            row[c+"_Mean"]=row[c+"_Std"]=row[c+"_Median"]=row[c+"_P5"]=row[c+"_P95"]=np.nan
    rows.append(row)
summary=pd.DataFrame(rows)
summary_path=OUT/"sensitivity_summary_all_statistics.csv"
summary.to_csv(summary_path,index=False,float_format="%.8f")

# Compact summary for metrics common to all models.
common_metrics=[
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
compact_cols=["Model","Scenario","Sensitivity Parameter","Parameter Value","Nominal Value","Simulation Count"]
for m in common_metrics:
    if m+"_Mean" in summary.columns:
        compact_cols += [m+"_Mean",m+"_Std",m+"_Median",m+"_P5",m+"_P95"]
compact=summary[[c for c in compact_cols if c in summary.columns]].copy()
compact.to_csv(OUT/"sensitivity_summary_common_metrics.csv",index=False,float_format="%.8f")

print("\nDONE",len(raw),"rows", "elapsed_sec",round(time.time()-t0,1),flush=True)
print("raw",raw_path,flush=True)
print("summary",summary_path,flush=True)
print("compact",OUT/"sensitivity_summary_common_metrics.csv",flush=True)
