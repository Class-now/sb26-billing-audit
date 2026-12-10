"""Electric-side trace for one scenario (plan step 6 of 2026-11-17): where does the cooling W go?

Per step: blower W, AC W, pump W, gas W, electricity cost and carbon (from the reward components),
number of zones / occupied zones, airflow to occupied vs empty zones, and the worst
(zone temp - cooling setpoint) over occupied zones. AC W is split between occupied and empty zones
in proportion to their air flow (the AHU cools all the air it supplies).

Usage:
  .venv/Scripts/python tools/elec_trace.py --policy-file policies/penguin_hs_var.py \
      --class WideHotStorageReservePolicy --scenario building_train_?/phoenix_5 --out logs/elec-phoenix_5.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-file", type=Path, required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from smart_buildings import evaluate as ev

    spec = importlib.util.spec_from_file_location("mypolicy", a.policy_file.resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    input_dir = Path("smart_buildings/training_scenarios") / a.scenario
    env = ev.load_hybrid_environment(input_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, input_dir)
    policy = getattr(mod, a.cls)(meta, env.action_spec(), **{})
    rows = []
    orig = env.get_reward_info_and_response
    seen = {"ts": None}

    def spy():
        info, resp = orig()
        ts = env.current_simulation_timestamp
        if seen["ts"] == ts:
            return info, resp
        seen["ts"] = ts
        ah = info.air_handler_reward_infos
        bo = info.boiler_reward_infos
        zr = info.zone_reward_infos
        occ = np.array([zr[k].average_occupancy for k in zr])
        flow = np.array([zr[k].air_flow_rate for k in zr])
        over = np.array([zr[k].zone_air_temperature - zr[k].cooling_setpoint_temperature for k in zr])
        under = np.array([zr[k].heating_setpoint_temperature - zr[k].zone_air_temperature for k in zr])
        o = occ > 0.05
        rows.append((
            ts.hour + ts.minute / 60.0, ts.dayofweek,
            sum(ah[k].blower_electrical_energy_rate for k in ah),
            sum(abs(ah[k].air_conditioning_electrical_energy_rate) for k in ah),
            sum(bo[k].pump_electrical_energy_rate for k in bo),
            sum(bo[k].natural_gas_heating_energy_rate for k in bo),
            len(occ), o.sum(), flow[o].sum(), flow[~o].sum(),
            over[o].max() if o.any() else np.nan, under[o].max() if o.any() else np.nan,
            over.max(),
        ))
        return info, resp

    env.get_reward_info_and_response = spy
    summ = ev.run_policy(env, tracker, policy, a.steps)
    rc = tracker.reward_components
    arr = np.asarray(rows, dtype=float)
    n = min(len(arr), len(rc))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out, rows=arr[:n],
        cols=np.array(["hour", "dow", "blower_w", "ac_w", "pump_w", "gas_w", "n_zones", "n_occ",
                       "flow_occ", "flow_empty", "occ_over_cool", "occ_under_heat", "any_over_cool"]),
        regret=np.asarray([r.get("normalized_productivity_regret", 0.0) for r in rc])[:n],
        energy=np.asarray([r.get("normalized_energy_cost", 0.0) for r in rc])[:n],
        carbon=np.asarray([r.get("normalized_carbon_emission", 0.0) for r in rc])[:n],
        elec_cost=np.asarray([r.get("electricity_energy_cost", 0.0) for r in rc])[:n],
        gas_cost=np.asarray([r.get("natural_gas_energy_cost", 0.0) for r in rc])[:n])
    print(json.dumps({"mean_reward": summ["mean_reward"], "rows": len(arr), "rc": len(rc)}))


if __name__ == "__main__":
    main()
