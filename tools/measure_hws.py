"""Per-step hot-water audit for one scenario (method note 2026-11-17, plan step 1 of pg-iso).

Logs, every step: water setpoint, tank sensor (the value the coils use), return water temperature,
pump run command, total water flow, reheat W delivered, gas W billed, and the policy's charging flag.
The log is read from the same objects the reward uses; reading the tank sensor property advances the
tank model (`_set_current_temperature`), so this script reads the private `_current_temperature` instead.

Usage:
  .venv/Scripts/python tools/measure_hws.py --policy-file policies/penguin_hs_var.py \
      --class WideHotStorageReservePolicy --scenario building_train_1/fairbanks_1 --steps 600 --out logs/hws-hs340.npz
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


def find_hws(env):
    b = env.building
    for path in ("_simulator._hvac", "simulator._hvac", "_sim._hvac"):
        obj = b
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj.hot_water_system, obj
        except AttributeError:
            continue
    for name, val in vars(b).items():
        hv = getattr(val, "_hvac", None)
        if hv is not None:
            return hv.hot_water_system, hv
    raise RuntimeError("hot water system not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-file", type=Path, required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--kwargs", default="{}")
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
    policy = getattr(mod, a.cls)(meta, env.action_spec(), **json.loads(a.kwargs))
    hws, hvac = find_hws(env)
    src = hws._heat_source
    rows = []
    orig = env.get_reward_info_and_response

    # The environment and SimulationTracker both request the same reward.
    # Always serve both calls, but sample the plant once per simulation time.
    last_timestamp = None

    def spy():
        nonlocal last_timestamp
        info, resp = orig()
        timestamp = env.current_simulation_timestamp
        if timestamp == last_timestamp:
            return info, resp
        last_timestamp = timestamp
        bo = info.boiler_reward_infos
        gas = sum(bo[k].natural_gas_heating_energy_rate for k in bo)
        pump = sum(bo[k].pump_electrical_energy_rate for k in bo)
        rows.append((
            float(src._supply_water_temperature_setpoint),
            float(src._current_temperature),
            float(src._return_water_temperature_sensor),
            float(src._step_tank_temperature_change),
            float(hws.total_flow_rate),
            float(1.0 if hws._pump.run_command == hws._pump.run_command.ON else 0.0),
            float(gas), float(pump),
            float(getattr(policy, "dispatch_reheat_w", np.nan)),
            float(1.0 if getattr(policy, "hot_storage_charging", False) else 0.0),
        ))
        return info, resp

    env.get_reward_info_and_response = spy
    summ = ev.run_policy(env, tracker, policy, a.steps)
    rc = tracker.reward_components
    if len(rows) != len(rc):
        raise ValueError(f"Recorded {len(rows)} hot-water samples for {len(rc)} steps")
    arr = np.asarray(rows, dtype=float)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, rows=arr,
                        cols=np.array(["setpoint", "tank", "return", "tank_dT", "flow", "pump_on", "gas_w",
                                       "pump_w", "planned_reheat_w", "charging"]),
                        regret=np.asarray([r.get("normalized_productivity_regret", 0.0) for r in rc]),
                        energy=np.asarray([r.get("normalized_energy_cost", 0.0) for r in rc]),
                        carbon=np.asarray([r.get("normalized_carbon_emission", 0.0) for r in rc]))
    w = [float(tracker.productivity_weight), float(tracker.energy_weight), float(tracker.carbon_weight)]
    reg = float(np.mean([r.get("normalized_productivity_regret", 0.0) for r in rc]))
    en = float(np.mean([r.get("normalized_energy_cost", 0.0) for r in rc]))
    co = float(np.mean([r.get("normalized_carbon_emission", 0.0) for r in rc]))
    print(json.dumps({"mean_reward": summ["mean_reward"], "regret": reg, "energy": en, "carbon": co,
                      "weights": w, "steps": len(arr)}))
    ch = arr[:, 9] > 0.5
    print("charging steps", int(ch.sum()), "of", len(arr))
    for lab, m in (("charge", ch), ("release", ~ch)):
        if m.any():
            print(lab, "mean gas W %.0f  flow %.5f  tank_dT %.3f  pump_on %.2f  reheat_plan W %.0f" % (
                arr[m, 6].mean(), arr[m, 4].mean(), arr[m, 3].mean(), arr[m, 5].mean(), np.nanmean(arr[m, 8])))
    print("overall mean gas W %.0f" % arr[:, 6].mean())


if __name__ == "__main__":
    main()
