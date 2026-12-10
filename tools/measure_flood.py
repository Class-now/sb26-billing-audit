"""Per-zone regret breakdown for flood / flood2 (policy note 2026-11-18 14:50, 1-A).

Runs one scenario and records, every step, each zone's air temperature, heating/cooling setpoints and average
occupancy from the reward info (the same values the regret uses), plus the per-step regret, energy and carbon.
If the policy keeps `flood_log` (FloodFixReleaseLogPolicy) the per-zone heat records are saved too.

Usage:
  .venv/Scripts/python tools/measure_flood.py --class FloodFixReleaseLogPolicy \
      --scenario building_train_1/fairbanks_8 --steps 4032 --out logs/fl-fairbanks_8-flood2.npz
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
    ap.add_argument("--policy-file", type=Path, default=Path("policies/penguin_hs_var.py"))
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--steps", type=int, default=4032)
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
    policy = getattr(mod, a.cls)(meta, env.action_spec())
    zones = []
    gas = []
    pump = []
    orig = env.get_reward_info_and_response

    def spy():
        info, resp = orig()
        zr = info.zone_reward_infos
        ids = sorted(zr)
        zones.append([(zr[k].zone_air_temperature, zr[k].heating_setpoint_temperature,
                       zr[k].cooling_setpoint_temperature, zr[k].average_occupancy) for k in ids])
        bo = info.boiler_reward_infos
        gas.append(sum(bo[k].natural_gas_heating_energy_rate for k in bo))
        pump.append(sum(bo[k].pump_electrical_energy_rate for k in bo))
        return info, resp

    env.get_reward_info_and_response = spy
    summ = ev.run_policy(env, tracker, policy, a.steps)
    rc = tracker.reward_components
    z = np.asarray(zones, dtype=float)  # steps x zones x (T, low, high, occ)
    out = {"zones": z, "gas_w": np.asarray(gas, dtype=float), "pump_w": np.asarray(pump, dtype=float),
           "regret": np.asarray([r.get("normalized_productivity_regret", 0.0) for r in rc]),
           "energy": np.asarray([r.get("normalized_energy_cost", 0.0) for r in rc]),
           "carbon": np.asarray([r.get("normalized_carbon_emission", 0.0) for r in rc])}
    log = getattr(policy, "flood_log", None)
    if log:
        n = policy.n_zones
        keys = ["q_base", "q_want", "q_air", "water_cap", "q_actual", "valves", "damper_base", "damper",
                "cond_base", "cond", "zone_t"]
        for k in keys:
            out["fl_" + k] = np.asarray([r.get(k) if r.get(k) is not None else np.full(n, np.nan) for r in log],
                                        dtype=float)
        for k in ("flood", "charge", "pressure", "p_sum", "p_zone", "tank", "occ", "comfort_now"):
            out["fl_" + k] = np.asarray([r.get(k, np.nan) for r in log], dtype=float)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    reg, en, co = (float(np.mean(out[k])) for k in ("regret", "energy", "carbon"))
    diag = policy.experiment_diagnostics() if hasattr(policy, "experiment_diagnostics") else {}
    print(json.dumps({"class": a.cls, "scenario": a.scenario, "mean_reward": summ["mean_reward"], "regret": reg,
                      "energy": en, "carbon": co, "gas_kw": float(np.mean(gas)) / 1000, "pump_kw": float(np.mean(pump)) / 1000, "steps": len(z),
                      "diag": {k: v for k, v in diag.items() if k.startswith("flood")}}))


if __name__ == "__main__":
    main()
