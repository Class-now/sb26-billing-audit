"""1-C (policy 2026-11-19 14:50, spec 18340c1b 1-B): cooling time-shift reading on simv2.

Per step: hour, dow, AC W, blower W, outside temp, AHU running, mean zone temp (all / occupied),
zone heat removed by the supply air (sum over VAVs of flow*rho*c*(zone - supply) where positive),
occupied zones, electricity cost and carbon (reward components), normalized energy/carbon/regret.

Usage:
  .venv/Scripts/python tools/cool_trace.py --scenario building_train_1/phoenix_5 --steps 2016 --out logs/ct-phoenix_5.npz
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
    ap.add_argument("--policy-file", type=Path, default=Path("policies/penguin_hs340.py"))
    ap.add_argument("--class", dest="cls", default="WideHotStorageReservePolicy")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import vav as vav_mod
    from smart_buildings.smart_control.simulator import constants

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

    acc = {"cool_w": 0.0, "oat": np.nan, "run": 0.0}
    orig_apply = vav_mod.Vav.compute_reheat_energy_rate

    def apply_spy(self, supply_air_temp, input_water_temp):
        out = orig_apply(self, supply_air_temp, input_water_temp)
        try:
            flow = self.flow_rate_demand if (self.damper_setting > 0 and self.max_air_flow_rate > 0) else 0.0
            q = flow * constants.AIR_DENSITY * constants.AIR_HEAT_CAPACITY * (self.zone_air_temperature - supply_air_temp)
            if q > 0:
                acc["cool_w"] += q
            ah = self._air_handler
            if int(ah.run_command) == 1:
                acc["run"] = 1.0
            acc["oat"] = float(ah.outside_air_temperature_sensor)
        except Exception:
            pass
        return out

    vav_mod.Vav.compute_reheat_energy_rate = apply_spy

    rows = []
    seen = {"ts": None}
    orig = env.get_reward_info_and_response

    def spy():
        info, resp = orig()
        ts = env.current_simulation_timestamp
        if seen["ts"] == ts:
            return info, resp
        seen["ts"] = ts
        ah = info.air_handler_reward_infos
        zr = info.zone_reward_infos
        zt = np.array([zr[k].zone_air_temperature for k in zr])
        occ = np.array([zr[k].average_occupancy for k in zr]) > 0.05
        rows.append((
            ts.hour + ts.minute / 60.0, ts.dayofweek,
            sum(abs(ah[k].air_conditioning_electrical_energy_rate) for k in ah),
            sum(ah[k].blower_electrical_energy_rate for k in ah),
            acc["oat"], acc["run"], zt.mean(), zt[occ].mean() if occ.any() else np.nan,
            acc["cool_w"], occ.sum(),
        ))
        acc["cool_w"] = 0.0
        acc["run"] = 0.0
        return info, resp

    env.get_reward_info_and_response = spy
    summ = ev.run_policy(env, tracker, policy, a.steps)
    rc = tracker.reward_components
    arr = np.asarray(rows, dtype=float)
    n = min(len(arr), len(rc))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out, rows=arr[:n],
        cols=np.array(["hour", "dow", "ac_w", "blower_w", "oat", "run", "zt_mean", "zt_occ", "cool_w", "n_occ"]),
        regret=np.asarray([r.get("normalized_productivity_regret", 0.0) for r in rc])[:n],
        energy=np.asarray([r.get("normalized_energy_cost", 0.0) for r in rc])[:n],
        carbon=np.asarray([r.get("normalized_carbon_emission", 0.0) for r in rc])[:n],
        elec_cost=np.asarray([r.get("electricity_energy_cost", 0.0) for r in rc])[:n],
        carbon_kg=np.asarray([r.get("carbon_emitted", 0.0) for r in rc])[:n])
    print(json.dumps({"scenario": a.scenario, "mean_reward": summ["mean_reward"], "rows": len(arr), "rc": len(rc)}))


if __name__ == "__main__":
    main()
