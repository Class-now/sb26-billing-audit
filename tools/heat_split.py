"""Where the gas goes on the new simulator (policy note 2026-11-19 14:50, 1-A). Read-only measurement.

Runs one scenario for N steps with a policy and records, for every VAV call of compute_reheat_energy_rate (simulator_flexible_floor_plan step loop):
air flow, AHU supply temp, zone temp, reheat (coil) heat, air-side heat, damper, valve, AHU static pressure,
run status, recirculation, outside temp. Also per-step gas/pump from reward info and zone comfort bounds/occupancy.

Usage:
  python tools/heat_split.py --class WideHotStorageReservePolicy --policy-file policies/penguin_hs340.py \
      --scenario building_train_1/fairbanks_1 --steps 2016 --out logs/hs-fairbanks_1.npz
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

    step = [0]
    rec = []  # step, vav_id, flow, supply_t, zone_t, water_t, reheat_w, air_w, damper, valve, sp, run, recirc, oat
    vav_ids = {}
    orig_apply = vav_mod.Vav.compute_reheat_energy_rate

    def apply_spy(self, supply_air_temp, input_water_temp):
        out = orig_apply(self, supply_air_temp, input_water_temp)
        try:
            flow = self.flow_rate_demand if (self.damper_setting > 0 and self.max_air_flow_rate > 0) else 0.0
            zone_temp = self.zone_air_temperature
            rh = out
            air = flow * constants.AIR_DENSITY * constants.AIR_HEAT_CAPACITY * (supply_air_temp - zone_temp)
            ah = self._air_handler
            run = 1.0 if int(ah.run_command) == 1 else 0.0
            try:
                oat = float(ah.outside_air_temperature_sensor)
            except Exception:
                oat = np.nan
            vid = vav_ids.setdefault(id(self), len(vav_ids))
            rec.append((step[0], vid, flow, supply_air_temp, zone_temp, input_water_temp, rh, air,
                        self.damper_setting, self.reheat_valve_setting, ah.supply_air_static_pressure_sensor,
                        run, ah.recirculation, oat))
        except Exception as e:  # never break the run
            rec.append((step[0], -1) + (np.nan,) * 12)
        return out

    vav_mod.Vav.compute_reheat_energy_rate = apply_spy

    zones, gas, pump = [], [], []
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
        step[0] += 1
        return info, resp

    env.get_reward_info_and_response = spy
    summ = ev.run_policy(env, tracker, policy, a.steps)
    rc = tracker.reward_components
    out = {"zones": np.asarray(zones, dtype=float), "gas_w": np.asarray(gas, dtype=float),
           "pump_w": np.asarray(pump, dtype=float), "vav": np.asarray(rec, dtype=float),
           "regret": np.asarray([r.get("normalized_productivity_regret", 0.0) for r in rc]),
           "energy": np.asarray([r.get("normalized_energy_cost", 0.0) for r in rc]),
           "carbon": np.asarray([r.get("normalized_carbon_emission", 0.0) for r in rc])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(json.dumps({"class": a.cls, "scenario": a.scenario, "mean_reward": summ["mean_reward"],
                      "regret": float(out["regret"].mean()), "energy": float(out["energy"].mean()),
                      "carbon": float(out["carbon"].mean()), "gas_kw": float(np.mean(gas)) / 1000,
                      "steps": len(zones), "vav_records": len(rec), "n_vav": len(vav_ids)}))


if __name__ == "__main__":
    main()
