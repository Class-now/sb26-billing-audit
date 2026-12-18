"""Step trace for the standby-band mechanism (review 2026-12-11, item 1 and 2). Read-only measurement.

Runs one scenario with a policy and records per step: every zone's air temperature, heating setpoint
and occupancy (from the reward info the tracker already requests), boiler gas, total reheat-coil heat
(summed over the simulator's own compute_reheat_energy_rate calls), outside air temperature and the
three reward components. Nothing is queried that the evaluation does not already compute, so the
trajectory is identical to tools/local_eval.py.

Usage:
  python tools/standby_trace.py --policy-file <nb_policy.py> --class SmoothRefinedRecoveryPolicy \
      [--kwargs '{"parameters":{"standby_minimum":255.0,"standby_maximum":315.0}}'] \
      --scenario holdout_b2/holdout_fairbanks_m4_2 --steps 8640 --out logs/standby/<name>.npz
Summaries: tools/standby_summary.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-file", type=Path, required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--kwargs", default="{}")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    policy_file = a.policy_file.resolve()
    out_path = a.out.resolve()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if os.name == "nt":
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.simulator import vav as vav_mod

    spec = importlib.util.spec_from_file_location("mypolicy", policy_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    input_dir = Path("smart_buildings/training_scenarios") / a.scenario
    env = ev.load_hybrid_environment(input_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, input_dir)
    policy = getattr(mod, a.cls)(meta, env.action_spec(), **json.loads(a.kwargs))

    step = [0]
    coil = defaultdict(float)
    oat = {}
    orig_reheat = vav_mod.Vav.compute_reheat_energy_rate

    def reheat_spy(self, supply_air_temp, input_water_temp):
        out = orig_reheat(self, supply_air_temp, input_water_temp)
        try:
            coil[step[0]] += float(out)
            if step[0] not in oat:
                oat[step[0]] = float(self._air_handler.outside_air_temperature_sensor)
        except Exception:
            pass
        return out

    vav_mod.Vav.compute_reheat_energy_rate = reheat_spy

    zt, zh, zo, gas = [], [], [], []
    orig = env.get_reward_info_and_response
    calls = [0]

    def spy():
        info, resp = orig()
        # Each step asks twice: env.step (reward) and the tracker (components).
        # Record the tracker's call only, so one row is one step.
        calls[0] += 1
        if calls[0] % 2:
            return info, resp
        zr = info.zone_reward_infos
        ids = sorted(zr)
        zt.append([zr[k].zone_air_temperature for k in ids])
        zh.append([zr[k].heating_setpoint_temperature for k in ids])
        zo.append([zr[k].average_occupancy for k in ids])
        bo = info.boiler_reward_infos
        gas.append(sum(bo[k].natural_gas_heating_energy_rate for k in bo))
        step[0] += 1
        return info, resp

    env.get_reward_info_and_response = spy
    summ = ev.run_policy(env, tracker, policy, a.steps)
    rc = tracker.reward_components
    n = len(gas)
    out = {
        "zone_t": np.asarray(zt, dtype=np.float32),
        "zone_heat_sp": np.asarray(zh, dtype=np.float32),
        "zone_occ": np.asarray(zo, dtype=np.float32),
        "gas_w": np.asarray(gas, dtype=float),
        # spy steps are counted before the reward call of the same step
        "coil_w": np.asarray([coil.get(i, 0.0) for i in range(n)], dtype=float),
        "oat_k": np.asarray([oat.get(i, np.nan) for i in range(n)], dtype=float),
        "regret": np.asarray([r.get("normalized_productivity_regret", 0.0) for r in rc]),
        "energy": np.asarray([r.get("normalized_energy_cost", 0.0) for r in rc]),
        "carbon": np.asarray([r.get("normalized_carbon_emission", 0.0) for r in rc]),
        "weights": np.asarray([tracker.productivity_weight, tracker.energy_weight, tracker.carbon_weight]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    print(json.dumps({"class": a.cls, "kwargs": a.kwargs, "scenario": a.scenario,
                      "mean_reward": summ["mean_reward"], "steps": n,
                      "regret": float(out["regret"].mean()), "energy": float(out["energy"].mean()),
                      "carbon": float(out["carbon"].mean()), "gas_kw": float(np.mean(gas)) / 1000,
                      "coil_kw": float(out["coil_w"].mean()) / 1000}))


if __name__ == "__main__":
    main()
