"""Cooling-side supply-air trace (policy note 2026-11-18 18:40, 1-C).

Records, for every AHU decision, what `_choose_ahu` returned (run, supply setpoint, recirculation, pressure) with the
outside and area-weighted inside temperature it saw, plus per step the AHU AC and blower W from the reward info.

Reports over cooling steps (AC W > 1 kW):
 (a) distribution of the commanded supply setpoint and the action-space lower bound
 (b) share of AC electricity on steps whose setpoint is >= lower bound + 2 K
 (c) share of running AHU-steps with recirculation at MAX_RECIRCULATION (0.7)
 (d) running AHU-steps with outside < inside - 0.5: share where recirculation was lowered below the max

Usage:
  .venv/Scripts/python tools/supply_trace.py --class WideHotStorageReservePolicy \
      --scenario building_train_1/phoenix_5 --steps 2016 --out logs/sup-phoenix_5-hs340.npz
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
    ap.add_argument("--steps", type=int, default=2016)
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

    rows = []  # step, ahu, run, setpoint, recirc, pressure, outside, inside
    state = {"step": -1, "ahu": 0}
    orig_choose = policy._choose_ahu

    def choose(group, temperature, free, low, high, max_flow, outside, water):
        c = orig_choose(group, temperature, free, low, high, max_flow, outside, water)
        inside = float(np.average(temperature[group], weights=policy.zone_area[group]))
        rows.append([state["step"], state["ahu"], c["run"], c["setpoint"], c["recirc"], c["pressure"],
                     outside, inside])
        state["ahu"] += 1
        return c

    policy._choose_ahu = choose
    orig_act = policy.get_action

    def act(obs):
        state["step"] += 1
        state["ahu"] = 0
        return orig_act(obs)

    policy.get_action = act
    orig = env.get_reward_info_and_response
    seen = {"ts": None}
    rew = []

    def spy():
        info, resp = orig()
        ts = env.current_simulation_timestamp
        if seen["ts"] == ts:
            return info, resp
        seen["ts"] = ts
        ah = info.air_handler_reward_infos
        ids = sorted(ah)
        rew.append([[abs(ah[k].air_conditioning_electrical_energy_rate) for k in ids],
                    [abs(ah[k].blower_electrical_energy_rate) for k in ids]])
        return info, resp

    env.get_reward_info_and_response = spy
    ev.run_policy(env, tracker, policy, a.steps)

    A = np.asarray(rows, dtype=float)
    R = np.asarray(rew, dtype=float)  # steps x 2 x ahus
    n = min(int(A[:, 0].max()) + 1, len(R))
    A = A[A[:, 0] < n]
    R = R[:n]
    ac_step = R[:, 0, :].sum(1)
    try:
        lim = policy._normalization_limits("supply_air_temperature_setpoint", 285.0, 305.0)
    except Exception:  # noqa: BLE001
        lim = None
    lo_bound = float(lim[0]) if lim is not None and np.ndim(lim) and np.isfinite(lim[0]) else 285.0
    step = A[:, 0].astype(int)
    run = A[:, 2] > 0.5
    cool_step = ac_step > 1000.0
    cool_row = run & cool_step[step]
    sp = A[cool_row, 3]
    # (b) AC electricity on steps where the (AC-weighted) setpoint is >= lower + 2 K
    hi_sp_steps = np.zeros(n, dtype=bool)
    for t in np.flatnonzero(cool_step):
        r = A[(step == t) & run]
        if r.size and np.any(r[:, 3] >= lo_bound + 2.0):
            hi_sp_steps[t] = True
    ac_share_hi = float(ac_step[hi_sp_steps].sum() / max(ac_step[cool_step].sum(), 1e-9))
    maxr = float(getattr(policy, "MAX_RECIRCULATION", 0.7))
    econ = cool_row & (A[:, 6] < A[:, 7] - 0.5)
    rc = tracker.reward_components
    comp = {k: float(np.mean([r.get(k, 0.0) for r in rc])) for k in
            ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")}
    res = {"class": a.cls, "scenario": a.scenario, "steps": int(n), "cool_steps": int(cool_step.sum()),
           "reward_components_mean": comp,
           "action_lower_bound_K": lo_bound, "action_limits": None if lim is None else [float(x) for x in np.ravel(lim)],
           "a_setpoint_pcts_p5_p25_p50_p75_p95": [float(x) for x in np.percentile(sp, [5, 25, 50, 75, 95])] if sp.size else None,
           "a_setpoint_hist": {str(k): int(v) for k, v in zip(*np.unique(np.round(sp, 1), return_counts=True))} if sp.size else None,
           "b_ac_share_setpoint_ge_lower_plus_2K": ac_share_hi,
           "c_recirc_at_max_share": float(np.mean(np.abs(A[cool_row, 4] - maxr) < 1e-6)) if cool_row.any() else None,
           "d_outside_colder_rows": int(econ.sum()),
           "d_recirc_lowered_share": float(np.mean(A[econ, 4] < maxr - 1e-6)) if econ.any() else None,
           "ac_kW_mean_cool": float(ac_step[cool_step].mean() / 1000.0) if cool_step.any() else None,
           "blower_kW_mean_cool": float(R[cool_step, 1, :].sum(1).mean() / 1000.0) if cool_step.any() else None,
           "outside_K_p50_cool": float(np.median(A[cool_row, 6])) if cool_row.any() else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, rows=A, rew=R)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
