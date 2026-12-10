"""Cooling-side damper trace (policy note 2026-11-18 14:50, 1-C).

Per step and zone: the damper the policy commanded (decoded from its action), and from the reward info the zone
temperature, heating/cooling setpoints, occupancy and air flow, plus the AHU cooling (AC) W.  Policy zones are matched
to reward zones by temperature correlation over the run.

Reports, over steps where the AHU cools (AC W > 1 kW):
 (1) share of empty-zone damper-steps at MIN_DAMPER (<= min+0.005) and the share of AC W those zones' air carries
 (2) empty zones: (cooling setpoint - zone T) distribution (how far below the standby upper bound they sit)
 (3) occupied: the hottest occupied zone's damper (share at 1.0)

Usage:
  .venv/Scripts/python tools/damper_trace.py --class WideHotStorageReservePolicy \
      --scenario building_train_1/phoenix_5 --steps 2016 --out logs/dmp-phoenix_5-hs340.npz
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
    pol_d, pol_t, rew = [], [], []
    orig_act = policy.get_action

    def act(obs):
        action = orig_act(obs)
        dlim = policy._normalization_limits("supply_air_damper_percentage_command", 0.0, 1.0)
        d = np.clip(policy._decode_action(np.asarray(action["continuous_action"])[policy.damper_indices], dlim), 0, 1)
        pol_d.append(np.asarray(d, dtype=float))
        pol_t.append(np.asarray(policy.previous_observed, dtype=float))
        return action

    policy.get_action = act
    orig = env.get_reward_info_and_response
    seen = {"ts": None}

    def spy():
        info, resp = orig()
        ts = env.current_simulation_timestamp
        if seen["ts"] == ts:
            return info, resp
        seen["ts"] = ts
        zr = info.zone_reward_infos
        ids = sorted(zr)
        ah = info.air_handler_reward_infos
        ac = sum(abs(ah[k].air_conditioning_electrical_energy_rate) for k in ah)
        rew.append([(zr[k].zone_air_temperature, zr[k].heating_setpoint_temperature,
                     zr[k].cooling_setpoint_temperature, zr[k].average_occupancy, zr[k].air_flow_rate, ac)
                    for k in ids])
        return info, resp

    env.get_reward_info_and_response = spy
    ev.run_policy(env, tracker, policy, a.steps)
    D, PT, R = np.asarray(pol_d), np.asarray(pol_t), np.asarray(rew, dtype=float)
    n = min(len(D), len(R))
    # action at step t acts on the reward read at step t (same ordering as measure_flood); align on the shorter.
    D, PT, R = D[:n], PT[:n], R[:n]
    T, lo, hi, occ, flow, ac = (R[..., i] for i in range(6))
    ac = ac[:, 0]
    # match policy zone i -> reward zone j by temperature correlation
    c = np.corrcoef(PT.T, T.T)[:PT.shape[1], PT.shape[1]:]
    match = np.argmax(np.nan_to_num(c), axis=1)
    Dm = np.full_like(T, np.nan)
    Dm[:, match] = D
    mind = float(policy.MIN_DAMPER)
    cool = ac > 1000.0
    empty = (occ <= 0.05) & cool[:, None]
    occd = (occ > 0.05) & cool[:, None]
    at_min = Dm <= mind + 0.005
    flow_tot = flow.sum(1, keepdims=True)
    ac_share_empty_min = float(np.sum((flow * (empty & at_min)).sum(1) / np.maximum(flow_tot[:, 0], 1e-9) * ac)
                               / max(np.sum(ac[cool]), 1e-9))
    ac_share_empty = float(np.sum((flow * empty).sum(1) / np.maximum(flow_tot[:, 0], 1e-9) * ac)
                           / max(np.sum(ac[cool]), 1e-9))
    gap = (hi - T)[empty]
    hot_d = []
    for t in np.flatnonzero(cool):
        o = np.flatnonzero(occ[t] > 0.05)
        if o.size:
            z = o[np.argmax(T[t, o] - hi[t, o])]
            hot_d.append(Dm[t, z])
    hot_d = np.asarray(hot_d, dtype=float)
    res = {"class": a.cls, "scenario": a.scenario, "steps": int(n), "cool_steps": int(cool.sum()),
           "match_unique": int(len(set(match.tolist()))), "zones": int(T.shape[1]),
           "1_empty_at_min_share": float(at_min[empty].mean()) if empty.any() else None,
           "1_ac_share_empty": ac_share_empty, "1_ac_share_empty_at_min": ac_share_empty_min,
           "2_empty_gap_to_upper_K_p10_p50_p90": [float(x) for x in np.percentile(gap, [10, 50, 90])] if gap.size else None,
           "3_hottest_occ_damper_eq1_share": float(np.mean(hot_d >= 0.99)) if hot_d.size else None,
           "3_hottest_occ_damper_median": float(np.median(hot_d)) if hot_d.size else None,
           "occ_damper_median": float(np.nanmedian(Dm[occd])) if occd.any() else None,
           "empty_damper_median": float(np.nanmedian(Dm[empty])) if empty.any() else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, dampers=Dm, zones=R, match=match)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
