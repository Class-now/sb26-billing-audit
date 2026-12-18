"""Summarise standby traces (tools/standby_trace.py) of srr against srr-s255 on the same scenarios.

usage: python tools/standby_summary.py <trace_dir> <prefix> [--startup-hours 3]
Pairs <prefix>-b<i>-srr.npz with <prefix>-b<i>-s255.npz and prints:
  - per scenario: |reward| and its comfort / energy / carbon parts for both, gas and coil heat (kW mean),
  - gas by period: empty building, start-up (the hours before the first occupied step), occupied,
  - the empty-room temperature distribution: per zone, the lowest air temperature while that zone
    is unoccupied; share of unoccupied zone-steps below 273.15 K; hours per zone below 273.15 K,
  - delta gas against delta coil heat (gas is burner heat on the fixed simulator; if the two
    deltas match, the gain is delivered heat, not a billing term).
"""
import argparse
from pathlib import Path

import numpy as np

STEP_H = 5 / 60


def periods(occ_total, startup_steps):
    occupied = occ_total > 0
    n = len(occupied)
    nxt = np.full(n, n * 10)
    last = n * 10
    for i in range(n - 1, -1, -1):
        if occupied[i]:
            last = i
        nxt[i] = last
    startup = (~occupied) & (nxt - np.arange(n) <= startup_steps)
    empty = (~occupied) & (~startup)
    return empty, startup, occupied


def summarise(path, startup_steps, ref_gas=None):
    z = np.load(path)
    w = z["weights"]
    t, occ = z["zone_t"].astype(float), z["zone_occ"].astype(float)
    occ_total = occ.sum(1)
    empty, startup, occupied = periods(occ_total, startup_steps)
    gas = z["gas_w"] / 1000
    unocc = occ <= 0
    zmin = np.array([t[unocc[:, j], j].min() if unocc[:, j].any() else np.nan for j in range(t.shape[1])])
    below = (t < 273.15) & unocc
    # day types (episode days of 288 steps): empty day (nobody all day, weekends), the first occupied
    # day after an empty day, other occupied days
    nday = len(gas) // 288
    day_occ = np.array([occ_total[d * 288:(d + 1) * 288].max() > 0 for d in range(nday)])
    dtype = np.where(~day_occ, 0, 2)
    for d in range(1, nday):
        if day_occ[d] and not day_occ[d - 1]:
            dtype[d] = 1
    step_type = np.repeat(dtype, 288)
    step_type = np.concatenate([step_type, np.full(len(gas) - len(step_type), 2)])
    by_day = {k: gas[step_type == k].sum() / len(gas) for k in range(3)}
    tmin_day = {k: (np.nanmin(t[step_type == k]) if (step_type == k).any() else np.nan) for k in range(3)}
    comfort_day = {k: -w[0] * z["regret"][step_type == k].sum() / len(gas) for k in range(3)}
    # unoccupied steps split by the reference (srr) gas rate: float (< 50 kW) and warm-up (>= 50 kW)
    g_ref = gas if ref_gas is None else ref_gas
    vacant = occ_total <= 0
    gas_float = gas[vacant & (g_ref < 50)].sum() / len(gas)
    gas_warm = gas[vacant & (g_ref >= 50)].sum() / len(gas)
    tmean = np.average(t, axis=1)
    lows = [tmean[d * 288:(d + 1) * 288].min() for d in range(nday) if dtype[d] == 0]
    tmean_low = float(np.mean(lows)) if lows else np.nan
    return dict(
        total=-(w[0] * z["regret"] - w[1] * z["energy"] - w[2] * z["carbon"]).mean(),
        comfort=-w[0] * z["regret"].mean(), energy=w[1] * z["energy"].mean(), carbon=w[2] * z["carbon"].mean(),
        gas=gas.mean(), coil=z["coil_w"].mean() / 1000,
        gas_empty=gas[empty].sum() / len(gas), gas_startup=gas[startup].sum() / len(gas),
        gas_occ=gas[occupied].sum() / len(gas),
        zmin=zmin, below_share=below.sum() / max(unocc.sum(), 1),
        below_hours=below.sum(0) * STEP_H, oat_min=np.nanmin(z["oat_k"]), steps=len(gas),
        gas_float=gas_float, gas_warm=gas_warm, tmean_low=tmean_low,
        gas_d0=by_day[0], gas_d1=by_day[1], gas_d2=by_day[2],
        comf_d0=comfort_day[0], comf_d1=comfort_day[1], comf_d2=comfort_day[2],
        tmin_d0=tmin_day[0], n_empty_days=int((dtype == 0).sum()),
        t_empty_min=np.nanmin(np.where(unocc, t, np.nan)),
        t_occ_min=np.nanmin(np.where(occ > 0, t, np.nan)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("--startup-hours", type=float, default=3.0)
    a = ap.parse_args()
    ss = int(round(a.startup_hours / STEP_H))
    pairs = []
    for f in sorted(a.dir.glob(f"{a.prefix}-b*-srr.npz")):
        g = f.with_name(f.name.replace("-srr.npz", "-s255.npz"))
        if g.exists():
            r = summarise(f, ss)
            ref = np.load(f)["gas_w"] / 1000
            pairs.append((f.name.split("-")[1], r, summarise(g, ss, ref)))
    if not pairs:
        print("no pairs")
        return
    print(f"{len(pairs)} pairs, start-up window {a.startup_hours} h")
    print(f"{'bld':4s} {'srr':>9s} {'s255':>9s} {'d%':>6s} | {'dcomf':>9s} {'denergy':>9s} {'dcarbon':>9s} | "
          f"{'dgas kW':>8s} {'dcoil kW':>8s} | {'dgas_empty':>10s} {'dgas_start':>10s} {'dgas_occ':>9s} | "
          f"{'Tmin_e srr':>10s} {'Tmin_e s255':>11s} {'Tmin_occ':>8s} {'OATmin':>7s}")
    agg = {k: [] for k in ("srr", "s255")}
    for b, r, s in pairs:
        agg["srr"].append(r)
        agg["s255"].append(s)
        print(f"{b:4s} {r['total']:.6f} {s['total']:.6f} {100*(s['total']/r['total']-1):+6.2f} | "
              f"{s['comfort']-r['comfort']:+.2e} {s['energy']-r['energy']:+.2e} {s['carbon']-r['carbon']:+.2e} | "
              f"{s['gas']-r['gas']:+8.2f} {s['coil']-r['coil']:+8.2f} | "
              f"{s['gas_empty']-r['gas_empty']:+10.2f} {s['gas_startup']-r['gas_startup']:+10.2f} {s['gas_occ']-r['gas_occ']:+9.2f} | "
              f"{r['t_empty_min']-273.15:+10.1f} {s['t_empty_min']-273.15:+11.1f} {s['t_occ_min']-273.15:+8.1f} {s['oat_min']-273.15:+7.1f}")
    for name in ("srr", "s255"):
        xs = agg[name]
        zmin = np.concatenate([x["zmin"] for x in xs]) - 273.15
        hours = np.concatenate([x["below_hours"] for x in xs])
        gas = np.mean([x["gas"] for x in xs])
        print(f"\n[{name}] zones={len(zmin)}  empty-room minimum (C): p5 {np.nanpercentile(zmin,5):+.1f}  "
              f"p25 {np.nanpercentile(zmin,25):+.1f}  median {np.nanmedian(zmin):+.1f}  p75 {np.nanpercentile(zmin,75):+.1f}  "
              f"min {np.nanmin(zmin):+.1f}  share of zones whose minimum < 0 C: {np.mean(zmin < 0):.1%}  "
              f"< 5 C: {np.mean(zmin < 5):.1%}")
        print(f"  unoccupied zone-steps below 0 C: {np.mean([x['below_share'] for x in xs]):.1%};  "
              f"hours below 0 C per zone: median {np.median(hours):.0f}, max {hours.max():.0f} (of {xs[0]['steps']*STEP_H:.0f} h)")
        print(f"  gas mean {gas:.1f} kW: empty {np.mean([x['gas_empty'] for x in xs]):.1f}, "
              f"start-up {np.mean([x['gas_startup'] for x in xs]):.1f}, occupied {np.mean([x['gas_occ'] for x in xs]):.1f}; "
              f"coil {np.mean([x['coil'] for x in xs]):.1f} kW")
    r, s = agg["srr"], agg["s255"]
    d = lambda k: np.mean([y[k] for y in s]) - np.mean([x[k] for x in r])
    print(f"\nmean deltas s255-srr: total {d('total'):+.2e} comfort {d('comfort'):+.2e} energy {d('energy'):+.2e} "
          f"carbon {d('carbon'):+.2e}; gas {d('gas'):+.2f} kW (empty {d('gas_empty'):+.2f}, start-up {d('gas_startup'):+.2f}, "
          f"occupied {d('gas_occ'):+.2f}); coil {d('coil'):+.2f} kW")
    print(f"by day type (gas kW as share of the episode mean): empty days {d('gas_d0'):+.2f}, first occupied day after "
          f"them {d('gas_d1'):+.2f}, other occupied days {d('gas_d2'):+.2f}; comfort: empty {d('comf_d0'):+.2e}, "
          f"first {d('comf_d1'):+.2e}, other {d('comf_d2'):+.2e}; empty days per episode {r[0]['n_empty_days']}")
    print(f"unoccupied steps, split by the srr gas rate: float (<50 kW) {d('gas_float'):+.2f}, warm-up (>=50 kW) "
          f"{d('gas_warm'):+.2f}; srr: float {np.mean([x['gas_float'] for x in r]):.2f}, warm-up {np.mean([x['gas_warm'] for x in r]):.2f}")
    print(f"building-mean air temperature at its lowest on each empty day (C, mean over days and scenarios): "
          f"srr {np.mean([x['tmean_low'] for x in r]) - 273.15:+.2f}, s255 {np.mean([x['tmean_low'] for x in s]) - 273.15:+.2f}")
    print(f"lowest air temperature on empty days (C): srr {np.mean([x['tmin_d0'] for x in r]) - 273.15:+.1f} (mean over "
          f"scenarios), s255 {np.mean([x['tmin_d0'] for x in s]) - 273.15:+.1f}; srr gas on empty days "
          f"{np.mean([x['gas_d0'] for x in r]):.2f} kW-share")


if __name__ == "__main__":
    main()
