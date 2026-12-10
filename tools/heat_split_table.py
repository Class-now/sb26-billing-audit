"""Tables 1-5 of the 1-A measurement (policy 2026-11-19 14:50) from logs/hs-*.npz written by heat_split.py.

vav columns: step, vav, flow(m3/s), supply_t, zone_t, water_t, reheat_w, air_w, damper, valve, sp, run, recirc, oat
reward-info arrays (zones, gas_w) have 2 entries per policy step; VAV records are indexed by the reward-call
counter, so policy step = vav_step // 2 and the gas of step k is gas_w[2k].
"""
import sys
import numpy as np

RHOC = 1.2 * 1006.0


def table(path):
    d = np.load(path)
    v = d["vav"]
    v = v[v[:, 1] >= 0]
    g = d["gas_w"][0::2] / 1000.0
    z = d["zones"][0::2]  # steps x zones x (T, low, high, occ)
    n = len(g)
    st = (v[:, 0] // 2).astype(int)
    keep = st < n
    v, st = v[keep], st[keep]
    flow, sup, zt, rh, air, damper, valve, sp, run, recirc, oat = (v[:, i] for i in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13))
    occ_step = (z[:, :, 3] > 0.01).any(axis=1)
    occ = occ_step[st]
    heat_on = rh > 1.0
    disc = np.where(flow > 1e-6, sup + rh / np.maximum(flow * RHOC, 1e-9), sup)
    # (a) net into zone by heated VAVs, (b) heating outside air (heated VAVs), (c) unheated VAVs cooling the zone
    net_a = np.where(heat_on, rh + air, 0.0)
    oa_b = np.where(heat_on, -air, 0.0)
    hstep = np.zeros(n, bool); np.logical_or.at(hstep, st, heat_on)
    cool_c = np.where(~heat_on & hstep[st], np.maximum(-air, 0.0), 0.0)  # only on steps where some VAV heats
    tot_rh = rh.sum()
    print(f"== {path}  steps {n}  gas mean {g.mean():.1f} kW  coil heat mean {tot_rh / n / 1000:.1f} kW  "
          f"occupied steps {occ_step.mean():.2f}  OAT mean {np.nanmean(oat):.1f} K")
    print(f"  ratio gas/coil {g.sum() / (tot_rh / 1000):.3f}")
    print("1. split (share of coil heat; kW mean over all steps)")
    for name, arr in (("(a) net into heated zones", net_a), ("(b) warming outside air", oa_b),
                      ("(c) unheated VAVs cooling (heating steps)", cool_c)):
        s = arr.sum()
        print(f"   {name:36s} {s / n / 1000:7.1f} kW  {s / tot_rh * 100:6.1f}%   occupied {arr[occ].sum() / max(s, 1e-9) * 100:5.1f}% / empty {arr[~occ].sum() / max(s, 1e-9) * 100:5.1f}%")
    print("2. discharge temp weighted by coil heat")
    w = rh[heat_on]
    dd = disc[heat_on]
    if w.sum() > 0:
        for thr in (1.0, 2.0, 4.0):
            print(f"   within {thr:.0f} K of 308.15: {w[dd >= 308.15 - thr].sum() / w.sum() * 100:5.1f}%")
        q = np.percentile(np.repeat(dd, 1), [10, 50, 90])
        print(f"   unweighted p10/50/90 {np.round(q, 2).tolist()}  weighted mean {np.average(dd, weights=w):.2f}")
    print("3. occupied heated zones: zone_t - comfort low")
    # comfort low per step: min of zone lows among occupied zones (same schedule across zones)
    lows = np.where(z[:, :, 3] > 0.01, z[:, :, 1], np.nan)
    low_step = np.nanmax(lows, axis=1) if np.isfinite(lows).any() else np.full(n, np.nan)
    m = heat_on & occ
    gap = zt[m] - low_step[st[m]]
    gap = gap[np.isfinite(gap)]
    if len(gap):
        print(f"   n {len(gap)} median {np.median(gap):.2f} K  p25 {np.percentile(gap, 25):.2f}  p75 {np.percentile(gap, 75):.2f}  below0 {np.mean(gap < 0) * 100:.1f}%")
    # all occupied zones (from reward info)
    zz = z[occ_step]
    gz = (zz[:, :, 0] - zz[:, :, 1])[zz[:, :, 3] > 0.01]
    print(f"   all occupied zones (reward info): median {np.median(gz):.2f}  p25 {np.percentile(gz, 25):.2f}  p75 {np.percentile(gz, 75):.2f}")
    print("4. AHU static pressure / recirculation while heating")
    hs = np.zeros(n, bool)
    np.logical_or.at(hs, st, heat_on)
    sps = np.full(n, np.nan); rc = np.full(n, np.nan); rn = np.zeros(n)
    sps[st] = sp; rc[st] = recirc; rn[st] = run
    on = sps > 0.5  # run flag was not recorded correctly in the 11-19 logs (IntEnum str); static pressure is 0 when off
    print(f"   heating steps {hs.mean():.2f}; of those AHU on {on[hs].mean():.2f}; sp>200 Pa {np.mean(sps[hs & on] > 200.5):.2f} "
          f"(p50 {np.nanmedian(sps[hs & on]) if (hs & on).any() else np.nan:.0f} Pa); recirc<0.7 {np.mean(rc[hs & on] < 0.699):.2f}")
    m0 = (~heat_on) & (sp > 0.5) & np.isin(st, np.where(hs)[0])
    print(f"   unheated VAV flow during heating steps: mean {flow[m0].sum() / max(hs.sum(), 1):.3f} m3/s per step;"
          f" heated VAV flow {flow[heat_on].sum() / max(hs.sum(), 1):.3f} m3/s")
    print("5. empty-time gas and start-up")
    start = np.zeros(n, bool)
    idx = np.where(occ_step[1:] & ~occ_step[:-1])[0] + 1
    for i in idx:
        start[max(0, i - 36):i] = True
    empty = ~occ_step
    print(f"   gas share empty {g[empty].sum() / g.sum() * 100:.1f}%  of which start-up (3 h before) {g[empty & start].sum() / max(g[empty].sum(), 1e-9) * 100:.1f}%")
    print(f"   AHU on during empty steps {on[empty].mean() * 100:.1f}% (start-up {on[empty & start].mean() * 100 if (empty & start).any() else 0:.1f}%, other {on[empty & ~start].mean() * 100:.1f}%)")
    print(f"   reward {(-d['regret'] * 0.6 - d['energy'] * 0.2 - d['carbon'] * 0.2).mean() if False else ''}regret {d['regret'].mean():.5f} energy {d['energy'].mean():.5f} carbon {d['carbon'].mean():.5f}")


for p in sys.argv[1:]:
    table(p)
