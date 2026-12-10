"""1-C reading from a cool_trace.py log (spec 18340c1b 1-B, policy 2026-11-19 14:50).

[1] by hour band: AC W / zone heat removed (cooling multiplier), price of 1 W of AC in reward units
    (normalized energy+carbon per AC W, weighted 0.2/0.2 like the score), and their product = reward per W of heat.
    Ratio 13-17 vs 06-10.
[2] evening drift: after the last AHU-running step of each weekday, mean zone temp rise in the first 2 hours (K/h);
    morning pull-down: heat removed (kWh) per K of mean zone temp drop during the first running hours.
Condition: ratio >= 1.2 and drift <= 0.5 K/h.
"""
import sys

import numpy as np

STEP_H = 5 / 60

for path in sys.argv[1:]:
    d = np.load(path)
    r = d["rows"]
    C = {c: r[:, i] for i, c in enumerate(d["cols"])}
    en, ca, rg = d["energy"], d["carbon"], d["regret"]
    ac, q, h = C["ac_w"], C["cool_w"], C["hour"]
    print("==", path, "steps", len(r), "| AC mean %.1f kW, heat removed mean %.1f kW, oat mean %.1f K" % (
        ac.mean() / 1e3, q.mean() / 1e3, np.nanmean(C["oat"])))
    print("   score parts mean: regret %.5f energy %.5f carbon %.5f" % (rg.mean(), en.mean(), ca.mean()))
    ec = 0.2 * en + 0.2 * ca
    elec = ac + C["blower_w"]
    val = np.where(elec > 100, ec / np.maximum(elec, 1), np.nan)  # reward units per W of electricity
    print("[1] band   AC%%   AC/heat  value/W(e-9)  value/W_heat(e-9)  oat")
    res = {}
    for lo, hi in ((0, 6), (6, 10), (10, 13), (13, 17), (17, 21), (21, 24)):
        m = (h >= lo) & (h < hi) & (q > 1000)
        if not m.any():
            print("   %02d-%02d  (no cooling)" % (lo, hi))
            continue
        mult = ac[m].sum() / q[m].sum()
        v = np.nanmean(val[m])
        res[(lo, hi)] = mult * v
        print("   %02d-%02d  %4.1f  %7.3f   %8.3f       %8.3f        %.1f" % (
            lo, hi, 100 * ac[m].sum() / ac.sum(), mult, v * 1e9, mult * v * 1e9, np.nanmean(C["oat"][m])))
    if (6, 10) in res and (13, 17) in res:
        print("   ratio 13-17 / 06-10 (reward per W of heat): %.2f" % (res[(13, 17)] / res[(6, 10)]))
    # [2] drift after AHU stops, per day
    run = C["run"] > 0
    day = np.cumsum(np.r_[0, np.diff(h) < 0])
    drifts, pulls = [], []
    for dd in np.unique(day):
        idx = np.where(day == dd)[0]
        on = idx[run[idx]]
        if len(on) < 12:
            continue
        last = on[-1]
        k = int(round(2 / STEP_H))
        seg = np.arange(last + 1, min(last + 1 + k, len(r)))
        if len(seg) == k and not run[seg].any():
            drifts.append((C["zt_mean"][seg[-1]] - C["zt_mean"][last]) / 2.0)
        first = on[0]
        k1 = int(round(1 / STEP_H))
        seg1 = np.arange(first, min(first + k1, len(r)))
        dT = C["zt_mean"][first - 1 if first > 0 else first] - C["zt_mean"][seg1[-1]]
        kwh = q[seg1].sum() * STEP_H / 1e3
        if dT > 0.1:
            pulls.append(kwh / dT)
    if drifts:
        print("[2] evening drift first 2 h after AHU off: median %.2f K/h (n=%d, %s)" % (
            np.median(drifts), len(drifts), ", ".join("%.2f" % x for x in drifts)))
    if pulls:
        print("    morning pull-down: median %.0f kWh per K of mean zone temp (n=%d)" % (np.median(pulls), len(pulls)))
    zo = C["zt_occ"]
    print("    occupied mean zone temp by band: " + "  ".join(
        "%02d-%02d %.2f" % (lo, hi, np.nanmean(zo[(h >= lo) & (h < hi)]))
        for lo, hi in ((6, 10), (10, 13), (13, 17), (17, 21))))
