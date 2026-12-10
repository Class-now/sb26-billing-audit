"""Read-only: where the remaining gas of a band/flood week burns (logs/fl-*.npz from measure_flood.py).

Classes per policy step: flood (release with flooded loop), charge (tank rises into the next step, not flood), other.
"""
import sys
import numpy as np

for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    n = len(d["fl_flood"])
    g = d["gas_w"] / 1000.0
    dup = len(g) == 2 * n
    if dup:
        same = float(np.mean(np.isclose(g[0::2], g[1::2])))
        g2 = g.reshape(n, 2)
        print(path, "gas has 2 entries per step; identical pairs %.2f" % same)
        g = g2.mean(axis=1)
    else:
        g = g[:n]
        print(path)
    flood = d["fl_flood"] > 0.5
    tank = d["fl_tank"]
    rise = np.zeros(n, bool)
    rise[:-1] = tank[1:] > tank[:-1] + 0.3
    charge = rise & ~flood
    other = ~flood & ~charge
    occ = d["fl_occ"] > 0.01
    q = d["fl_q_actual"].sum(axis=1) / 1000.0
    qb = d["fl_q_base"].sum(axis=1) / 1000.0
    p = d["fl_pressure"]
    pz = d["fl_p_zone"]
    print("  steps %d gas mean %.1f kW; tank nan %.2f; q_actual mean %.1f kW" % (n, g.mean(), np.isnan(tank).mean(), np.nanmean(q)))
    for name, m in (("flood", flood), ("charge", charge), ("other", other),
                    ("flood&occ", flood & occ), ("flood&empty", flood & ~occ),
                    ("other&occ", other & occ), ("other&empty", other & ~occ),
                    ("flood p>=19.9", flood & (p >= 19.9)), ("flood pzone>20", flood & (pz > 20.0))):
        if not m.any():
            print("  %-16s none" % name)
            continue
        gm = g[m]
        print("  %-16s steps %.3f  gas mean %6.1f  share %.2f  burning(>5kW) %.2f  heat q mean %6.1f  tank mean %.1f" % (
            name, m.mean(), gm.mean(), gm.sum() / g.sum(), (gm > 5).mean(), np.nanmean(q[m]), np.nanmean(tank[m])))
    # 'other' steps: what do they look like
    m = other & (g > 5)
    if m.any():
        print("  other&burning: steps %.3f gas p10/50/90 %s  q_base mean %.1f  tank p10/50/90 %s  valves mean %.2f" % (
            m.mean(), np.round(np.percentile(g[m], [10, 50, 90]), 1).tolist(), np.nanmean(qb[m]),
            np.round(np.nanpercentile(tank[m], [10, 50, 90]), 1).tolist(), float(np.nanmean(d["fl_valves"][m]))))
        # position relative to charge steps
        prev_charge = np.zeros(n, bool); prev_charge[1:] = charge[:-1]
        next_charge = np.zeros(n, bool); next_charge[:-1] = charge[1:]
        print("    of these: right after a charge step %.2f, right before %.2f" % (prev_charge[m].mean(), next_charge[m].mean()))
    m = flood & (g > 5)
    if m.any():
        prev_charge = np.zeros(n, bool); prev_charge[1:] = charge[:-1]
        print("  flood&burning: steps %.3f gas p10/50/90 %s  q mean %.1f  pressure mean %.1f  after-charge %.2f  tank p50 %.1f" % (
            m.mean(), np.round(np.percentile(g[m], [10, 50, 90]), 1).tolist(), q[m].mean(), p[m].mean(), prev_charge[m].mean(),
            np.nanmedian(tank[m])))
    # gas vs heat ratio
    print("  total heat (q_actual on flood steps only is logged) flood %.1f kW avg over all steps; gas/all %.1f" % (
        (q * flood).mean(), g.mean()))
