"""Tables from an elec_trace.py log: cooling W by occupancy, by hour band, by comfort margin."""
import sys

import numpy as np

d = np.load(sys.argv[1])
r = d["rows"]
C = {c: r[:, i] for i, c in enumerate(d["cols"])}
ec, en, ca, rg = d["elec_cost"], d["energy"], d["carbon"], d["regret"]
elec_w = C["blower_w"] + C["ac_w"] + C["pump_w"]
price = np.where(elec_w > 1, ec / np.maximum(elec_w, 1), np.nan)
ac = C["ac_w"]
tot_ac = ac.sum()
ftot = C["flow_occ"] + C["flow_empty"]
ac_occ = np.where(ftot > 0, ac * C["flow_occ"] / np.maximum(ftot, 1e-9), 0)
print("steps", len(r), "| mean W: blower %.0f AC %.0f pump %.0f gas %.0f" % (
    C["blower_w"].mean(), ac.mean(), C["pump_w"].mean(), C["gas_w"].mean()))
print("score parts (mean normalized): regret %.5f energy %.5f carbon %.5f" % (rg.mean(), en.mean(), ca.mean()))
print("\n[1] AC by occupancy: share of AC W to occupied-zone air %.0f%%, empty-zone air %.0f%%" % (
    100 * ac_occ.sum() / tot_ac, 100 * (tot_ac - ac_occ.sum()) / tot_ac))
anyocc = C["n_occ"] > 0
print("    building has someone: %.0f%% of steps, %.0f%% of AC W; nobody: %.0f%% of AC W" % (
    100 * anyocc.mean(), 100 * ac[anyocc].sum() / tot_ac, 100 * ac[~anyocc].sum() / tot_ac))
print("\n[2] by hour band (AC share, mean price per W-step, mean normalized energy+carbon)")
for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 21), (21, 24)):
    m = (C["hour"] >= lo) & (C["hour"] < hi)
    print("    %02d-%02d  AC %4.1f%%  AC mean %6.0f W  price %.3e  E+C %.5f  regret %.5f" % (
        lo, hi, 100 * ac[m].sum() / tot_ac, ac[m].mean(), np.nanmean(price[m]), (en[m] + ca[m]).mean(), rg[m].mean()))
wk = C["dow"] >= 5
print("    weekend AC share %.1f%% (steps %.0f%%)" % (100 * ac[wk].sum() / tot_ac, 100 * wk.mean()))
print("\n[3] occupied steps by worst (zone temp - cooling setpoint) among occupied zones")
oc = C["occ_over_cool"]
for lo, hi in ((-99, -3), (-3, -1.5), (-1.5, -0.5), (-0.5, 0), (0, 99)):
    m = anyocc & (oc >= lo) & (oc < hi)
    if m.any():
        print("    [%5.1f,%5.1f) K  steps %5d  AC %4.1f%%  AC mean %6.0f W  regret %.5f" % (
            lo, hi, m.sum(), 100 * ac[m].sum() / tot_ac, ac[m].mean(), rg[m].sum() / len(r)))
