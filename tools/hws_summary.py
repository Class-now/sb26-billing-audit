"""Summarise a measure_hws.py log (rows are logged twice per step; keep every other row)."""
import sys

import numpy as np

d = np.load(sys.argv[1])
r = d["rows"]
cols = list(d["cols"])
print("rows", len(r), "dup check (row0==row1):", np.allclose(r[0::2][:50], r[1::2][:50]))
r = r[1::2]
C = {c: r[:, i] for i, c in enumerate(cols)}
print("tank range %.1f..%.1f  setpoint values %s" % (C["tank"].min(), C["tank"].max(), np.unique(np.round(C["setpoint"]))))
for sp in np.unique(np.round(C["setpoint"])):
    m = np.round(C["setpoint"]) == sp
    print("setpoint %.0f: n=%d gas %.0f W  flow %.6f  pump_on %.2f  tank_dT %.3f  tank %.1f  return %.1f" % (
        sp, m.sum(), C["gas_w"][m].mean(), C["flow"][m].mean(), C["pump_on"][m].mean(), C["tank_dT"][m].mean(),
        C["tank"][m].mean(), C["return"][m].mean()))
for lab, m in (("flow>0", C["flow"] > 1e-7), ("flow=0", C["flow"] <= 1e-7)):
    print(lab, "n=%d gas %.0f W share %.0f%%" % (m.sum(), C["gas_w"][m].mean() if m.any() else 0,
                                                 100 * C["gas_w"][m].sum() / C["gas_w"].sum()))
print("first 40 steps: setpoint tank return dT flow pump gas")
for i in range(0, min(len(r), 400), 10):
    print("%3d %.0f %.2f %.2f %+.3f %.6f %.0f %.0f" % (i, C["setpoint"][i], C["tank"][i], C["return"][i], C["tank_dT"][i],
                                                     C["flow"][i], C["pump_on"][i], C["gas_w"][i]))
