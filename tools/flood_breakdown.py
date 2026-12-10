"""Summarise logs/fl-<scenario>-<policy>.npz from tools/measure_flood.py (policy note 11-18 14:50, 1-A (i)-(iv))."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def one(path: Path):
    d = np.load(path)
    z = d["zones"]  # steps x zones x (T, low, high, occ)
    T, lo, hi, occ = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    reg = d["regret"]
    if len(z) == 2 * len(reg):  # the reward info is read twice per step; keep the second read
        z = z[1::2]
        T, lo, hi, occ = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    below = np.maximum(lo - T, 0) * (occ > 0)
    above = np.maximum(T - hi, 0) * (occ > 0)
    bad = reg < 0
    out = {"reward": float(np.mean(0.6 * reg - 0.2 * d["energy"] - 0.2 * d["carbon"])),
           "regret": float(reg.mean()), "e+c": float(0.2 * d["energy"].mean() + 0.2 * d["carbon"].mean()),
           "gas_kw": float(d["gas_w"].mean() / 1000),
           "regret_steps": int(bad.sum()),
           "below_Kzone": float(below[bad].sum()), "above_Kzone": float(above[bad].sum()),
           "below_zsteps": int((below[bad] > 0).sum()), "above_zsteps": int((above[bad] > 0).sum())}
    if "fl_flood" in d.files:
        fl = d["fl_flood"] > 0.5
        v = d["fl_valves"][fl] > 0.5
        q_air, cap, q_want = d["fl_q_air"][fl], d["fl_water_cap"][fl], d["fl_q_want"][fl]
        out["flood_steps"] = int(fl.sum())
        out["ii_water_short_share"] = float(np.mean(cap[v] < 0.95 * q_air[v])) if v.any() else 0.0
        out["iii_over_1.2_share"] = float(np.mean(q_air[v] > 1.2 * np.maximum(q_want[v], 1.0))) if v.any() else 0.0
        out["iv_hist_old_minus_actual_kw"] = float(np.mean(q_want.sum(1) - np.minimum(q_air, cap).sum(1)) / 1000)
        out["zone_bound_share"] = float(np.mean(d["fl_p_zone"][fl] > d["fl_p_sum"][fl]))
        out["pressure_mean"] = float(np.mean(d["fl_pressure"][fl]))
    return out


def main():
    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "logs").glob("fl-fairbanks_*-*.npz"))
    for p in paths:
        r = one(p)
        print(p.stem, " ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
