"""Read-only: flood3 measurement table (policy note 2026-11-18 18:40, 1-A) from logs/fl-<scenario>-<run>.npz.

Usage: python -I tools/flood3_table.py fairbanks_1 fairbanks_8 denver_2
Prints per scenario and run: reward parts (regret, 0.2E+0.2C as in the earlier notes), gas, pump, charge-step share,
mean gas on charge steps, occupied below-low zone-K, and time-of-day gas on charge steps (for 1-B).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ["flood2", "band", "band349", "band347", "band346", "bandbank", "flood3", "flood3g03"]

for sc in sys.argv[1:]:
    print("==", sc)
    for run in RUNS:
        p = ROOT / "logs" / f"fl-{sc}-{run}.npz"
        if not p.exists():
            print("  %-9s missing" % run)
            continue
        d = np.load(p, allow_pickle=True)
        gas = d["gas_w"] / 1000.0
        reg, en, co = (float(np.mean(d[k])) for k in ("regret", "energy", "carbon"))
        z = d["zones"]
        occ = z[:, :, 3] > 0.01
        below = np.where(occ, np.maximum(z[:, :, 1] - z[:, :, 0], 0.0), 0.0).sum()
        pump = float(np.mean(d["pump_w"])) / 1000 if "pump_w" in d.files else float("nan")
        reward = float("nan")
        out = p.with_name(p.stem + ".out.log")
        if out.exists():
            try:
                reward = json.loads(out.read_text(encoding="utf-8").strip().splitlines()[-1])["mean_reward"]
            except Exception:
                pass
        print("  %-9s reward %.5f regret %.5f EC %.5f gas %.1f kW pump %.2f kW belowK %.0f" % (
            run, reward, reg, 0.2 * en + 0.2 * co, gas.mean(), pump, below))
        if "fl_charge" in d.files:
            ch = np.nan_to_num(d["fl_charge"]) > 0.5
            n = len(ch)
            # gas_w has 2 entries per policy step (identical pairs); align with the per-step charge mark.
            g = gas.reshape(n, 2)[:, 0] if len(gas) == 2 * n else gas[:n]
            if ch.any():
                print("            charge steps %.3f  gas on charge %.1f kW (others %.1f)  share of gas %.2f" % (
                    ch.mean(), g[ch].mean(), g[~ch].mean(), g[ch].sum() / max(g.sum(), 1e-9)))
                day = np.arange(n) % 288
                parts = []
                for a, b in ((0, 72), (72, 108), (108, 144), (144, 216), (216, 288)):
                    m = ch & (day >= a) & (day < b)
                    parts.append("%02d-%02dh %.2f" % (a // 12, b // 12, g[m].sum() / max(g[ch].sum(), 1e-9)))
                print("            charge gas by time:", "  ".join(parts))
