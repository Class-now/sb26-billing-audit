"""pg-bankiso failure analysis (2026-11-19): on charge steps, zones with valve 0 (isolated) vs the true low.

For each npz: per-step temperature change of isolated zones over the charge step (T[t+1]-T[t], median / 95%),
where the regret comes from (steps after a charge step), and how far below low the zones go.
Usage: python -I tools/iso_drop.py logs/fl-fairbanks_1-bi15g03.npz [...]
"""
import sys

import numpy as np

for path in sys.argv[1:]:
    d = np.load(path)
    z = d["zones"]  # steps x zones x (T, low, high, occ)
    T, lo, occ = z[:, :, 0], z[:, :, 1], z[:, :, 3]
    reg = d["regret"]
    n = min(len(T), len(d["fl_charge"]))
    charge = np.nan_to_num(d["fl_charge"][:n]) > 0.5
    valves = d["fl_valves"][:n]
    # zone records are 2 per step in this logger in some versions; align on the shorter one
    k = len(T) // n if len(T) >= 2 * n else 1
    Ts = T[::k][:n]
    los = lo[::k][:n]
    occs = occ[::k][:n]
    regs = reg[::k][:n] if len(reg) >= n * k else reg[:n]
    iso = charge[:, None] & (valves <= 1e-6)
    dT = np.full_like(Ts, np.nan)
    dT[:-1] = Ts[1:] - Ts[:-1]
    drops = dT[:-1][iso[:-1]]
    print(path)
    print(f"  steps {n} (k={k}) charge {charge.sum()} iso zone-steps {iso.sum()}")
    if drops.size:
        print(f"  dT on iso charge step: median {np.median(drops):+.3f} K, 5% {np.percentile(drops, 5):+.3f} K, min {drops.min():+.3f}")
    below = np.clip(los - Ts, 0, None)
    occd = occs > 0
    print(f"  occupied zone-steps below low: {(below[occd] > 0).mean() * 100:.2f}%  mean K below (when below) "
          f"{below[occd][below[occd] > 0].mean() if (below[occd] > 0).any() else 0:.3f}")
    # regret split: charge steps, 1-6 steps after a charge, other
    after = np.zeros(n, bool)
    for s in np.flatnonzero(charge):
        after[s + 1:s + 7] = True
    after &= ~charge
    tot = regs.sum()
    if tot != 0:
        print(f"  regret share: charge {regs[charge].sum() / tot * 100:.0f}%  1-6 after {regs[after].sum() / tot * 100:.0f}%  "
              f"other {regs[~charge & ~after].sum() / tot * 100:.0f}%")
    # isolated zones: distance above low at the decision step
    gap = (Ts - los)[iso]
    if gap.size:
        print(f"  iso zones T-low at charge step: median {np.median(gap):.2f}  5% {np.percentile(gap, 5):.2f}")
