"""Read-only: per-zone occupancy pattern from a measure_flood.py log (zones: steps x zones x (T, low, high, occ))."""
import sys
import numpy as np

for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    z = d["zones"][::2]  # reward info is read twice per step
    occ = z[:, :, 3]
    T, lo, hi = z[:, :, 0], z[:, :, 1], z[:, :, 2]
    n, nz = occ.shape
    bld = occ.sum(axis=1) > 0.01
    print(path, "steps", n, "zones", nz, "building occupied share %.2f" % bld.mean())
    frac = (occ[bld] > 0.01).mean(axis=0)
    print("  per-zone share of building-occupied steps with someone in: ", np.round(np.sort(frac), 2).tolist())
    print("  zones never occupied:", int((occ.max(axis=0) <= 0.01).sum()),
          " mean occupied-zone share while building occupied: %.2f" % (occ[bld] > 0.01).mean())
    print("  setpoint bands seen (low, high) while building occupied:",
          sorted({(round(float(a), 1), round(float(b), 1)) for a, b in zip(lo[bld].ravel()[::97], hi[bld].ravel()[::97])})[:6])
    emp = bld[:, None] & (occ <= 0.01)
    print("  empty zones in occupied hours: median (high - T) %.2f K, share within 0.5 K of high %.2f" % (
        np.median((hi - T)[emp]), ((hi - T)[emp] < 0.5).mean()))
    # how stable is a zone's emptiness: P(empty at t+12 | empty at t) during occupied hours
    e = (occ <= 0.01)
    a = e[:-12][bld[:-12] & bld[12:]]
    b = e[12:][bld[:-12] & bld[12:]]
    print("  P(empty 1h later | empty now) %.2f   P(empty) %.2f" % ((a & b).sum() / max(1, a.sum()), a.mean()))
    day = np.arange(n) // 288
    perday = np.array([(occ[(day == k)] > 0.01).any(axis=0) for k in range(day.max() + 1)])
    print("  zones occupied at all, per day:", perday.sum(axis=1).tolist())
