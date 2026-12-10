"""Read-only: charge/release rhythm of a band week (logs/fl-*.npz). Gas is logged twice per step; use every 2nd."""
import sys
import numpy as np

for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    n = len(d["fl_flood"])
    g = d["gas_w"] / 1000.0
    g = g.reshape(n, 2)[:, 0] if len(g) == 2 * n else g[:n]
    flood = d["fl_flood"] > 0.5
    tank = d["fl_tank"]
    occ = d["fl_occ"] > 0.01
    burn = g > 5.0
    # runs of consecutive burning steps while occupied, and the flood-run lengths between them
    def runs(mask):
        out, c = [], 0
        for v in mask:
            if v:
                c += 1
            elif c:
                out.append(c); c = 0
        if c:
            out.append(c)
        return np.asarray(out)
    rb = runs(burn & occ)
    rf = runs(flood & occ)
    print(path)
    print("  occupied: burning-run lengths count %s" % dict(zip(*np.unique(rb, return_counts=True))))
    print("  occupied: flood-run lengths   count %s" % dict(zip(*np.unique(rf, return_counts=True))))
    t = tank[flood]
    dt = np.diff(tank)
    ok = ~np.isnan(dt)
    print("  tank on flood steps: min %.2f p10 %.2f median %.2f max %.2f ; step-to-step change between consecutive flood steps: %s" % (
        np.nanmin(t), np.nanpercentile(t, 10), np.nanmedian(t), np.nanmax(t),
        dict(zip(*np.unique(np.round(dt[ok], 2), return_counts=True)))))
    # first flood-step tank after a burning step, last before
    first, last = [], []
    for i in range(1, n - 1):
        if flood[i] and not flood[i - 1] and burn[i - 1]:
            first.append(tank[i])
        if flood[i] and not flood[i + 1] and burn[i + 1]:
            last.append(tank[i])
    for nm, a in (("first flood tank after a burn step", first), ("last flood tank before a burn step", last)):
        a = np.round(np.asarray(a), 2)
        print("  %s: %s" % (nm, dict(zip(*np.unique(a, return_counts=True)))))
    # one occupied stretch, raw
    i0 = int(np.argmax(occ & flood))
    seg = slice(i0, i0 + 24)
    print("  sample from step %d: flood %s" % (i0, "".join("F" if f else ("B" if b else ".") for f, b in zip(flood[seg], burn[seg]))))
    print("    tank", np.round(tank[seg], 2).tolist())
    print("    gas ", np.round(g[seg], 0).tolist())
    # burning steps: gas when occupied by run position
    m1 = burn & occ
    print("  occupied burning steps: share of occ steps %.3f, mean gas %.0f kW; if all runs were length 1: share %.3f" % (
        m1.sum() / occ.sum(), g[m1].mean(), len(rb) / occ.sum()))
