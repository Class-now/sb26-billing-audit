"""Read-only: how the gas of a flood2 week splits by step type (uses logs/fl-*.npz from measure_flood.py)."""
import sys
import numpy as np

for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    print(path, {k: getattr(d[k], "shape", None) for k in d.files})
    gas = d["gas_w"] / 1000.0
    z = d["zones"]
    occ = z[:, :, 3].sum(axis=1) > 0.01
    n = len(gas)
    print("  steps %d  gas mean %.1f kW  occupied share %.2f" % (n, gas.mean(), occ.mean()))
    for name, m in (("occupied", occ), ("empty", ~occ)):
        g = gas[m]
        if len(g) == 0:
            continue
        hi = g > 5.0
        print("  %-8s steps %.2f  gas mean %.1f  share of gas %.2f | steps with gas>5kW %.2f mean %.1f" % (
            name, m.mean(), g.mean(), g.sum() / gas.sum(), hi.mean(), g[hi].mean() if hi.any() else 0))
    hi = gas > 5.0
    # run lengths of consecutive gas>5kW steps
    runs = []
    c = 0
    for h in hi:
        if h:
            c += 1
        elif c:
            runs.append(c)
            c = 0
    if c:
        runs.append(c)
    runs = np.asarray(runs)
    if len(runs):
        print("  gas>5kW runs: n %d  len p10/50/90/max %s  share of steps in runs>=8: %.2f" % (
            len(runs), np.percentile(runs, [10, 50, 90, 100]).tolist(), runs[runs >= 8].sum() / n))
    q = np.percentile(gas[hi], [10, 25, 50, 75, 90]) if hi.any() else []
    print("  gas on burning steps p10..p90:", np.round(q, 1).tolist())
    # by hour of week (288 steps/day)
    day = np.arange(n) % 288
    for a, b in ((0, 72), (72, 108), (108, 216), (216, 288)):
        m = (day >= a) & (day < b)
        print("  step-of-day %3d-%3d: gas mean %.1f  burning share %.2f" % (a, b, gas[m].mean(), hi[m].mean()))
