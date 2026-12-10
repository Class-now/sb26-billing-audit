"""Compare two measure_hws.py logs (release/charge split, return-water invariant). 2026-11-18 pg-flood."""
import sys
import numpy as np

for path in sys.argv[1:]:
    d = np.load(path)
    r = d["rows"]
    ch = r[:, 9] > 0.5
    rel = ~ch
    active = rel & (r[:, 4] > 1e-6)
    print(path)
    print("  steps %d charge %d release %d (flow>0 %d)" % (len(r), ch.sum(), rel.sum(), active.sum()))
    print("  mean gas kW all %.1f  charge %.1f  release %.1f" % (r[:, 6].mean() / 1e3, r[ch, 6].mean() / 1e3, r[rel, 6].mean() / 1e3))
    if active.any():
        ret = r[active, 2]
        print("  release w/ flow: return K p5 %.1f med %.1f  share>=310 %.2f  share gas<=1kW %.2f" % (
            np.percentile(ret, 5), np.median(ret), (ret >= 309.9).mean(), (r[active, 6] <= 1000).mean()))
    print("  pump kW %.2f  tank K mean %.1f  regret %.5f energy %.5f carbon %.5f" % (
        r[:, 7].mean() / 1e3, r[:, 1].mean(), d["regret"].mean(), d["energy"].mean(), d["carbon"].mean()))
