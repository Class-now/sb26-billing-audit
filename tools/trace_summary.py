"""Summarize --trace npz files: per-device energy share, occupied vs unoccupied, AHU run fraction."""
import sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/kaggle/deepfine-trace')
print(f"{'scenario':38s} {'blower':>7s} {'AC':>7s} {'pump':>7s} {'gas':>7s} | {'E_occ%':>6s} {'C_occ%':>6s} {'ahu_on':>6s} {'regret':>8s} {'energy':>8s} {'carbon':>8s}")
for f in sorted(d.glob('trace_*.npz')):
    z = np.load(f, allow_pickle=True)
    dev = z['device_w']
    tot = dev.sum(axis=0)
    share = tot / max(tot.sum(), 1e-9) * 100
    ts = z['timestamps']
    hours = np.array([int(t[11:13]) for t in ts])
    wd = np.array([np.datetime64(t[:10]).astype('datetime64[D]').item().weekday() for t in ts])
    occ = (wd < 5) & (hours >= 7) & (hours < 19)
    n = min(len(occ), len(z['energy']))
    e = z['energy'][:n]; c = z['carbon'][:n]; o = occ[:n]
    run = z['ahu_run']
    on = float(np.mean(run > 0.5)) * 100 if run.size else float('nan')
    print(f"{f.stem[6:]:38s} " + " ".join(f"{s:7.1f}" for s in share) +
          f" | {e[o].sum()/max(e.sum(),1e-12)*100:6.1f} {c[o].sum()/max(c.sum(),1e-12)*100:6.1f} {on:6.1f}"
          f" {np.mean(np.abs(z['regret'])):8.5f} {np.mean(e):8.5f} {np.mean(c):8.5f}")
print('keys:', list(z.keys()), 'shapes:', {k: z[k].shape for k in z.keys()})
