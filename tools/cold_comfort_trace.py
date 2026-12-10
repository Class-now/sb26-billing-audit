"""最終選択の 2 本目（方針 11-21 08:50 の 2）: stress の fairbanks −8 K で、快適の罰が外気温のどこから出始めるかを trace から読む。
usage: python tools/cold_comfort_trace.py results/kaggle-v2/stress-srr-s255 [--keys]
外気温の帯（2 K 刻み）ごとに、ステップ数・快適の罰の合計に占める割合・1 ステップあたりの快適の罰を出す。
"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
files = sorted(root.glob('trace_*fairbanks*.npz'))
if '--keys' in sys.argv:
    z = np.load(files[0], allow_pickle=True)
    for k in z.files:
        a = z[k]
        print(k, a.shape, a.dtype, a.ravel()[:5])
    sys.exit()


def pick(z, *names):
    for n in names:
        for k in z.files:
            if k.lower() == n:
                return z[k]
    for n in names:
        for k in z.files:
            if n in k.lower():
                return z[k]
    raise KeyError(f'{names} not in {z.files}')


rows = []
for f in files:
    z = np.load(f, allow_pickle=True)
    t = pick(z, 'outside_temp', 'outdoor_temp', 'ambient', 'oat', 'outside')
    c = pick(z, 'regret')
    if t.ndim > 1:
        t = t.reshape(len(t), -1)[:, 0]
    if c.ndim > 1:
        c = c.reshape(len(c), -1).sum(1)
    n = min(len(t), len(c))
    rows.append((f.stem, np.asarray(t[:n], float), np.abs(np.asarray(c[:n], float))))

T = np.concatenate([r[1] for r in rows])
C = np.concatenate([r[2] for r in rows])
if np.nanmedian(T) > 150:
    T = T - 273.15
print(f'{len(rows)} traces, {len(T)} steps, outside {np.nanmin(T):.1f}..{np.nanmax(T):.1f} C, comfort total {C.sum():.4g}')
edges = np.arange(np.floor(np.nanmin(T) / 2) * 2, np.nanmax(T) + 2, 2)
print(f"{'band C':>12} {'steps':>7} {'share%':>7} {'cum%':>6} {'per-step':>10}")
cum = 0.0
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (T >= lo) & (T < hi)
    if not m.any():
        continue
    s = C[m].sum()
    cum += s
    print(f'{lo:6.0f}..{hi:<5.0f} {m.sum():7d} {100 * s / C.sum():7.1f} {100 * cum / C.sum():6.1f} {s / m.sum():10.3g}')

