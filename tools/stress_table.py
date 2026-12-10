"""2-C stress set (6 new buildings x 5 harsh weathers): compare runs per scenario, building, weather.
usage: python tools/stress_table.py results/kaggle-v2 stress-srr-s255 stress-deepfine
"""
import json, sys
from collections import defaultdict
from pathlib import Path

W = (0.6, 0.2, 0.2)
root, runs = Path(sys.argv[1]), sys.argv[2:]
data = {}
for r in runs:
    d = json.load(open(root / r / 'eval_results.json'))
    data[r] = {x['key']: x for x in d if 'mean_reward' in x}
keys = sorted(set.intersection(*(set(v) for v in data.values())))


def agg(r, sel):
    xs = [data[r][k] for k in keys if sel(k)]
    n = len(xs)
    return (n, sum(abs(x['mean_reward']) for x in xs) / n,
            sum(abs(x['mean_normalized_productivity_regret']) * W[0] for x in xs) / n,
            sum(x['mean_normalized_energy_cost'] * W[1] for x in xs) / n,
            sum(x['mean_normalized_carbon_emission'] * W[2] for x in xs) / n)


print(f"## all ({len(keys)} common scenarios)")
print(f"{'run':18s} {'n':>3s} {'score':>8s} {'comfort':>8s} {'energy':>8s} {'carbon':>8s}")
for r in runs:
    n, s, c, e, cb = agg(r, lambda k: True)
    print(f"{r:18s} {n:3d} {s:8.5f} {c:8.5f} {e:8.5f} {cb:8.5f}")
for label, part in (('building', lambda k: k.split('/')[0]), ('weather', lambda k: k.split('/')[1])):
    groups = sorted({part(k) for k in keys})
    print(f"\n## by {label} (score; comfort in brackets)")
    print(f"{'group':28s} " + " ".join(f"{r:>24s}" for r in runs))
    for g in groups:
        cells = []
        for r in runs:
            n, s, c, e, cb = agg(r, lambda k, g=g: part(k) == g)
            cells.append(f"{s:.5f} [{c:.5f}]".rjust(24))
        print(f"{g:28s} " + " ".join(cells))
base = runs[0]
print(f"\n## worst 8 scenarios by |reward| of {base}, with comfort share")
rows = sorted(keys, key=lambda k: -abs(data[base][k]['mean_reward']))[:8]
for k in rows:
    cells = []
    for r in runs:
        x = data[r][k]
        cr = abs(x['mean_normalized_productivity_regret']) * W[0]
        cells.append(f"{abs(x['mean_reward']):.5f} ({cr / abs(x['mean_reward']) * 100:4.1f}%c)".rjust(24))
    print(f"{k:40s} " + " ".join(cells))
