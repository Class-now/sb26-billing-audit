"""Summarize results/kaggle/<run>/eval_results.json: score, weighted components, per-climate."""
import json, sys
from collections import defaultdict
from pathlib import Path
runs = sys.argv[1:]
W = (0.6, 0.2, 0.2)
print(f"{'run':32s} {'n':>3s} {'score':>8s} {'comfort':>8s} {'energy':>8s} {'carbon':>8s}  | " + " ".join(f"{c:>9s}" for c in ['atlanta','denver','fairbanks','phoenix','singapore']))
for run in runs:
    r = json.load(open(Path('results/kaggle')/run/'eval_results.json'))
    ok = [x for x in r if 'mean_reward' in x]; err = [x for x in r if 'error' in x]
    n = len(ok)
    s = sum(abs(x['mean_reward']) for x in ok)/n
    c = sum(abs(x['mean_normalized_productivity_regret'])*W[0] for x in ok)/n
    e = sum(x['mean_normalized_energy_cost']*W[1] for x in ok)/n
    co = sum(x['mean_normalized_carbon_emission']*W[2] for x in ok)/n
    clim = defaultdict(list)
    for x in ok: clim[x['key'].split('/')[1].rsplit('_',1)[0]].append(abs(x['mean_reward']))
    cs = " ".join(f"{sum(v)/len(v):9.5f}" for k,v in sorted(clim.items()))
    print(f"{run:32s} {n:3d} {s:8.5f} {c:8.5f} {e:8.5f} {co:8.5f}  | {cs}" + (f"  ERR {len(err)}" if err else ""))
