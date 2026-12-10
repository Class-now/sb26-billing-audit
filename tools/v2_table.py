"""v2 (new simulator) vs old Kaggle 30-scenario results: score, components, per-climate, ratio new/old.
usage: python tools/v2_table.py <old_root> <new_root> run[=oldname] ...
"""
import json, sys
from collections import defaultdict
from pathlib import Path

W = (0.6, 0.2, 0.2)
CL = ['atlanta', 'denver', 'fairbanks', 'phoenix', 'singapore']


def load(root, run):
    p = Path(root) / run / 'eval_results.json'
    if not p.exists():
        return None
    r = json.load(open(p))
    ok = [x for x in r if 'mean_reward' in x]
    n = len(ok)
    d = dict(n=n, err=len(r) - n)
    d['score'] = sum(abs(x['mean_reward']) for x in ok) / n
    d['comfort'] = sum(abs(x['mean_normalized_productivity_regret']) * W[0] for x in ok) / n
    d['energy'] = sum(x['mean_normalized_energy_cost'] * W[1] for x in ok) / n
    d['carbon'] = sum(x['mean_normalized_carbon_emission'] * W[2] for x in ok) / n
    clim = defaultdict(list)
    for x in ok:
        clim[x['key'].split('/')[1].rsplit('_', 1)[0]].append(abs(x['mean_reward']))
    d['clim_mean'] = {k: sum(v) / len(v) for k, v in clim.items()}
    d['clim_share'] = {k: sum(v) / (d['score'] * n) for k, v in clim.items()}
    return d


old_root, new_root = sys.argv[1], sys.argv[2]
hdr = f"{'run':12s} {'n':>3s} {'score':>8s} {'comfort':>8s} {'energy':>8s} {'carbon':>8s} | " + " ".join(f"{c:>9s}" for c in CL)
print('## new simulator (v2)')
print(hdr)
rows = []
for spec in sys.argv[3:]:
    run, _, oldname = spec.partition('=')
    oldname = oldname or run
    nw = load(new_root, run)
    od = load(old_root, oldname)
    rows.append((run, nw, od))
    cs = " ".join(f"{nw['clim_mean'].get(c, float('nan')):9.5f}" for c in CL)
    print(f"{run:12s} {nw['n']:3d} {nw['score']:8.5f} {nw['comfort']:8.5f} {nw['energy']:8.5f} {nw['carbon']:8.5f} | {cs}" + (f" ERR{nw['err']}" if nw['err'] else ''))
print('\n## share of total |reward| by climate (v2)')
print(f"{'run':12s} " + " ".join(f"{c:>9s}" for c in CL))
for run, nw, od in rows:
    print(f"{run:12s} " + " ".join(f"{nw['clim_share'].get(c, 0)*100:8.1f}%" for c in CL))
print('\n## old simulator, same policy')
print(hdr)
for run, nw, od in rows:
    if od is None:
        print(f"{run:12s} (no old result)")
        continue
    cs = " ".join(f"{od['clim_mean'].get(c, float('nan')):9.5f}" for c in CL)
    print(f"{run:12s} {od['n']:3d} {od['score']:8.5f} {od['comfort']:8.5f} {od['energy']:8.5f} {od['carbon']:8.5f} | {cs}")
print('\n## ratio new/old by climate')
for run, nw, od in rows:
    if od is None:
        continue
    print(f"{run:12s} score x{nw['score']/od['score']:.2f} | " + " ".join(f"{nw['clim_mean'][c]/od['clim_mean'][c]:8.2f}x" for c in CL if c in od['clim_mean']))
