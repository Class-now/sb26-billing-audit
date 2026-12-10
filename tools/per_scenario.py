"""Per-scenario weighted components for runs in results/kaggle/<run>/eval_results.json."""
import json, sys
from pathlib import Path
runs = sys.argv[1:]
data = {}
for run in runs:
    r = json.load(open(Path('results/kaggle') / run / 'eval_results.json'))
    data[run] = {x['key'].split('/')[1]: x for x in r if 'mean_reward' in x}
keys = sorted(data[runs[-1]], key=lambda k: -abs(data[runs[-1]][k]['mean_reward']))
print(f"{'scenario':14s} " + " ".join(f"{run[-8:]:>30s}" for run in runs))
tot = 0.0
for k in keys:
    row = []
    for run in runs:
        x = data[run].get(k)
        if x is None:
            row.append(' ' * 30)
            continue
        row.append("%8.5f (%7.5f %7.5f %7.5f)" % (abs(x['mean_reward']),
                   abs(x['mean_normalized_productivity_regret']) * 0.6,
                   x['mean_normalized_energy_cost'] * 0.2,
                   x['mean_normalized_carbon_emission'] * 0.2))
    print(f"{k:14s} " + " ".join(row))
