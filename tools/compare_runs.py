"""Paired comparison of results/kaggle/<run> against a base run: precise score, per-scenario deltas.

usage: python tools/compare_runs.py <base> <run...> [--root results/kaggle]
"""
import json
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
root = Path("results/kaggle")
if "--root" in sys.argv:
    root = Path(sys.argv[sys.argv.index("--root") + 1])
    args.remove(str(root)) if str(root) in args else None
W = (0.6, 0.2, 0.2)


def load(run):
    r = json.load(open(root / run / "eval_results.json"))
    return {x["key"]: x for x in r if "mean_reward" in x}


def parts(x):
    return (abs(x["mean_reward"]),
            abs(x["mean_normalized_productivity_regret"]) * W[0],
            x["mean_normalized_energy_cost"] * W[1],
            x["mean_normalized_carbon_emission"] * W[2])


base = load(args[0])
bs = sum(parts(v)[0] for v in base.values()) / len(base)
print(f"base {args[0]} n={len(base)} score={bs:.7f}")
for run in args[1:]:
    r = load(run)
    keys = sorted(set(base) & set(r))
    d = [[parts(r[k])[i] - parts(base[k])[i] for i in range(4)] for k in keys]
    n = len(keys)
    mean = [sum(row[i] for row in d) / n for i in range(4)]
    s = sum(parts(r[k])[0] for k in keys) / n
    better = sum(1 for row in d if row[0] < -1e-9)
    worse = sum(1 for row in d if row[0] > 1e-9)
    same = n - better - worse
    worst = max(zip((row[0] for row in d), keys))
    best = min(zip((row[0] for row in d), keys))
    print(f"{run:16s} n={n} score={s:.7f} d={mean[0]:+.2e} ({100*mean[0]/bs:+.3f}%) "
          f"dcomf={mean[1]:+.2e} dener={mean[2]:+.2e} dcarb={mean[3]:+.2e} "
          f"better/same/worse={better}/{same}/{worse} best={best[0]:+.2e} {best[1]} worst={worst[0]:+.2e} {worst[1]}")
