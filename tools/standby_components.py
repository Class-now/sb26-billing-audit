"""Component decomposition of the standby change (srr -> srr-s255).

Usage: python tools/standby_components.py results/kaggle-v2/<base> results/kaggle-v2/<new>

Prints, per weather and overall, the difference of the 30-scenario mean
|reward| split into comfort (0.6 x regret), energy (0.2 x cost) and carbon
(0.2 x emission), and the share of the total difference by weather.
"""
import json
import sys
from collections import defaultdict


def load(path):
    rows = json.load(open(f"{path}/eval_results.json"))
    out = {}
    for r in rows:
        w = r["weights"]
        out[r["key"]] = {
            "total": abs(r["mean_reward"]),
            "comfort": -w[0] * r["mean_normalized_productivity_regret"],
            "energy": w[1] * r["mean_normalized_energy_cost"],
            "carbon": w[2] * r["mean_normalized_carbon_emission"],
        }
    return out


def weather(key):
    parts = key.strip("/").split("/")
    name = parts[1] if len(parts) > 1 else parts[0]
    for w in ("atlanta", "denver", "fairbanks", "phoenix", "singapore", "minneapolis"):
        if w in name:
            return w
    return name


def main():
    base, new = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(base) & set(new))
    n = len(keys)
    diff = defaultdict(lambda: defaultdict(float))
    for k in keys:
        for c in ("total", "comfort", "energy", "carbon"):
            d = (new[k][c] - base[k][c]) / n
            diff[weather(k)][c] += d
            diff["all"][c] += d
    tot = diff["all"]["total"]
    print(f"n={n}  base={sum(base[k]['total'] for k in keys)/n:.6f}  new={sum(new[k]['total'] for k in keys)/n:.6f}")
    print(f"{'weather':12s} {'d_total':>11s} {'d_comfort':>11s} {'d_energy':>11s} {'d_carbon':>11s} {'share':>7s}")
    for w in sorted(diff, key=lambda x: (x == "all", x)):
        d = diff[w]
        share = d["total"] / tot if tot else 0.0
        print(f"{w:12s} {d['total']:11.2e} {d['comfort']:11.2e} {d['energy']:11.2e} {d['carbon']:11.2e} {share:7.1%}")


if __name__ == "__main__":
    main()
