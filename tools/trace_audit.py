"""Reduce standby_trace.py runs to per-scenario diagnostics, without simulator inputs."""
import json
from pathlib import Path
import sys
import numpy as np
from standby_summary import summarise


def reduce_traces(root):
    rows = []
    for variant in ("tank", "full"):
        for f in sorted((root / "B").glob(f"{variant}-*.npz")):
            _, policy, key = f.stem.split("-", 2)
            with np.load(f) as z:
                assert len(z["regret"]) == len(z["gas_w"]) == 8640
                a, b, c = z["weights"]
                score = (-a*z["regret"] + b*z["energy"] + c*z["carbon"]).mean()
                rows.append(dict(model=variant, policy=policy, key=key.replace("__", "/"),
                                 score=float(score), gas_kw=float(z["gas_w"].mean()/1000)))
    standby = []
    for f in sorted((root / "A").glob("*-b*-*.npz")):
        dataset, building, policy = f.stem.split("-")
        d = summarise(f, 36)
        assert d["steps"] == (8640 if dataset == "hold" else 2016)
        standby.append(dict(dataset=dataset, building=building, policy=policy,
                            zone_min_c=(d["zmin"]-273.15).round(5).tolist(),
                            **{k: float(d[k]) for k in ("total", "comfort", "energy", "carbon",
                               "gas", "coil", "gas_empty", "gas_startup", "gas_occ", "t_occ_min")}))
    return dict(tank=rows, standby=standby)


def check(data):
    def results(name):
        return {r["key"].rstrip("/"): -r["mean_reward"] for r in json.loads(
            Path("results/kaggle-v2", name, "eval_results.json").read_text())}
    scores = {}
    for p in ("bank15", "hs340"):
        full = results("pg-"+p)
        scores[p] = {r["key"]:r["score"] for r in data["tank"] if r["model"]=="tank" and r["policy"]==p}
        assert scores[p].keys() == full.keys() and len(full)==30
        print(p, "tank-only", np.mean(list(scores[p].values())), "both", np.mean(list(full.values())))
        for r in data["tank"]:
            if r["model"]=="full" and r["policy"]==p:
                print("full replay", r["key"], r["score"], full[r["key"]])
    print("tank-only wins", sum(v<scores["hs340"][k] for k,v in scores["bank15"].items()))
    for dataset in ("hold", "stress"):
        for policy in ("srr", "s255"):
            rows = [r for r in data["standby"] if r["dataset"]==dataset and r["policy"]==policy]
            assert len({r["building"] for r in rows}) == len(rows) == 6
            t = np.concatenate([r["zone_min_c"] for r in rows])
            print(dataset, policy, len(t), (t<0).sum(), np.percentile(t,[0,5,50]), min(r["t_occ_min"] for r in rows)-273.15)
            print({k:round(np.mean([r[k] for r in rows]),8) for k in ("total","comfort","energy","carbon","gas","coil","gas_startup","gas_empty","gas_occ")})
            if dataset == "hold":
                ref = results("holdout-srr" + ("-s255" if policy=="s255" else ""))
                print("max |replay - competition notebook|",max(abs(r["total"]-ref["holdout_"+r["building"]+"/holdout_fairbanks_m4_2"]) for r in rows))


def heat_table(data):
    rows = [r for r in data["standby"] if r["dataset"] == "hold"]
    table = [r"\begin{table}[h]", r"\centering",
             r"\caption{Hold-out Fairbanks, six 30-day replays per policy. Power contributions in kW use the whole episode as denominator. Differences are computed before rounding.}",
             r"\label{tab:heat}", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
             r"Quantity & srr & srr-s255 & Change \\", r"\midrule"]
    for key, label in (("gas","Boiler gas"), ("gas_empty","\\quad Vacant outside start-up"),
                       ("gas_startup","\\quad Start-up"), ("gas_occ","\\quad Occupied"),
                       ("coil","Heat supplied by reheat coils")):
        a, b = [np.mean([r[key] for r in rows if r["policy"] == p]) for p in ("srr","s255")]
        table.append(f"{label} & {a:.2f} & {b:.2f} & " + f"{b-a:+.2f}" + r" \\")
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    Path("paper/tables/tab_heat.tex").write_text("\n".join(table)+"\n")


if __name__ == "__main__":
    output = Path("results/trace_summary.json")
    if len(sys.argv)>1:
        output.write_text(json.dumps(reduce_traces(Path(sys.argv[1])), indent=2, allow_nan=False)+"\n")
    data = json.loads(output.read_text())
    check(data)
    heat_table(data)
