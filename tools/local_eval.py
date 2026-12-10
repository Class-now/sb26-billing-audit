"""Local counterpart of tools/kaggle_eval.py: run a flat policy file on training scenarios.

Note: the local starter kit includes upstream PR #1 (tracker RNG fix), so absolute scores differ
from Kaggle (pid_water 0.05496 locally vs 0.05414 on Kaggle). Compare policies run with this script
against each other, not against Kaggle numbers.

Usage:
  .venv/Scripts/python tools/local_eval.py --policy-file policies/combined_rc.py --class RewardConsistentPolicy \
      --name rc-g05 --kwargs '{"parameters":{"gas_cost_ratio":0.5}}' --workers 4 [--scenarios b/w ...]
Output: results/local/<name>/eval_results.json (rewritten after every scenario)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG: dict = {}


def _init(cfg):
    CFG.update(cfg)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if os.name == "nt":
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def run_one(key):
    import numpy as np
    from smart_buildings import evaluate as ev
    spec = importlib.util.spec_from_file_location("mypolicy", CFG["policy_file"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, CFG["cls"])
    t0 = time.time()
    try:
        input_dir = Path("smart_buildings/training_scenarios") / key
        env = ev.load_hybrid_environment(input_dir / "config.gin")
        tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, input_dir)
        policy = cls(meta, env.action_spec(), **CFG["kwargs"])
        summ = ev.run_policy(env, tracker, policy, CFG["steps"])
        rc = tracker.reward_components
        out = {"key": key, "mean_reward": summ["mean_reward"], "num_steps": summ["num_steps"],
               "sec_per_step": summ["seconds_per_step"], "wall": time.time() - t0}
        for f in ["normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission"]:
            out["mean_" + f] = float(np.mean([r.get(f, 0.0) for r in rc])) if rc else None
        out["weights"] = [float(tracker.productivity_weight), float(tracker.energy_weight),
                          float(tracker.carbon_weight)]
        return out
    except Exception:
        return {"key": key, "error": traceback.format_exc(), "wall": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-file", type=Path, required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--scenarios", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kwargs", default="{}")
    a = ap.parse_args()
    cfg = {"policy_file": str(a.policy_file.resolve()), "cls": a.cls, "kwargs": json.loads(a.kwargs),
           "steps": a.steps}
    scen = a.scenarios
    if not scen:
        base = ROOT / "smart_buildings" / "training_scenarios"
        scen = sorted(f"{b.name}/{w.name}" for b in base.iterdir() if b.is_dir()
                      for w in b.iterdir() if w.is_dir())
    out_dir = ROOT / "results" / "local" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    res_file = out_dir / "eval_results.json"
    if res_file.exists():  # resume: keep finished scenarios, rerun the rest
        results = [r for r in json.loads(res_file.read_text(encoding="utf-8")) if "mean_reward" in r]
        done = {r["key"] for r in results}
        scen = [s for s in scen if s not in done]
    print(len(scen), "scenarios to run,", len(results), "already done", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for r in pool.imap_unordered(run_one, scen):
            results.append(r)
            print(json.dumps(r)[:300], flush=True)
            (out_dir / "eval_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    ok = [r for r in results if "mean_reward" in r]
    if ok:
        print("SCORE", sum(abs(r["mean_reward"]) for r in ok) / len(ok), "n", len(ok), flush=True)


if __name__ == "__main__":
    main()
