"""Builds (and optionally pushes) a Kaggle notebook that scores a policy on the 30 training scenarios.

Kaggle CPU sessions are free compute (4 vCPU each), so the slow 30-day simulations run there
instead of on this PC. The notebook copies the competition's smart_buildings package into
/kaggle/working, writes the policy module, and runs one process per scenario (pool of N).
Output: /kaggle/working/eval_results.json with per-scenario mean reward and reward components.

Usage:
  python tools/kaggle_eval.py --policy-file policies/foo.py --class FooPolicy --name foo [--push]
  python tools/kaggle_eval.py ... --steps 2016 --scenarios building_train_1/atlanta_2 ...
Results:
  kaggle kernels output shotarotakakura/sb-eval-<name> -p results/kaggle/<name>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "shotarotakakura"

RUNNER = r'''
import json, os, shutil, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path

SRC = Path('/kaggle/input/competitions/neurips-2026-smart-buildings/smart_buildings')
WORK = Path('/tmp/sbk')
if not (WORK / 'smart_buildings').exists():
    WORK.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC, WORK / 'smart_buildings')
    # extra scenarios from an attached dataset (e.g. sb-stress-set): merge over the competition copy
    for marker in Path('/kaggle/input').rglob('sbstress.marker'):
        shutil.copytree(marker.parent, WORK / 'smart_buildings', dirs_exist_ok=True)
        print('merged extra scenarios from', marker.parent, flush=True)
sys.path.insert(0, str(WORK))
sys.path.insert(0, '/kaggle/working')
os.chdir(WORK)

STEPS = __STEPS__
SCENARIOS = __SCENARIOS__
WORKERS = __WORKERS__
POLICY_CLASS = '__CLASS__'
POLICY_KWARGS = __KWARGS__
TRACE = __TRACE__


def run_one(key):
    import numpy as np
    from smart_buildings import evaluate as ev
    import mypolicy
    cls = getattr(mypolicy, POLICY_CLASS)
    t0 = time.time()
    try:
        input_dir = Path('smart_buildings/training_scenarios') / key
        env = ev.load_hybrid_environment(input_dir / 'config.gin')
        tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, input_dir)
        policy = cls(meta, env.action_spec(), **POLICY_KWARGS)
        dev = []
        if TRACE:
            # Capture the per-device energy rates from the same call the tracker makes
            # (no extra environment queries, so the trajectory is unchanged).
            orig = env.get_reward_info_and_response

            def spy():
                info, resp = orig()
                ah = info.air_handler_reward_infos
                bo = info.boiler_reward_infos
                dev.append((sum(ah[k].blower_electrical_energy_rate for k in ah),
                            sum(abs(ah[k].air_conditioning_electrical_energy_rate) for k in ah),
                            sum(bo[k].pump_electrical_energy_rate for k in bo),
                            sum(bo[k].natural_gas_heating_energy_rate for k in bo)))
                return info, resp
            env.get_reward_info_and_response = spy
        summ = ev.run_policy(env, tracker, policy, STEPS)
        rc = tracker.reward_components
        out = {'key': key, 'mean_reward': summ['mean_reward'], 'num_steps': summ['num_steps'],
               'sec_per_step': summ['seconds_per_step'], 'wall': time.time() - t0}
        for f in ['normalized_productivity_regret', 'normalized_energy_cost', 'normalized_carbon_emission']:
            out['mean_' + f] = float(np.mean([r.get(f, 0.0) for r in rc])) if rc else None
        out['weights'] = [float(tracker.productivity_weight), float(tracker.energy_weight), float(tracker.carbon_weight)]
        if TRACE:
            zt = np.asarray(tracker.zone_temps, dtype=float)
            tag = key.replace('/', '__')
            np.savez_compressed(f'/kaggle/working/trace_{tag}.npz',
                rewards=np.asarray(tracker.rewards, dtype=float),
                occupancy=np.asarray(tracker.occupancy, dtype=float),
                zone_min=zt.min(axis=1), zone_mean=zt.mean(axis=1), zone_max=zt.max(axis=1),
                regret=np.asarray([r.get('normalized_productivity_regret', 0.0) for r in rc]),
                energy=np.asarray([r.get('normalized_energy_cost', 0.0) for r in rc]),
                carbon=np.asarray([r.get('normalized_carbon_emission', 0.0) for r in rc]),
                elec_cost=np.asarray([r.get('electricity_energy_cost', 0.0) for r in rc]),
                gas_cost=np.asarray([r.get('natural_gas_energy_cost', 0.0) for r in rc]),
                device_w=np.asarray(dev, dtype=float),  # blower, AC, pump, gas (W)
                outside=np.asarray([a['outside_air'] for a in tracker.ahu_log], dtype=float),
                ahu_run=np.asarray([a['ahu_run_cmds'] for a in tracker.ahu_log], dtype=float),
                ahu_flow=np.asarray([a['ahu_flow_rates'] for a in tracker.ahu_log], dtype=float),
                ahu_supply=np.asarray([a['ahu_supply_temps'] for a in tracker.ahu_log], dtype=float),
                timestamps=np.asarray([ts.isoformat() for ts in tracker.timestamps]))
        return out
    except Exception:
        return {'key': key, 'error': traceback.format_exc(), 'wall': time.time() - t0}


if __name__ == '__main__':
    scen = SCENARIOS
    if not scen:
        base = Path('smart_buildings/training_scenarios')
        scen = sorted(f'{b.name}/{w.name}' for b in base.iterdir() if b.is_dir() for w in b.iterdir() if w.is_dir())
    print(len(scen), 'scenarios', flush=True)
    results = []
    with Pool(WORKERS) as pool:
        for r in pool.imap_unordered(run_one, scen):
            results.append(r)
            print(json.dumps(r)[:400], flush=True)
            json.dump(results, open('/kaggle/working/eval_results.json', 'w'), indent=1)
    ok = [r for r in results if 'mean_reward' in r]
    if ok:
        print('SCORE', sum(abs(r['mean_reward']) for r in ok) / len(ok), 'n', len(ok), flush=True)
'''


def build(policy_file: Path, cls: str, name: str, steps: int, scenarios: list[str], workers: int,
          kwargs: dict, out_dir: Path, trace: bool = False, datasets: list[str] | None = None) -> Path:
    policy_src = policy_file.read_text(encoding="utf-8")
    runner = (RUNNER.replace("__STEPS__", str(steps))
              .replace("__SCENARIOS__", repr(scenarios))
              .replace("__WORKERS__", str(workers))
              .replace("__CLASS__", cls)
              .replace("__KWARGS__", repr(kwargs))
              .replace("__TRACE__", repr(trace)))
    cells = [
        "%%writefile /kaggle/working/mypolicy.py\n" + policy_src,
        "%%writefile /kaggle/working/runner.py\n" + runner,
        "!cd /kaggle/working && python -u runner.py",
    ]
    nb = {
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": c} for c in cells],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    kdir = out_dir / name
    kdir.mkdir(parents=True, exist_ok=True)
    slug = f"sb-eval-{name}".lower().replace("_", "-")
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": list(datasets or []), "competition_sources": ["neurips-2026-smart-buildings"],
        "kernel_sources": [], "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return kdir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-file", type=Path, required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--scenarios", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kwargs", default="{}", help="JSON kwargs for the policy constructor")
    ap.add_argument("--trace", action="store_true", help="save per-step traces (npz) for every scenario")
    ap.add_argument("--dataset", action="append", default=[], help="attach a Kaggle dataset (user/slug); one with sbstress.marker is merged into smart_buildings/")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    kdir = build(a.policy_file, a.cls, a.name, a.steps, a.scenarios, a.workers, json.loads(a.kwargs),
                 ROOT / "kaggle" / "eval", a.trace, a.dataset)
    print(kdir)
    if a.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], check=True)


if __name__ == "__main__":
    main()
