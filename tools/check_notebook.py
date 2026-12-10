"""Checks the flattened notebook policy gives the same actions as the baseline.

Stubs kaggle_evaluation.smart_buildings_inference_server, runs one scenario for
--steps steps with the shipped PIDWaterResetPolicy driving the env, and asserts
the notebook's TransferPolicy returns identical actions on every observation.
"""
import argparse
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

server = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")


class Policy:
    def __init__(self, building_meta_data, action_spec):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec


server.Policy = Policy
pkg = types.ModuleType("kaggle_evaluation")
pkg.smart_buildings_inference_server = server
sys.modules["kaggle_evaluation"] = pkg
sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = server

from smart_buildings import evaluate as ev  # noqa: E402
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", default="building_train_1")
    ap.add_argument("--weather", default="atlanta_2")
    ap.add_argument("--steps", type=int, default=288)
    args = ap.parse_args()

    ns: dict = {}
    src = (ROOT / "kaggle" / "pid-water-submission" / "policy_flat.py").read_text(encoding="utf-8")
    exec(compile(src, "policy_flat.py", "exec"), ns)

    cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / args.building / args.weather
    env = ev.load_hybrid_environment(cfg_dir / "config.gin")
    meta = ev.create_building_meta_data(env, cfg_dir)
    spec = env.action_spec()
    ref = PIDWaterResetPolicy(meta, spec)
    cand = ns["TransferPolicy"](meta, spec)

    out = env.reset()
    obs = out[0] if isinstance(out, tuple) else out
    for step in range(args.steps):
        obs = np.asarray(obs)
        a, b = ref.get_action(obs), cand.get_action(obs)
        for k in ("continuous_action", "discrete_action"):
            if not np.array_equal(np.asarray(a[k]), b[k]):
                raise SystemExit(f"step {step}: {k} differs")
        obs = env.step(ev.validate_action(a, spec))[0]
    print(f"OK: {args.steps} steps identical on {args.building}/{args.weather}")


if __name__ == "__main__":
    main()
