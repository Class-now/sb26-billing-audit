"""Builds the Kaggle submission notebook from the starter-kit baselines.

Inlines baselines/pid.py and baselines/pid_plus.py so the notebook needs nothing
beyond kaggle_evaluation, then wraps PIDWaterResetPolicy in the TransferPolicy
class the Kaggle gateway expects (same shape as ayushrai1114/transferpolicy-notebook).

    python tools/build_notebook.py   # writes kaggle/pid-water-submission/
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "smart_buildings" / "baselines"
OUT = ROOT / "kaggle" / "pid-water-submission"

HEADER = '''"""pid_water baseline from the starter kit, submitted as TransferPolicy."""

import sys
sys.path.append('/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation')

from kaggle_evaluation import smart_buildings_inference_server

COMPETITION_DATA_FOLDER = '/kaggle/input/competitions/neurips-2026-smart-buildings/'
'''

WRAPPER = '''
class TransferPolicy(smart_buildings_inference_server.Policy):
    """Delegates to PIDWaterResetPolicy and clips into the action space bounds."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.inner = PIDWaterResetPolicy(building_meta_data, action_spec)
        c, d = action_spec['continuous_action'], action_spec['discrete_action']
        self.c_low, self.c_high = c.low, c.high
        self.d_low, self.d_high = d.low, d.high

    def get_action(self, obs):
        a = self.inner.get_action(obs)
        return {
            'continuous_action': np.clip(a['continuous_action'], self.c_low, self.c_high).astype(np.float32),
            'discrete_action': np.clip(a['discrete_action'], self.d_low, self.d_high).astype(np.int32),
        }
'''

RUN = '''
smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
'''


def policy_source() -> str:
    pid = (BASE / "pid.py").read_text(encoding="utf-8")
    plus = (BASE / "pid_plus.py").read_text(encoding="utf-8")
    plus = plus.replace("from smart_buildings.baselines.pid import PIDPolicy\n", "")
    return pid + "\n\n" + plus


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [HEADER, policy_source(), WRAPPER, RUN]
    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": src.strip("\n").splitlines(keepends=True)}
            for src in cells
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    (OUT / "pid-water-submission.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    # Same source as one script, used by tools/check_notebook.py.
    (OUT / "policy_flat.py").write_text("\n\n".join(cells[:3]), encoding="utf-8")
    meta = {
        "id": "shotarotakakura/smart-buildings-pid-water",
        "title": "smart-buildings-pid-water",
        "code_file": "pid-water-submission.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["neurips-2026-smart-buildings"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
