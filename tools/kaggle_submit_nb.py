"""Builds a Kaggle submission notebook (TransferPolicy wrapper) from a flat policy file.

Usage:
  python tools/kaggle_submit_nb.py --policy-file policies/combined_rc.py --class RewardConsistentPolicy \
      --name rc-g05 --kwargs '{"parameters":{"gas_cost_ratio":0.5}}' [--push]
Then, after the kernel run completes:
  kaggle competitions submit neurips-2026-smart-buildings -k shotarotakakura/sb-sub-<name> -v <N> -f submission.parquet -m "<msg>"
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "shotarotakakura"

HEADER = '''import sys
from pathlib import Path
candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'), Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((p for p in candidates if (p / 'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach the Smart Buildings competition data')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT / 'kaggle_evaluation'))
'''

FOOTER = '''from kaggle_evaluation import smart_buildings_inference_server

POLICY_KWARGS = __KWARGS__


class SubmissionPolicy(__CLASS__, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec=None):
        __CLASS__.__init__(self, building_meta_data, action_spec, **POLICY_KWARGS)


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT))
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-file", type=Path, required=True)
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kwargs", default="{}")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    kwargs = json.loads(a.kwargs)
    cells = [HEADER, a.policy_file.read_text(encoding="utf-8"),
             FOOTER.replace("__CLASS__", a.cls).replace("__KWARGS__", repr(kwargs))]
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c}
                    for c in cells],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    slug = f"sb-sub-{a.name}".lower().replace("_", "-")
    kdir = ROOT / "kaggle" / "sub" / a.name
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [],
            "competition_sources": ["neurips-2026-smart-buildings"], "kernel_sources": [], "model_sources": []}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(kdir)
    if a.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], check=True)


if __name__ == "__main__":
    main()
