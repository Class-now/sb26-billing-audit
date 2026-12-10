"""Held-out weather scenarios (2026-11-19): the 6 training buildings with minneapolis.csv (not used by any
training scenario), one start date per building spread over the year. Public LB uses unseen weather, and
pg-bank15 scored 0.01059 Public vs 0.00418 local (ratio 2.5, the earlier submissions were 1.38-1.41), so we
need a local check that is not tuned on the 5 training climates.

Writes smart_buildings/heldout_scenarios/<building>/minneapolis_<k>/{config.gin,config.yaml,floor_plan.npy,zone_map.npy}.
Pass to measure_flood.py as --scenario ../heldout_scenarios/<building>/minneapolis_<k>.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "smart_buildings" / "training_scenarios"
OUT = ROOT / "smart_buildings" / "heldout_scenarios"

# building -> (source scenario dir, start timestamp)
PLAN = {
    "building_train_1": ("fairbanks_1", "2023-01-15 06:00"),
    "building_train_2": ("fairbanks_2", "2023-03-19 06:00"),
    "building_train_4": ("denver_2", "2023-05-14 06:00"),
    "building_train_5": ("phoenix_1", "2023-07-23 06:00"),
    "building_train_7": ("atlanta_8", "2023-10-01 06:00"),
    "building_train_8": ("fairbanks_8", "2023-12-03 06:00"),
}


def main():
    for k, (b, (src, start)) in enumerate(PLAN.items(), 1):
        s = TRAIN / b / src
        name = f"minneapolis_{k}"
        d = OUT / b / name
        d.mkdir(parents=True, exist_ok=True)
        for f in ("floor_plan.npy", "zone_map.npy", "config.yaml"):
            shutil.copy2(s / f, d / f)
        gin = (s / "config.gin").read_text(encoding="utf-8")
        old_rel = f"smart_buildings/training_scenarios/{b}/{src}"
        new_rel = f"smart_buildings/heldout_scenarios/{b}/{name}"
        gin = gin.replace(old_rel, new_rel)
        gin = gin.replace(f"{b}/{src}", f"{b}/{name}")
        gin = re.sub(r"weather_csv_path = '[^']*'", "weather_csv_path = 'smart_buildings/weather/csv/minneapolis.csv'", gin)
        gin, n = re.subn(r"^start_timestamp = '[^']*'", f"start_timestamp = '{start}'", gin, flags=re.M)
        assert n == 1, (b, n)
        (d / "config.gin").write_text(gin, encoding="utf-8")
        print(f"{b}/{name} start {start}")


if __name__ == "__main__":
    main()
