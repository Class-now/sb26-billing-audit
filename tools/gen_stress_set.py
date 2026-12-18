"""Policy 11-20 2-C: a stress set for the hidden test — 6 new buildings x 5 harsh weathers = 30 scenarios.

Buildings: each training building with its original seed + 100 + i (i = 0,...,5) and its floor plan / AHU / material numbers moved
by a fixed +-12% pattern (so the floor plan, zones and AHU grouping differ from training).
Weathers: minneapolis_2, minneapolis_6 (station not in training), fairbanks_1 -8 K, phoenix_5 +4 K,
singapore_3 +2 K (shifted copies of the shipped CSVs, dew point moved with the air).
Cross product: every building sees all 5 weathers (6 x 5 = 30).
Writes smart_buildings/buildings/stress_*.yaml, smart_buildings/weather/stress_*.yaml + csv/stress_*.csv
and runs the shipped generator into smart_buildings/training_scenarios/stress_b*/.
Usage: .venv/Scripts/python tools/gen_stress_set.py [--only-configs]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SB = ROOT / 'smart_buildings'
TRAIN = ['building_train_1', 'building_train_2', 'building_train_4', 'building_train_5',
         'building_train_7', 'building_train_8']
PATTERN = [1.12, 0.88, 1.06, 0.94, 1.12, 0.88, 1.0, 1.06, 0.94]
WEATHERS = [  # name, base preset, csv, shift K
    ('stress_minneapolis_2', 'minneapolis_2', None, 0.0),
    ('stress_minneapolis_6', 'minneapolis_6', None, 0.0),
    ('stress_fairbanks_m8_1', 'fairbanks_1', 'fairbanks', -8.0),
    ('stress_phoenix_p4_5', 'phoenix_5', 'phoenix', 4.0),
    ('stress_singapore_p2_3', 'singapore_3', 'singapore', 2.0),
]


def scale(v, k):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    out = v * k
    return int(round(out)) if isinstance(v, int) else out


def make_building(i: int, name: str) -> str:
    b = yaml.safe_load((SB / 'buildings' / f'{name}.yaml').read_text())
    new = f'stress_b{i + 1}'
    b['name'] = new
    b['seed'] = int(b.get('seed', 0)) + 100 + i
    n = 0
    fp = b.get('floor_plan', {})
    for key in ('width', 'height', 'min_room_size', 'max_room_size'):
        if key in fp:
            fp[key] = scale(fp[key], PATTERN[(i + n) % len(PATTERN)]); n += 1
    if fp.get('min_room_size', 0) > fp.get('max_room_size', 1e9):
        fp['min_room_size'], fp['max_room_size'] = fp['max_room_size'], fp['min_room_size']
    if 'num_floors' in fp and i % 2 == 0:
        fp['num_floors'] = max(1, fp['num_floors'] + (1 if i % 4 == 0 else -1))
    for key, v in list(b.get('materials', {}).items()):
        b['materials'][key] = scale(v, PATTERN[(i + n) % len(PATTERN)]); n += 1
    (SB / 'buildings' / f'{new}.yaml').write_text(yaml.safe_dump(b, sort_keys=False))
    return new


def make_weather(name, base, csv, shift):
    w = yaml.safe_load((SB / 'weather' / f'{base}.yaml').read_text())
    w['name'] = name
    if csv:
        df = pd.read_csv(SB / 'weather' / 'csv' / f'{csv}.csv', index_col=0)
        df['TempC'] = df['TempC'] + shift
        df['DewPointC'] = df['DewPointC'] + shift
        df['TempF'] = df['TempC'] * 9 / 5 + 32
        out = f'stress_{csv}_{"m" if shift < 0 else "p"}{abs(int(shift))}'
        df.to_csv(SB / 'weather' / 'csv' / f'{out}.csv')
        w['weather_csv'] = f'csv/{out}.csv'
    (SB / 'weather' / f'{name}.yaml').write_text(yaml.safe_dump(w, sort_keys=False))
    return name


def main():
    blds = [make_building(i, n) for i, n in enumerate(TRAIN)]
    wths = [make_weather(*w) for w in WEATHERS]
    print('buildings', blds); print('weathers', wths)
    if '--only-configs' in sys.argv:
        return
    # a seed can give a tiny zone that the generator rejects ("change the seed"): bump it and retry
    for b in blds:
        p = SB / 'buildings' / f'{b}.yaml'
        for _ in range(60):
            cmd = [sys.executable, '-m', 'smart_buildings.run_scenario_generator',
                   '--buildings', b, '--weathers', *wths]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode == 0:
                print(b, 'ok seed', yaml.safe_load(p.read_text())['seed']); break
            y = yaml.safe_load(p.read_text()); y['seed'] += 1
            p.write_text(yaml.safe_dump(y, sort_keys=False))
            print(b, 'retry with seed', y['seed'], '|', r.stderr.strip().splitlines()[-1][:160])
        else:
            raise SystemExit(f'{b}: no seed worked')


if __name__ == '__main__':
    main()

