"""Hold-out set (2026-12-10), built after every selection decision was final and scored once.

The stress set (tools/gen_stress_set.py) was used to choose the second final submission, so it is a
selection set. This script makes a disjoint set that no policy choice has seen:
  buildings: each training building with seed 300+i and a different +-10% pattern (floors changed on the
             odd buildings, the stress set changed the even ones),
  weathers:  dates and shifts used neither in training nor in the stress set,
  episodes:  the full 30 days (the stress set used one week).
Writes smart_buildings/buildings/holdout_*.yaml, smart_buildings/weather/holdout_*.yaml + csv/holdout_*.csv,
runs the shipped generator into smart_buildings/training_scenarios/holdout_b*/, and with --pack [--push]
packs them as the private Kaggle dataset shotarotakakura/sb-holdout-set (same layout as sb-stress-set).
Set SB_ROOT to run against another checkout (the one with .venv and the competition data).
Usage: .venv/Scripts/python tools/gen_holdout_set.py [--only-configs] [--pack] [--push]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(os.environ.get('SB_ROOT') or Path(__file__).resolve().parent.parent)
SB = ROOT / 'smart_buildings'
TRAIN = ['building_train_1', 'building_train_2', 'building_train_4', 'building_train_5',
         'building_train_7', 'building_train_8']
SEED0 = 300
PATTERN = [0.92, 1.08, 0.96, 1.04, 0.90, 1.10, 1.0, 0.95, 1.05]
WEATHERS = [  # name, base preset, csv, shift K
    ('holdout_minneapolis_8', 'minneapolis_8', None, 0.0),
    ('holdout_fairbanks_m4_2', 'fairbanks_2', 'fairbanks', -4.0),
    ('holdout_denver_m5_3', 'denver_3', 'denver', -5.0),
    ('holdout_atlanta_p3_5', 'atlanta_5', 'atlanta', 3.0),
    ('holdout_singapore_p1_6', 'singapore_6', 'singapore', 1.0),
]


def scale(v, k):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    out = v * k
    return int(round(out)) if isinstance(v, int) else out


def make_building(i: int, name: str) -> str:
    b = yaml.safe_load((SB / 'buildings' / f'{name}.yaml').read_text())
    new = f'holdout_b{i + 1}'
    b['name'] = new
    b['seed'] = SEED0 + i
    n = 0
    fp = b.get('floor_plan', {})
    for key in ('width', 'height', 'min_room_size', 'max_room_size'):
        if key in fp:
            fp[key] = scale(fp[key], PATTERN[(i + n) % len(PATTERN)]); n += 1
    if fp.get('min_room_size', 0) > fp.get('max_room_size', 1e9):
        fp['min_room_size'], fp['max_room_size'] = fp['max_room_size'], fp['min_room_size']
    if 'num_floors' in fp and i % 2 == 1:
        fp['num_floors'] = max(1, fp['num_floors'] + (1 if i % 4 == 1 else -1))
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
        out = f'holdout_{csv}_{"m" if shift < 0 else "p"}{abs(int(shift))}'
        df.to_csv(SB / 'weather' / 'csv' / f'{out}.csv')
        w['weather_csv'] = f'csv/{out}.csv'
    (SB / 'weather' / f'{name}.yaml').write_text(yaml.safe_dump(w, sort_keys=False))
    return name


def generate(blds, wths):
    # a seed can give a tiny zone that the generator rejects ("change the seed"): bump it and retry
    for b in blds:
        p = SB / 'buildings' / f'{b}.yaml'
        for _ in range(60):
            cmd = [sys.executable, '-m', 'smart_buildings.run_scenario_generator',
                   '--buildings', b, '--weathers', *wths]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode == 0:
                print(b, 'ok seed', yaml.safe_load(p.read_text())['seed'], flush=True); break
            y = yaml.safe_load(p.read_text()); y['seed'] += 1
            p.write_text(yaml.safe_dump(y, sort_keys=False))
            print(b, 'retry with seed', y['seed'], '|', (r.stderr.strip().splitlines() or [''])[-1][:160], flush=True)
        else:
            raise SystemExit(f'{b}: no seed worked')


def pack(push: bool):
    out = ROOT / 'kaggle' / 'datasets' / 'sb-holdout-set'
    if out.exists():
        shutil.rmtree(out)
    (out / 'training_scenarios').mkdir(parents=True)
    (out / 'weather' / 'csv').mkdir(parents=True)
    for b in sorted((SB / 'training_scenarios').glob('holdout_b*')):
        shutil.copytree(b, out / 'training_scenarios' / b.name, ignore=shutil.ignore_patterns('__pycache__'))
    for g in (out / 'training_scenarios').glob('*/*/config.gin'):  # Windows backslash paths -> forward slashes
        t = g.read_text(encoding='utf-8')
        t = re.sub(r'(_filepath\s*=\s*")([^"]*)(")', lambda m: m.group(1) + m.group(2).replace('\\\\', '/').replace('\\', '/') + m.group(3), t)
        t = re.sub(r"(weather_csv_path\s*=\s*')([^']*)(')", lambda m: m.group(1) + m.group(2).replace('\\\\', '/').replace('\\', '/') + m.group(3), t)
        assert '\\' not in ''.join(re.findall(r'_filepath\s*=\s*"[^"]*"', t)), g
        g.write_text(t, encoding='utf-8', newline='\n')
    for c in list((SB / 'weather' / 'csv').glob('holdout_*.csv')) + [SB / 'weather' / 'csv' / 'minneapolis.csv']:
        shutil.copy2(c, out / 'weather' / 'csv' / c.name)
    (out / 'sbstress.marker').write_text('hold-out set 2026-12-10\n')
    meta = {'title': 'sb-holdout-set', 'id': 'shotarotakakura/sb-holdout-set', 'licenses': [{'name': 'CC-BY-NC-SA-4.0'}]}
    (out / 'dataset-metadata.json').write_text(json.dumps(meta, indent=1))
    print(out, len(list((out / 'training_scenarios').glob('*/*'))), 'scenarios')
    if push:
        r = subprocess.run(['kaggle', 'datasets', 'create', '-p', str(out), '-r', 'zip', '-q'])
        if r.returncode:
            subprocess.run(['kaggle', 'datasets', 'version', '-p', str(out.resolve()), '-r', 'zip', '-m', 'update', '-q'], check=True)


def main():
    if '--pack' not in sys.argv or '--regen' in sys.argv or not list((SB / 'training_scenarios').glob('holdout_b*')):
        blds = [make_building(i, n) for i, n in enumerate(TRAIN)]
        wths = [make_weather(*w) for w in WEATHERS]
        print('buildings', blds); print('weathers', wths)
        if '--only-configs' in sys.argv:
            return
        generate(blds, wths)
    if '--pack' in sys.argv:
        pack('--push' in sys.argv)


if __name__ == '__main__':
    main()
