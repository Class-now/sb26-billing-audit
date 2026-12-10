"""Packs the 2-C stress set (tools/gen_stress_set.py) as a private Kaggle dataset shotarotakakura/sb-stress-set.
Layout mirrors smart_buildings/ so the eval runner can merge it over the competition copy:
  training_scenarios/stress_b*/<weather>/..., weather/csv/stress_*.csv + minneapolis.csv, sbstress.marker
Usage: .venv/Scripts/python tools/pack_stress_set.py [--push]   (first push creates, later pushes add a version)
"""
import json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SB = ROOT / 'smart_buildings'
OUT = ROOT / 'kaggle' / 'datasets' / 'sb-stress-set'
if OUT.exists():
    shutil.rmtree(OUT)
(OUT / 'training_scenarios').mkdir(parents=True)
(OUT / 'weather' / 'csv').mkdir(parents=True)
for b in sorted((SB / 'training_scenarios').glob('stress_b*')):
    shutil.copytree(b, OUT / 'training_scenarios' / b.name, ignore=shutil.ignore_patterns('__pycache__'))
# the generator on Windows writes backslash paths into config.gin ("training_scenarios\\stress_b1/...\floor_plan.npy",
# where "\f" is even read as a form feed): rewrite the file paths with forward slashes
import re
for g in (OUT / 'training_scenarios').glob('*/*/config.gin'):
    t = g.read_text(encoding='utf-8')
    t = re.sub(r'(_filepath\s*=\s*")([^"]*)(")', lambda m: m.group(1) + m.group(2).replace('\\\\', '/').replace('\\', '/') + m.group(3), t)
    t = re.sub(r"(weather_csv_path\s*=\s*')([^']*)(')", lambda m: m.group(1) + m.group(2).replace('\\\\', '/').replace('\\', '/') + m.group(3), t)
    assert '\\' not in ''.join(re.findall(r'_filepath\s*=\s*"[^"]*"', t)), g
    g.write_text(t, encoding='utf-8', newline='\n')
for c in list((SB / 'weather' / 'csv').glob('stress_*.csv')) + [SB / 'weather' / 'csv' / 'minneapolis.csv']:
    shutil.copy2(c, OUT / 'weather' / 'csv' / c.name)
(OUT / 'sbstress.marker').write_text('2-C stress set\n')
meta = {'title': 'sb-stress-set', 'id': 'shotarotakakura/sb-stress-set', 'licenses': [{'name': 'CC-BY-NC-SA-4.0'}]}
(OUT / 'dataset-metadata.json').write_text(json.dumps(meta, indent=1))
n = len(list((OUT / 'training_scenarios').glob('*/*')))
print(OUT, n, 'scenarios')
if '--push' in sys.argv:
    r = subprocess.run(['kaggle', 'datasets', 'create', '-p', str(OUT), '-r', 'zip', '-q'])
    if r.returncode:
        subprocess.run(['kaggle', 'datasets', 'version', '-p', str(OUT.resolve()), '-r', 'zip', '-m', 'update', '-q'], check=True)
