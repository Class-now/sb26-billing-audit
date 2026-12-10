import sys, time, importlib.util
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from smart_buildings import evaluate as ev
spec = importlib.util.spec_from_file_location('mp', sys.argv[1]); mp = importlib.util.module_from_spec(spec); spec.loader.exec_module(mp)
cls = getattr(mp, sys.argv[2]); steps = int(sys.argv[3]); key = sys.argv[4]
d = Path('smart_buildings/training_scenarios')/key
env = ev.load_hybrid_environment(d/'config.gin')
tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path=None; env._occupancy_normalization_constant=125.0
meta = ev.create_building_meta_data(env, d)
p = cls(meta, env.action_spec())
t0=time.time(); s = ev.run_policy(env, tr, p, steps)
print(s, time.time()-t0)
