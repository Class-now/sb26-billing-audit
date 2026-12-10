"""Split energy/carbon/gas by true occupancy (occupancy==0) and show zone temps in empty periods."""
import sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/kaggle/deepfine-trace')
print(f"{'scenario':38s} {'emptyE%':>7s} {'emptyC%':>7s} {'emptyGas%':>9s} {'Tmin_empty':>10s} {'Tmean_empty':>11s} {'out_mean':>8s} {'occ_frac':>8s}")
for f in sorted(d.glob('trace_*.npz')):
    z = np.load(f, allow_pickle=True)
    occ = z['occupancy']
    empty = occ <= 0
    e, c = z['energy'], z['carbon']
    dev = z['device_w']
    gas = dev[1::2, 3] if len(dev) == 2 * len(occ) else dev[:len(occ), 3]
    print(f"{f.stem[6:]:38s} {e[empty].sum()/max(e.sum(),1e-12)*100:7.1f} {c[empty].sum()/max(c.sum(),1e-12)*100:7.1f}"
          f" {gas[empty].sum()/max(gas.sum(),1e-12)*100:9.1f} {np.min(z['zone_min'][empty]) - 273.15 if empty.any() else np.nan:10.1f}"
          f" {np.mean(z['zone_mean'][empty]) - 273.15 if empty.any() else np.nan:11.1f} {np.mean(z['outside']) - 273.15:8.1f} {np.mean(~empty):8.2f}")
