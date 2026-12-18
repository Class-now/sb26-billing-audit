"""Final-paper figures and Table 2 (rejected interventions), 2026-11-27.

Fig. 1 (fig_release_return.pdf): original simulator, fairbanks_1, first week. Distribution of the return-water
temperature on release steps with flow, hs340 vs flood (logs/hws2k-*.npz written by tools/measure_hws.py;
columns as in tools/compare_hws.py: 2 return K, 4 flow, 6 gas W, 9 charge flag). Shows the billing loophole:
flood lifts the return above the 310 K setpoint so release-step gas drops from 79 to 2.3 kW.
Fig. 2 (fig_stress_heatmap.pdf): stress set (6 unseen buildings x 5 harsh weathers), relative difference
srr-s255 vs deepfine in % (negative = srr-s255 better), from results/kaggle-v2/stress-*/eval_results.json.
Table 2 (tab_rejected.tex): interventions on the fixed simulator that failed, one-week rewards copied from
paper/notes-1a-heatsplit-2026-11-19.md (1-B) and the 30-scenario standby-band runs (results/kaggle-v2).

usage: python tools/paper_figures.py [out_dir]   (default paper/figures; table goes to paper/tables)
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get('SB_DATA') or ROOT)  # checkout holding the git-ignored results/ and logs/
NEW = DATA / 'results/kaggle-v2'
out = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != '--table-only' else ROOT / 'paper/figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})


def discharge_summary(path):
    with np.load(path) as d:
        r = d['rows']
        steps = len(d['regret'])
    # Older logs sampled both reward requests per step. Only collapse verified
    # pairs: identical readings at consecutive real steps must remain separate.
    if len(r) == 2 * steps and np.array_equal(r[::2], r[1::2], equal_nan=True):
        r = r[::2]
    if len(r) != steps or steps != 2016:
        raise ValueError(f'{path}: expected one sample per step for one week')
    rel = r[:, 9] <= 0.5
    act = rel & (r[:, 4] > 1e-6)
    return dict(steps=steps, discharge_steps=int(rel.sum()),
                return_K=r[act, 2].tolist(), mean_gas_kW=float(r[rel, 6].mean() / 1e3))


def release_stats(name):
    path = DATA / 'logs' / f'hws2k-{name}.npz'
    if path.exists():
        data = discharge_summary(path)
    else:
        data = json.loads((DATA / 'results/discharge.json').read_text())[name]
    temps = np.asarray(data['return_K'])
    if not (0 < len(temps) <= data['discharge_steps'] <= data['steps'] == 2016):
        raise ValueError(f'{name}: inconsistent discharge counts')
    print(f"{name}: {len(temps)} with flow / {data['discharge_steps']} discharge / {data['steps']} steps")
    return temps, data['mean_gas_kW']


def fig1():
    a, ga = release_stats('WideHotStorageReservePolicy')
    b, gb = release_stats('FloodReleaseHotStoragePolicy')
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    bins = np.arange(min(a.min(), b.min()) // 2 * 2, max(a.max(), b.max()) + 2, 2)
    ax.hist(a, bins=bins, alpha=0.6, label=f'hs340 (median {np.median(a):.0f} K, gas {ga:.1f} kW)')
    ax.hist(b, bins=bins, alpha=0.6, label=f'flood (median {np.median(b):.0f} K, gas {gb:.1f} kW)')
    ax.axvline(310, color='k', ls='--', lw=0.8)
    ax.text(309, ax.get_ylim()[1] * 0.63, 'setpoint 310 K', ha='right', fontsize=7)
    ax.set_xlabel('Return-water temperature on discharge steps (K)')
    ax.set_ylabel('Steps')
    ax.legend(fontsize=6, loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'fig_release_return.pdf', metadata={'CreationDate': None})
    fig.savefig(out / 'fig_release_return.png', dpi=200)
    return np.median(a), ga, np.median(b), gb


def load(run):
    r = json.load(open(NEW / run / 'eval_results.json'))
    return {x['key']: abs(x['mean_reward']) for x in r if 'mean_reward' in x}


def fig2():
    a, b = load('stress-srr-s255'), load('stress-deepfine')
    keys = sorted(set(a) & set(b))
    assert len(keys) == 30, len(keys)
    blds = sorted({k.split('/')[0] for k in keys})
    wx = sorted({k.split('/')[1] for k in keys})
    pretty = {'stress_fairbanks_m8_1': 'Fairbanks −8 K', 'stress_minneapolis_2': 'Minn. Feb.',
              'stress_minneapolis_6': 'Minn. Aug.', 'stress_phoenix_p4_5': 'Phoenix +4 K',
              'stress_singapore_p2_3': 'Singapore +2 K'}
    m = np.array([[(a[f'{bl}/{w}'] / b[f'{bl}/{w}'] - 1) * 100 for w in wx] for bl in blds])
    lim = max(1.0, np.abs(m).max())
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    im = ax.imshow(m, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, f'{v:+.2f}' if abs(v) < 1 else f'{v:+.1f}', ha='center', va='center', fontsize=5.6,
                    color='w' if abs(v) > lim * 0.6 else 'k')
    ax.set_xticks(range(len(wx)), [pretty.get(w, w) for w in wx], rotation=30, ha='right', fontsize=6)
    ax.set_yticks(range(len(blds)), [bl.replace('stress_', '').upper() for bl in blds], fontsize=6)
    fig.colorbar(im, ax=ax, label='srr-s255 vs deepfine (%)', shrink=0.9)
    fig.tight_layout()
    fig.savefig(out / 'fig_stress_heatmap.pdf', metadata={'CreationDate': None})
    fig.savefig(out / 'fig_stress_heatmap.png', dpi=200)
    return m


def table3():
    s255 = load('pg-srr-s255')
    band = {}
    for run in ('pg-srr-s245', 'pg-srr-s250'):
        p = NEW / run / 'eval_results.json'
        if p.exists():
            x = load(run)
            band[run] = sum(x.values()) / len(x)
    base = sum(s255.values()) / len(s255)
    srr = {}  # the unchanged base (standby 274-307 K) and the upper-bound-only ablation
    for run, label in (('pg-srr', 'srr base, standby 274--307 K'), ('pg-srr-x315', 'srr, standby 274--315 K')):
        p = NEW / run / 'eval_results.json'
        if p.exists():
            x = load(run)
            assert len(x) == 30, (run, len(x))
            srr[label] = sum(x.values()) / len(x)
    rows = [  # (intervention, fairbanks_1, fairbanks_8, denver_2, atlanta_2, verdict) one week, hs340 base
        ('hs340 (base)', -0.040183, -0.014425, -0.003137, -0.000789, ''),
        ('Static pressure 200 Pa while heating', -0.042135, -0.014636, -0.003190, -0.000789, 'regret $\\times$3.8'),
        ('Same, only if no damper exceeds 1', -0.040183, -0.014425, -0.003137, -0.000789, 'never triggers'),
        ('Pre-conditioning 1.0$\\to$0.5 h', -0.040299, -0.014590, -0.003188, -0.000788, 'gas $-0.5$\\%, regret $+$40--90\\%'),
        ('Pre-conditioning 1.0$\\to$0.25 h', -0.040504, -0.014768, -0.003299, -0.000802, 'worse'),
    ]
    L = [r'\begin{table}[t]', r'\centering',
         r'\caption{Interventions on the corrected simulator. Both panels report mean $|$reward$|$ (lower is better). Top, one week in four scenarios with hs340 as the base. Bottom, standby bands over all 30 development scenarios of 30 days each.}',
         r'\label{tab:rejected}', r'\small', r'\resizebox{\linewidth}{!}{\begin{tabular}{lrrrrl}', r'\toprule',
         r'Intervention & Fairbanks 1 & Fairbanks 8 & Denver 2 & Atlanta 2 & Note \\', r'\midrule']
    for n, *v, note in rows:
        L.append(f'{n} & ' + ' & '.join(f'{abs(x):.5f}' for x in v) + f' & {note} \\\\')
    L.append(r'\midrule')
    for label, v in srr.items():
        L.append(f'{label} & \\multicolumn{{4}}{{c}}{{{v:.5f}}} & {(v / base - 1) * 100:+.2f}\\% vs final \\\\')
    L.append(f'srr-s255, standby 255--315 K (final) & \\multicolumn{{4}}{{c}}{{{base:.5f}}} & \\\\')
    for run, v in band.items():
        L.append(f'Standby {run[-3:]}--315 K & \\multicolumn{{4}}{{c}}{{{v:.5f}}} & identical to final \\\\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    p = ROOT / 'paper/tables/tab_rejected.tex'
    p.write_text('\n'.join(L), encoding='utf-8')
    return p.read_text(encoding='utf-8')


if __name__ == '__main__':
    if '--table-only' not in sys.argv:
        print('fig1 hs340 median %.1f K gas %.1f kW | flood median %.1f K gas %.1f kW' % fig1())
        print('fig2 diff %% min %.1f max %.1f' % (lambda m: (m.min(), m.max()))(fig2()))
    print(table3())
