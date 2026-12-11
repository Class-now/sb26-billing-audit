"""Final-paper tables (LaTeX, booktabs) from the Kaggle 30-scenario results.

Table 1 (tab_v2_audit.tex): each policy on the original and the fixed (v2) simulator, overall
score, new/old ratio per climate, and confirmed Round 2 public scores when available.
Table 2 (tab_stress.tex): stress set (6 unseen buildings x 5 harsh weathers, 1 week each),
srr-s255 score per cell and its relative difference to deepfine, plus hs340 by weather, the range
of the per-building differences and sign tests over cells and over buildings.
Table 4 (tab_holdout.tex): hold-out set (tools/gen_holdout_set.py, 6 new buildings x 5 weathers, 30 days),
built after every selection and scored once per policy.

usage: python tools/paper_tables.py [out_dir]   (default paper/tables)
Set SB_DATA to the checkout that holds the git-ignored results/ when running from a worktree.
Numbers are recomputed from results/kaggle*/<run>/eval_results.json (same aggregation as
tools/v2_table.py and tools/stress_table.py: mean |reward| over scenarios).
"""
import json
import os
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get('SB_DATA') or ROOT)
OLD, NEW = DATA / 'results/kaggle', DATA / 'results/kaggle-v2'
CL = ['atlanta', 'denver', 'fairbanks', 'phoenix', 'singapore']
POLICIES = [  # (run dir, label in the paper; same names as the text)
    ('pg-bank15', 'bank15 (tank)'),
    ('pg-band348', 'band348 (tank)'),
    ('pg-hs340', 'hs340 (tank)'),
    ('pg-srr', 'srr (tank-free base)'),
    ('pg-srr-s255', 'srr-s255 (tank-free, ours)'),
    ('deepfine', 'deepfine (tank-free)'),
    ('pidwater', 'pid\\_water (starter)'),
]
# Kaggle Round 2 submissions 59306068 and 59336988, verified 2026-12-05 JST.
ROUND_TWO_PUBLIC = {'pg-srr-s255': 0.00970, 'pg-hs340': 0.01000}


def load(root, run):
    r = json.load(open(root / run / 'eval_results.json'))
    return {x['key']: abs(x['mean_reward']) for x in r if 'mean_reward' in x}


def climate(key):
    return key.split('/')[1].rsplit('_', 1)[0]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sign_p(k, n):
    """Two-sided exact sign test: k successes out of n non-tied pairs."""
    m = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m, n + 1)) / 2 ** n)


def fmt_p(p):
    if p < 1e-3:
        e = f'{p:.1e}'.split('e')
        return f'{e[0]}\\times10^{{{int(e[1])}}}'
    return f'{p:.3f}'


def paired_stats(a, b):
    """srr vs reference over common keys: cells better, buildings better, per-building range."""
    keys = sorted(set(a) & set(b))
    d = {k: a[k] / b[k] - 1 for k in keys}
    cb, cw = sum(v < 0 for v in d.values()), sum(v > 0 for v in d.values())
    blds = sorted({k.split('/')[0] for k in keys})
    bd = {bl: mean(a[k] for k in keys if k.startswith(bl + '/')) / mean(b[k] for k in keys if k.startswith(bl + '/')) - 1
          for bl in blds}
    bb, bw = sum(v < 0 for v in bd.values()), sum(v > 0 for v in bd.values())
    return dict(n=len(keys), cb=cb, cw=cw, cp=sign_p(cb, cb + cw), nb=len(blds), bb=bb, bw=bw,
                bp=sign_p(bb, bb + bw), bmin=min(bd.values()) * 100, bmax=max(bd.values()) * 100,
                all=(mean(a[k] for k in keys) / mean(b[k] for k in keys) - 1) * 100)


def table1():
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Mean $|$reward$|$ over the 30 development scenarios on the original and fixed simulator, with new/old ratios by climate (same policies, same scenarios). The tank-billing gains disappear mainly in Fairbanks. srr is our final controller before the standby change (Section~\ref{sec:final}). Round~2 public scores refer to completed Kaggle resubmissions after the leaderboard reset; a dash indicates no confirmed score. Lower is better.}',
        r'\label{tab:v2-audit}',
        r'\small',
        r'\resizebox{\linewidth}{!}{\begin{tabular}{lrrr' + 'r' * len(CL) + 'r}',
        r'\toprule',
        r' & \multicolumn{3}{c}{Local score} & \multicolumn{' + str(len(CL)) + r'}{c}{New/old ratio by climate} & Kaggle \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-' + str(4 + len(CL)) + '}',
        r'Policy & Old & New & Ratio & ' + ' & '.join(c.capitalize() for c in CL) + r' & Round 2 \\',
        r'\midrule',
    ]
    for run, label in POLICIES:
        o, n = load(OLD, run), load(NEW, run)
        keys = sorted(set(o) & set(n))
        assert len(keys) == 30, (run, len(keys))
        so, sn = mean(o[k] for k in keys), mean(n[k] for k in keys)
        ratios = []
        for c in CL:
            kc = [k for k in keys if climate(k) == c]
            ratios.append(mean(n[k] for k in kc) / mean(o[k] for k in kc))
        cells = ' & '.join(f'{r:.2f}' for r in ratios)
        public_score = ROUND_TWO_PUBLIC.get(run)
        public_cell = f'{public_score:.5f}' if public_score is not None else r'\textemdash'
        lines.append(f'{label} & {so:.5f} & {sn:.5f} & {sn / so:.2f} & {cells} & {public_cell} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    return '\n'.join(lines)


def pct(d):
    return '$\\pm$0' if abs(d) < 0.5 else f'{d:+.0f}'


def table2():
    a, b = load(NEW, 'stress-srr-s255'), load(NEW, 'stress-deepfine')
    h = load(NEW, 'stress-hs340') if (NEW / 'stress-hs340' / 'eval_results.json').exists() else None
    keys = sorted(set(a) & set(b))
    assert len(keys) == 30, len(keys)
    if h is not None:
        assert set(h) >= set(keys), len(h)
    blds = sorted({k.split('/')[0] for k in keys})
    wx = sorted({k.split('/')[1] for k in keys})
    pretty = {  # tools/gen_stress_set.py: weather of the named scenario, m8 = shifted 8 K colder, p4/p2 = 4/2 K hotter
        'stress_fairbanks_m8_1': r'Fairbanks $-8$\,K',
        'stress_minneapolis_2': 'Minneapolis 2',
        'stress_minneapolis_6': 'Minneapolis 6',
        'stress_phoenix_p4_5': r'Phoenix $+4$\,K',
        'stress_singapore_p2_3': r'Singapore $+2$\,K',
    }
    wname = {w: pretty.get(w, w.replace('stress_', '').replace('_', ' ')) for w in wx}
    s = paired_stats(a, b)
    cap = (r'\caption{Stress (selection) set: 6 unseen buildings (dimensions and materials perturbed by up to $\pm$12\%, new seeds) $\times$ 5 harsh one-week weathers. '
           r'Each cell: srr-s255 mean $|$reward$|$ and, in brackets, its relative difference to deepfine (negative = srr-s255 better). '
           f'srr-s255 is better in {s["cb"]} of {s["n"]} cells (two-sided sign test $p={fmt_p(s["cp"])}$, treating cells as independent) '
           f'and in {s["bb"]} of {s["nb"]} buildings ($p={fmt_p(s["bp"])}$, the smallest value six buildings allow); the per-building difference ranges from ${s["bmax"]:.1f}$\\% to ${s["bmin"]:.1f}$\\%. '
           r'The B3--Singapore score is 0.14\% higher before rounding.')
    if h is not None:
        sh = paired_stats(a, h)
        cap += (f' The bottom row scores hs340 on the same cells (difference to deepfine); against hs340, srr-s255 is better in {sh["cb"]} cells, worse in {sh["cw"]} and identical in {sh["n"] - sh["cb"] - sh["cw"]} '
                f'(sign test $p={fmt_p(sh["cp"])}$), better in {sh["bb"]} of {sh["nb"]} buildings and ${sh["all"]:+.1f}$\\% overall.')
    cap += r' This set chose the second submission (Section~\ref{sec:final}); Table~\ref{tab:holdout} is the untouched test.}'
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        cap,
        r'\label{tab:stress}',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\resizebox{\linewidth}{!}{\begin{tabular}{l' + 'r' * (len(wx) + 1) + '}',
        r'\toprule',
        r'Building & ' + ' & '.join(wname[w] for w in wx) + r' & All \\',
        r'\midrule',
    ]

    def cell(sel, x=a):
        ks = [k for k in keys if sel(k)]
        sa, sb = mean(x[k] for k in ks), mean(b[k] for k in ks)
        return f'{sa:.4f} (' + pct((sa / sb - 1) * 100) + '\\%)'

    for bl in blds:
        cells = [cell(lambda k, bl=bl, w=w: k == f'{bl}/{w}') for w in wx]
        cells.append(cell(lambda k, bl=bl: k.startswith(bl + '/')))
        lines.append(bl.replace('stress_', '').upper() + ' & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    cells = [cell(lambda k, w=w: k.endswith('/' + w)) for w in wx] + [cell(lambda k: True)]
    lines.append('All, srr-s255 & ' + ' & '.join(cells) + r' \\')
    if h is not None:
        cells = [cell(lambda k, w=w: k.endswith('/' + w), h) for w in wx] + [cell(lambda k: True, h)]
        lines.append('All, hs340 & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    return '\n'.join(lines)


HOLDOUT = [('holdout-srr-s255', 'srr-s255 (ours)'), ('holdout-srr', 'srr (base)'),
           ('holdout-hs340', 'hs340'), ('holdout-deepfine', 'deepfine')]


def table4():
    runs = {r: load(NEW, r) for r, _ in HOLDOUT if (NEW / r / 'eval_results.json').exists()}
    if 'holdout-srr-s255' not in runs or 'holdout-deepfine' not in runs:
        return None
    keys = sorted(set.intersection(*(set(v) for v in runs.values())))
    assert len(keys) == 30, len(keys)
    wx = sorted({k.split('/')[1] for k in keys})
    pretty = {  # tools/gen_holdout_set.py
        'holdout_atlanta_p3_5': r'Atlanta $+3$\,K', 'holdout_denver_m5_3': r'Denver $-5$\,K',
        'holdout_fairbanks_m4_2': r'Fairbanks $-4$\,K', 'holdout_minneapolis_8': 'Minneapolis Oct.',
        'holdout_singapore_p1_6': r'Singapore $+1$\,K',
    }
    ref = runs['holdout-deepfine']
    s = paired_stats(runs['holdout-srr-s255'], ref)
    cap = (r'\caption{Hold-out set, built after every selection and scored once per policy: 6 new buildings (seeds 300--305, a different $\pm$10\% perturbation) $\times$ 5 weathers not used for training or stress testing, full 30-day episodes. '
           r'Mean $|$reward$|$ by weather and overall (lower is better); brackets: relative difference to deepfine. '
           f'srr-s255 is better than deepfine in {s["cb"]} of {s["n"]} scenarios ($p={fmt_p(s["cp"])}$) and in {s["bb"]} of {s["nb"]} buildings ($p={fmt_p(s["bp"])}$); per-building differences range from ${s["bmax"]:.1f}$\\% to ${s["bmin"]:.1f}$\\%.')
    if 'holdout-hs340' in runs:
        sh = paired_stats(runs['holdout-srr-s255'], runs['holdout-hs340'])
        cap += (f' Against hs340, srr-s255 is better in {sh["cb"]} scenarios, worse in {sh["cw"]} and identical in {sh["n"] - sh["cb"] - sh["cw"]} '
                f'(sign test $p={fmt_p(sh["cp"])}$), better in {sh["bb"]} of {sh["nb"]} buildings and ${sh["all"]:+.1f}$\\% overall.')
    cap += '}'
    lines = [r'\begin{table}[t]', r'\centering', cap, r'\label{tab:holdout}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\resizebox{\linewidth}{!}{\begin{tabular}{l' + 'r' * (len(wx) + 1) + '}', r'\toprule',
             r'Policy & ' + ' & '.join(pretty.get(w, w) for w in wx) + r' & All \\', r'\midrule']
    for run, label in HOLDOUT:
        if run not in runs:
            continue
        x = runs[run]
        cells = []
        for sel in [lambda k, w=w: k.split('/')[1] == w for w in wx] + [lambda k: True]:
            ks = [k for k in keys if sel(k)]
            sa, sb = mean(x[k] for k in ks), mean(ref[k] for k in ks)
            cells.append(f'{sa:.5f}' + ('' if run == 'holdout-deepfine' else ' (' + pct((sa / sb - 1) * 100) + '\\%)'))
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
    return '\n'.join(lines)


out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'paper/tables'
out.mkdir(parents=True, exist_ok=True)
(out / 'tab_v2_audit.tex').write_text(table1(), encoding='utf-8')
(out / 'tab_stress.tex').write_text(table2(), encoding='utf-8')
t4 = table4()
if t4:
    (out / 'tab_holdout.tex').write_text(t4, encoding='utf-8')
for f in ('tab_v2_audit.tex', 'tab_stress.tex', 'tab_holdout.tex'):
    if (out / f).exists():
        print((out / f).read_text(encoding='utf-8'))
