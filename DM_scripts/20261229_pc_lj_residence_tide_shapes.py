"""
Peak flood / ebb layer pattern (tide shape) by pc_lj residence tercile, 2024.

Terciles: DM_outs/20261229_pc_lj_residence_terciles/releases_<res>_win<w>d.csv (run that script first).
Shapes:   DM_outs/20261228_pc_lunar_peak_layers/lunar_peak_layers.csv
          (per lunar day x section x phase: pattern of the Uprof runs at the greater flood / ebb peak,
           surface down, i = in, o = out; 3+ layers lumped as '3+').

STEP 1  per release, every lunar-day peak (t_peak) in [t0, t0 + WIN) -> pattern share for that release
        (~3 floods + 3 ebbs per section for WIN = 3 d), so each release counts once
STEP 2  mean share per tercile x section x phase -> csv + stacked bars

python 20261229_pc_lj_residence_tide_shapes.py
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-res', default='never_efold_all')
p.add_argument('-win', type=float, default=3.0)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_lj_residence_tide_shapes'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)

R = pd.read_csv(D / '20261229_pc_lj_residence_terciles' / ('releases_%s.csv' % tag), parse_dates=['t0'])
L = pd.read_csv(D / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['t_peak'])
L['pat'] = np.where(L['NL'] >= 3, '3+', L['pattern'])
PATS = ['i', 'o', 'io', 'oi', '3+']
PCOL = {'i': '#0072B2', 'o': '#D55E00', 'io': '#56B4E9', 'oi': '#E69F00', '3+': '#999999'}
TERC = ['low', 'mid', 'high']
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
PHASES = ['flood', 'ebb']

# ------------------------------------------------------------------ STEP 1 ---
rows = []
for _, r in R.iterrows():
    m = (L.t_peak >= r.t0) & (L.t_peak < r.t0 + pd.Timedelta(days=args.win))
    for (s, ph), g in L[m].groupby(['sect', 'phase']):
        sh = g['pat'].value_counts(normalize=True)
        rows.append({'sub_tag': r.sub_tag, 'terc': r.terc, 'sect': s, 'phase': ph, 'n_peaks': len(g),
                     **{k: sh.get(k, 0.) for k in PATS}})
P = pd.DataFrame(rows)
print('peaks per release per section/phase: median %d, min %d' % (P.n_peaks.median(), P.n_peaks.min()))

# ------------------------------------------------------------------ STEP 2 ---
S = P.groupby(['sect', 'phase', 'terc'])[PATS].mean().reindex(
    pd.MultiIndex.from_product([SECTS, PHASES, TERC], names=['sect', 'phase', 'terc']))
S['n_rel'] = P.groupby(['sect', 'phase', 'terc']).size()
S.to_csv(out_dir / ('pattern_share_%s.csv' % tag), float_format='%.3f')
print((S[PATS] * 100).round(0).to_string())

fig, axs = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
for i, ph in enumerate(PHASES):
    for j, s in enumerate(SECTS):
        ax = axs[i, j]
        bot = np.zeros(3)
        for k in PATS:
            v = S.loc[(s, ph), k].reindex(TERC).to_numpy()
            ax.bar(TERC, v, bottom=bot, color=PCOL[k], edgecolor='w', lw=.5, label=k)
            for x in range(3):
                if v[x] > .06:
                    ax.text(x, bot[x] + v[x] / 2, '%d' % round(100 * v[x]), ha='center', va='center', fontsize=8)
            bot += v
        ax.set_title('%s  %s' % (s, ph), loc='left', fontsize=10)
        ax.set_ylim(0, 1)
        if j == 0:
            ax.set_ylabel('share of peaks')
axs[0, 2].legend(title='pattern (surface down)', fontsize=8, title_fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left',
                 frameon=False)
axs[1, 0].set_xlabel('residence tercile')
fig.suptitle('Peak flood / ebb layer pattern in the first %g d after release, by pc_lj residence tercile (%s, 2024)'
             % (args.win, args.res), fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / ('tide_shapes_%s.png' % tag), dpi=150, transparent=True)
plt.close(fig)
print('saved', out_dir)
