"""
Penn Cove, wb1_t0_xn11abbur00 2024-25: the layer pattern of the cross-channel averaged flow at the peak
flood / ebb of every lunar day (20261228_pc_lunar_peak_layers.py) against the stratification at that hour.

STRATIFICATION at each peak hour: the section's own cross-section (area-weighted) mean N^2, Godin,
from 20261228_pc_N2_sections_ts.py (daily 12:00 values, linearly interpolated to the peak hour).
Bins = quintiles of that section's peak-hour N^2 (equal n per bar), ranges in the bar labels.

FIGURES  LO_output/DM_outs/20261228_pc_strat_flow_patterns/
  patterns_by_N2.png       share of each pattern per N^2 quintile; rows = sections, columns = flood | ebb
  patterns_by_N2.csv       shares and n behind the figure

run 20261228_pc_strat_flow_patterns.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun

SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
PHASES = ['flood', 'ebb']
PCOL = {'flood': '#0077BB', 'ebb': '#CC3311'}
NQ = 5
PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33', 'other': '0.5'}
PATLAB = {'i': 'i (all in)', 'o': 'o (all out)', 'io': 'io (in over out)', 'oi': 'oi (out over in)',
          'ioi': 'ioi', 'oio': 'oio', 'other': 'other'}
PK = list(PATCOL)

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261228_pc_strat_flow_patterns'
Lfun.make_dir(out_dir)

# ------------------------------------------------------------------ N2 at every peak hour (own section)
N = pd.read_csv(DM / '20261228_pc_N2_sections_ts' / 'N2_sections_daily.csv', header=[0, 1], index_col=0, parse_dates=True)
tn = N.index.to_numpy().astype('datetime64[s]').astype(float)
R = pd.read_csv(DM / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['t_peak'])
R['pattern'] = R.pattern.fillna('')
R['pat'] = np.where(R.pattern.isin(PK[:-1]), R.pattern, 'other')
tp = R.t_peak.to_numpy().astype('datetime64[s]').astype(float)
R['N2'] = np.nan
for sn in SECTS:
    y = N[(sn, 'xsec')].to_numpy()
    ok = np.isfinite(y)
    m = (R.sect == sn).to_numpy()
    R.loc[m, 'N2'] = np.interp(tp[m], tn[ok], y[ok], left=np.nan, right=np.nan) * 1e3      # [1e-3 s-2]
R = R.dropna(subset=['N2'])


def shares(g, by, order):
    """share [%] of each pattern (columns PK) per group (rows order), and n per group"""
    n = g.groupby(by, observed=False).size().reindex(order, fill_value=0)
    s = (pd.crosstab(g[by], g.pat).reindex(index=order, columns=PK, fill_value=0).div(n.replace(0, np.nan), axis=0) * 100)
    return s, n


def bars(ax, s, n, title=None):
    """stacked horizontal bars, one per row of s"""
    y = np.arange(len(s))
    left = np.zeros(len(s))
    for p in PK:
        ax.barh(y, s[p].fillna(0), left=left, color=PATCOL[p], height=0.8, lw=0)
        left += s[p].fillna(0).to_numpy()
    ax.set_yticks(y, ['%s (%d)' % (k, n[k]) for k in s.index])
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(axis='x', color='0.85', lw=0.6)
    if title:
        ax.set_title(title, loc='left', fontsize=10, fontweight='bold')


rows = []
plt.rcParams.update({'font.size': 10})
fig, axs = plt.subplots(len(SECTS), 2, figsize=(13, 8.5), layout='constrained', sharex=True)
for r, sn in enumerate(SECTS):
    for c, ph in enumerate(PHASES):
        g = R[(R.sect == sn) & (R.phase == ph)].copy()
        q, e = pd.qcut(g.N2, NQ, retbins=True)
        lab = ['Q%d  %.2f–%.2f' % (k + 1, a, b) for k, (a, b) in enumerate(zip(e[:-1], e[1:]))]
        g['bin'] = pd.qcut(g.N2, NQ, labels=lab)
        s, n = shares(g, 'bin', lab)
        bars(axs[r, c], s, n, '%s, peak %s' % (sn, ph))
        axs[r, c].title.set_color(PCOL[ph])
        for k in lab:
            rows.append(dict(sect=sn, phase=ph, group=k, n=n[k], **s.loc[k].round(1).to_dict()))
for ax in axs[-1]:
    ax.set_xlabel('share of peaks [%]   (n in brackets)')
fig.legend([plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PK], [PATLAB[p] for p in PK], ncol=7,
           loc='outside lower center', frameon=False)
fig.suptitle('Penn Cove, layer pattern at the peak flood / ebb of each lunar day (surface down, i = in, o = out) by the '
             'stratification at that hour\nquintiles of the Godin cross-section mean $N^2$ [10$^{-3}$ s$^{-2}$] at each '
             'section (low on top); wb1_t0_xn11abbur00 2024-25', fontsize=11)
fig.savefig(out_dir / 'patterns_by_N2.png', dpi=200, transparent=True)
plt.close(fig)

P = pd.DataFrame(rows)
P.to_csv(out_dir / 'patterns_by_N2.csv', index=False)
pd.set_option('display.width', 200)
print(P[['sect', 'phase', 'group', 'n', 'i', 'o', 'io', 'oi', 'ioi', 'oio']].to_string(index=False))
print('saved to %s' % out_dir)
