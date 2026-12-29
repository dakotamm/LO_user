"""
Penn Cove, wb1_t0_xn11abbur00 2024-25: the layer pattern of the cross-channel averaged flow at the peak
flood / ebb of every lunar day (20261228_pc_lunar_peak_layers.py) against the wind at that hour.

WIND at each peak hour: cove-mean stress ROMS applied (tau_cove.npz, 20261104_pc_forcing_states),
Godin, along-cove (+ = up-cove, toward the head) and cross-cove (+ = toward the north shore).
Class as pc_forcing_states.py: up-cove = along > +TTH, down-cove = along < -TTH, calm = |along| and
|cross| <= TTH, cross only = the rest.

FIGURES  LO_output/DM_outs/20261228_pc_wind_flow_patterns/
  patterns_by_wind_class.png   share of each pattern per wind class; rows = sections, columns = flood | ebb
  patterns_by_stress.png       share of each pattern in bins of along-cove (left two columns) and
                               cross-cove (right two) stress; n per bar above it
  patterns_by_wind.csv         shares and n behind both figures

run 20261228_pc_wind_flow_patterns.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun, zfun

SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
PHASES = ['flood', 'ebb']
PCOL = {'flood': '#0077BB', 'ebb': '#CC3311'}
TTH = 0.01
CLASSES = ['down-cove', 'calm', 'cross only', 'up-cove']
PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33', 'other': '0.5'}
PATLAB = {'i': 'i (all in)', 'o': 'o (all out)', 'io': 'io (in over out)', 'oi': 'oi (out over in)',
          'ioi': 'ioi', 'oio': 'oio', 'other': 'other'}
PK = list(PATCOL)
EDGES = {'al': [-np.inf, -0.04, -0.02, -TTH, TTH, 0.02, np.inf],       # along-cove [Pa]
         'cr': [-np.inf, -0.02, -TTH, TTH, 0.02, 0.05, np.inf]}        # cross-cove [Pa]
SLAB = {'al': 'ALONG-COVE [Pa] (− down | + up)', 'cr': 'CROSS-COVE [Pa] (− south | + north)'}

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261228_pc_wind_flow_patterns'
Lfun.make_dir(out_dir)

# ------------------------------------------------------------------ wind at every peak hour
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
T = pd.DatetimeIndex(zt['t'])
G = pd.DataFrame({'al': zfun.lowpass(zt['tau'].astype(float), f='godin'),
                  'cr': zfun.lowpass(zt['tau_cr'].astype(float), f='godin')}, index=T)
R = pd.read_csv(DM / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['t_peak'])
R['pattern'] = R.pattern.fillna('')
R['pat'] = np.where(R.pattern.isin(PK[:-1]), R.pattern, 'other')
R = R.join(G, on='t_peak').dropna(subset=['al', 'cr'])
R['cls'] = 'cross only'
R.loc[R.al > TTH, 'cls'] = 'up-cove'
R.loc[R.al < -TTH, 'cls'] = 'down-cove'
R.loc[(R.al.abs() <= TTH) & (R.cr.abs() <= TTH), 'cls'] = 'calm'
for c in ['al', 'cr']:
    lab = ['%+.2f–%+.2f' % (a, b) if np.isfinite(a) and np.isfinite(b) else ('< %+.2f' % b if np.isfinite(b) else '> %+.2f' % a)
           for a, b in zip(EDGES[c][:-1], EDGES[c][1:])]
    R['bin_' + c] = pd.cut(R[c], EDGES[c], labels=lab)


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

# ------------------------------------------------------------------ patterns_by_wind_class.png
fig, axs = plt.subplots(len(SECTS), 2, figsize=(13, 8), layout='constrained', sharex=True)
for r, sn in enumerate(SECTS):
    for c, ph in enumerate(PHASES):
        g = R[(R.sect == sn) & (R.phase == ph)]
        s, n = shares(g, 'cls', CLASSES)
        bars(axs[r, c], s, n, '%s, peak %s' % (sn, ph))
        axs[r, c].title.set_color(PCOL[ph])
        for k in CLASSES:
            rows.append(dict(by='class', sect=sn, phase=ph, group=k, n=n[k], **s.loc[k].round(1).to_dict()))
for ax in axs[-1]:
    ax.set_xlabel('share of peaks [%]   (n in brackets)')
fig.legend([plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PK], [PATLAB[p] for p in PK], ncol=7,
           loc='outside lower center', frameon=False)
fig.suptitle('Penn Cove, layer pattern at the peak flood / ebb of each lunar day (surface down, i = in, o = out) by the wind at '
             'that hour\nGodin cove stress: up- / down-cove = along > +%.2f / < −%.2f Pa, calm = both within ±%.2f Pa, '
             'cross only = the rest; wb1_t0_xn11abbur00 2024-25' % (TTH, TTH, TTH), fontsize=11)
fig.savefig(out_dir / 'patterns_by_wind_class.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ patterns_by_stress.png
fig, axs = plt.subplots(len(SECTS), 4, figsize=(17, 9), layout='constrained', sharex=True)
for r, sn in enumerate(SECTS):
    for c, (comp, ph) in enumerate([(x, y) for x in ['al', 'cr'] for y in PHASES]):
        g = R[(R.sect == sn) & (R.phase == ph)]
        order = list(R['bin_' + comp].cat.categories)
        s, n = shares(g, 'bin_' + comp, order)
        bars(axs[r, c], s, n, ('%s\n' % SLAB[comp] if r == 0 else '') + '%s, peak %s' % (sn, ph))
        axs[r, c].title.set_color(PCOL[ph])
        for k in order:
            rows.append(dict(by=comp, sect=sn, phase=ph, group=k, n=n[k], **s.loc[k].round(1).to_dict()))
for c, comp in enumerate(['al', 'al', 'cr', 'cr']):
    axs[-1, c].set_xlabel('share of peaks [%]   (n in brackets)')
fig.legend([plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PK], [PATLAB[p] for p in PK], ncol=7,
           loc='outside lower center', frameon=False)
fig.suptitle('Penn Cove, layer pattern at the peak flood / ebb of each lunar day by the Godin cove wind stress at that hour, '
             'wb1_t0_xn11abbur00 2024-25', fontsize=11)
fig.savefig(out_dir / 'patterns_by_stress.png', dpi=200, transparent=True)
plt.close(fig)

P = pd.DataFrame(rows)
P.to_csv(out_dir / 'patterns_by_wind.csv', index=False)
pd.set_option('display.width', 200)
print(P[P.by == 'class'].drop(columns='by').to_string(index=False))
print(P[P.by != 'class'][['by', 'sect', 'phase', 'group', 'n', 'i', 'o', 'io', 'oi']].to_string(index=False))
print('saved to %s' % out_dir)
