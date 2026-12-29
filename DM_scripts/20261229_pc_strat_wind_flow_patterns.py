"""
Penn Cove, wb1_t0_xn11abbur00 2024-25: the layer pattern at the peak flood / ebb of every lunar day
(20261228_pc_lunar_peak_layers.py) by stratification (low / high) x along-cove wind (down / calm / up).

STRAT: the section's own Godin cross-section mean N^2 at the peak hour (20261228_pc_N2_sections_ts daily csv,
interpolated), split at its median per section x phase.
WIND: Godin cove stress ROMS applied (tau_cove.npz), along-cove only: up-cove > +TTH, down-cove < -TTH,
calm = |along| <= TTH (cross-cove stress not used).

FIGURES  LO_output/DM_outs/20261229_pc_strat_wind_flow_patterns/
  patterns_by_strat_wind.png   rows = sections, columns = flood | ebb; bars = low strat (down/calm/up) then high strat
  patterns_by_strat_wind.csv   shares and n

run 20261229_pc_strat_wind_flow_patterns.py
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
WCLS = ['down-cove', 'calm', 'up-cove']
SCLS = ['low N²', 'high N²']
PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33', 'other': '0.5'}
PATLAB = {'i': 'i (all in)', 'o': 'o (all out)', 'io': 'io (in over out)', 'oi': 'oi (out over in)',
          'ioi': 'ioi', 'oio': 'oio', 'other': 'other'}
PK = list(PATCOL)

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_strat_wind_flow_patterns'
Lfun.make_dir(out_dir)

# ------------------------------------------------------------------ peaks + wind + N2 at the peak hour
R = pd.read_csv(DM / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['t_peak'])
R['pattern'] = R.pattern.fillna('')
R['pat'] = np.where(R.pattern.isin(PK[:-1]), R.pattern, 'other')

zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
G = pd.DataFrame({'al': zfun.lowpass(zt['tau'].astype(float), f='godin')}, index=pd.DatetimeIndex(zt['t']))
R = R.join(G, on='t_peak')
R['wcls'] = np.where(R.al > TTH, 'up-cove', np.where(R.al < -TTH, 'down-cove', 'calm'))

N = pd.read_csv(DM / '20261228_pc_N2_sections_ts' / 'N2_sections_daily.csv', header=[0, 1], index_col=0, parse_dates=True)
tn = N.index.to_numpy().astype('datetime64[s]').astype(float)
tp = R.t_peak.to_numpy().astype('datetime64[s]').astype(float)
R['N2'] = np.nan
for sn in SECTS:
    y = N[(sn, 'xsec')].to_numpy()
    ok = np.isfinite(y)
    m = (R.sect == sn).to_numpy()
    R.loc[m, 'N2'] = np.interp(tp[m], tn[ok], y[ok], left=np.nan, right=np.nan) * 1e3      # [1e-3 s-2]
R = R.dropna(subset=['al', 'N2'])
med = R.groupby(['sect', 'phase']).N2.transform('median')
R['scls'] = np.where(R.N2 > med, 'high N²', 'low N²')
R['grp'] = R.scls + ', ' + R.wcls
ORDER = ['%s, %s' % (s, w) for s in SCLS for w in WCLS]

rows = []
plt.rcParams.update({'font.size': 10})
fig, axs = plt.subplots(len(SECTS), 2, figsize=(13, 9), layout='constrained', sharex=True)
for r, sn in enumerate(SECTS):
    for c, ph in enumerate(PHASES):
        g = R[(R.sect == sn) & (R.phase == ph)]
        n = g.groupby('grp').size().reindex(ORDER, fill_value=0)
        s = pd.crosstab(g.grp, g.pat).reindex(index=ORDER, columns=PK, fill_value=0).div(n.replace(0, np.nan), axis=0) * 100
        ax = axs[r, c]
        y = np.r_[0:3, 3.6:6.6]                      # gap between the strat groups
        left = np.zeros(len(ORDER))
        for p in PK:
            ax.barh(y, s[p].fillna(0), left=left, color=PATCOL[p], height=0.8, lw=0)
            left += s[p].fillna(0).to_numpy()
        ax.set_yticks(y, ['%s (%d)' % (k, n[k]) for k in ORDER])
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.grid(axis='x', color='0.85', lw=0.6)
        ax.set_title('%s, peak %s   (median N² %.2f ×10⁻³ s⁻²)' % (sn, ph, g.N2.median()), loc='left', fontsize=10,
                     fontweight='bold', color=PCOL[ph])
        for k in ORDER:
            rows.append(dict(sect=sn, phase=ph, strat=k.split(', ')[0], wind=k.split(', ')[1], n=n[k], **s.loc[k].round(1).to_dict()))
for ax in axs[-1]:
    ax.set_xlabel('share of peaks [%]   (n in brackets)')
fig.legend([plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PK], [PATLAB[p] for p in PK], ncol=7,
           loc='outside lower center', frameon=False)
fig.suptitle('Penn Cove, layer pattern at the peak flood / ebb of each lunar day (surface down, i = in, o = out) by stratification and wind at that hour\n'
             'low / high = below / above the section median of Godin cross-section N²\n'
             'up- / down-cove = Godin along-cove stress > +%.2f / < −%.2f Pa, calm = within ±%.2f Pa;  wb1_t0_xn11abbur00 2024-25'
             % (TTH, TTH, TTH), fontsize=11)
fig.savefig(out_dir / 'patterns_by_strat_wind.png', dpi=200, transparent=True)
plt.close(fig)

P = pd.DataFrame(rows)
P.to_csv(out_dir / 'patterns_by_strat_wind.csv', index=False)
pd.set_option('display.width', 200)
print(P[['sect', 'phase', 'strat', 'wind', 'n', 'i', 'o', 'io', 'oi', 'ioi', 'oio']].to_string(index=False))
print('saved to %s' % out_dir)
