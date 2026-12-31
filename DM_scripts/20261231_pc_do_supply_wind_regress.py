"""
Penn Cove DO supply terms vs wind, done properly (item 3 of the supply-split review):
  1. the wind is Godin filtered (24-24-25 h) on the hourly model stress and sampled daily at noon,
     exactly like the budget terms, instead of a plain daily mean;
  2. both components enter one regression, term ~ tau_al + tau_cr, so each coefficient is the
     effect of that component with the other held fixed.

Wind: 20261112_pc_ind_var_ts/ind_var_ts.p, ROMS sustr/svstr averaged over the cove, hourly (hh:00).
  tau_al + toward the head (up-cove), tau_cr + toward the north shore.
Terms: supply_split_daily_Z<z>.csv from 20261230_pc_do_supply_split.py (-zb 5/10/15/20), mmol m-3 d-1.
  With -src sigma: sigma_split_daily.csv from 20261231_pc_do_sigma_split.py (layer below the
  oxycline isopycnal), if it exists.

Per region, layer and term:
  b_al, b_cr  standardized coefficients (term and winds in units of their own std)
  R2_both     variance explained by the two winds together; R2_al, R2_cr each alone
  r at lags -3..+3 d with the filtered winds (+ lag = wind leads)

OUTPUT  LO_output/DM_outs/20261230_pc_do_supply_split/
    wind_regress_<src>_2024.csv, wind_regress_<src>_2024.png

python 20261231_pc_do_supply_wind_regress.py
python 20261231_pc_do_supply_wind_regress.py -src sigma
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-src', default='zfix', choices=['zfix', 'sigma'])
p.add_argument('-year', type=int, default=2024)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261230_pc_do_supply_split'
LAGS = range(-3, 4)
W = ['tau_al', 'tau_cr']
TERMS = ['storage', 'lat_p', 'vadv_p', 'vmix', 'verr']
TLAB = {'storage': 'storage', 'lat_p': "lateral'", 'vadv_p': "vertical advection'", 'vmix': 'vertical mixing',
        'verr': 'leftover', 'xadv_p': "cross-surface advection'", 'xmix': 'cross-surface mixing'}
TCOL = {'storage': 'k', 'lat_p': '#0072B2', 'vadv_p': '#E69F00', 'vmix': '#CC79A7', 'verr': '0.6',
        'xadv_p': '#E69F00', 'xmix': '#CC79A7'}

# ---- Godin-filtered wind, daily at 12:00
H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')[W]
assert (H.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all(), 'wind not hourly'
FW = pd.DataFrame({w: zfun.lowpass(H[w].values.astype(float), f='godin') for w in W}, index=H.index)
FW = FW[FW.index.hour == 12]
FW.index = FW.index.normalize()
FW = FW.loc[str(args.year)].dropna()

# ---- budget terms: one frame per (layer label) with a region column
if args.src == 'zfix':
    LAY = {}
    for z in [5, 10, 15, 20]:
        fn = out_dir / ('supply_split_daily_Z%g.csv' % z)
        if fn.exists():
            LAY['%g m' % z] = pd.read_csv(fn, index_col=0, parse_dates=True)
else:
    fn = D / '20261231_pc_do_sigma_split' / 'sigma_split_daily.csv'
    X = pd.read_csv(fn, index_col=0, parse_dates=True)
    LAY = {k: X[X.layer == k].drop(columns='layer') for k in X.layer.unique()}
    TERMS = ['storage', 'lat_p', 'xadv_p', 'xmix', 'verr']


def zs(x):
    return (x - x.mean()) / x.std()


rows, lagrows = [], []
for lay, X in LAY.items():
    for reg in ['inner', 'cove']:
        x = X[X.region == reg].drop(columns='region')
        x.index = x.index.normalize()
        x = x.loc[str(args.year)]
        for t in [t for t in TERMS if t in x.columns]:
            d = pd.concat([x[t].rename('y'), FW], axis=1, join='inner').dropna()
            Z = d.apply(zs)
            A = np.column_stack([Z.tau_al, Z.tau_cr])
            b, *_ = np.linalg.lstsq(A, Z.y.values, rcond=None)
            r2 = 1 - ((Z.y.values - A @ b)**2).sum() / (Z.y.values**2).sum()
            rows.append({'layer': lay, 'region': reg, 'term': t, 'n': len(d), 'b_al': b[0], 'b_cr': b[1],
                         'R2_both': r2, 'R2_al': d.y.corr(d.tau_al)**2, 'R2_cr': d.y.corr(d.tau_cr)**2,
                         'r_al': d.y.corr(d.tau_al), 'r_cr': d.y.corr(d.tau_cr), 'std': d.y.std()})
            for L in LAGS:
                s = FW.shift(L, freq='D')                    # wind L days earlier, + lag = wind leads
                dd = pd.concat([x[t].rename('y'), s], axis=1, join='inner').dropna()
                lagrows.append({'layer': lay, 'region': reg, 'term': t, 'lag': L,
                                'r_al': dd.y.corr(dd.tau_al), 'r_cr': dd.y.corr(dd.tau_cr)})
R = pd.DataFrame(rows)
LG = pd.DataFrame(lagrows)
R.to_csv(out_dir / ('wind_regress_%s_%d.csv' % (args.src, args.year)), float_format='%.4g', index=False)
LG.to_csv(out_dir / ('wind_regress_lags_%s_%d.csv' % (args.src, args.year)), float_format='%.4g', index=False)

pd.set_option('display.width', 200)
print('r(tau_al, tau_cr) Godin daily %d: %.2f' % (args.year, FW.tau_al.corr(FW.tau_cr)))
for reg in ['inner', 'cove']:
    print('\n==== %s' % reg)
    print(R[R.region == reg].drop(columns=['region', 'n']).round(2).to_string(index=False))
    q = LG[(LG.region == reg) & LG.term.isin(['storage', TERMS[2]])]
    print('  lagged r (+ = wind leads):')
    print(q.pivot_table(index=['layer', 'term'], columns='lag', values=['r_al', 'r_cr']).round(2).to_string())

# ---- figure: rows region; cols b_al, b_cr, R2_both (y = layer), lag r of storage + main vertical term
lays = list(LAY.keys())
yy = np.arange(len(lays))
fig, axs = plt.subplots(2, 4, figsize=(14, 7.5))
for i, reg in enumerate(['inner', 'cove']):
    q = R[R.region == reg]
    for j, (col, xl) in enumerate([('b_al', r'std. coef. $\tau_{al}$ (+ up-cove)'),
                                   ('b_cr', r'std. coef. $\tau_{cr}$ (+ north)'),
                                   ('R2_both', r'R$^2$, both winds')]):
        ax = axs[i, j]
        for t in TERMS:
            v = q[q.term == t].set_index('layer').reindex(lays)[col]
            ax.plot(v.values, yy, 'o-', color=TCOL[t], label=TLAB[t])
        ax.axvline(0, color='k', lw=0.6)
        ax.set_yticks(yy)
        ax.set_yticklabels(lays)
        ax.set_ylim(len(lays) - 0.5, -0.5)
        ax.set_xlabel(xl)
        ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel('%s: layer' % reg)
    ax = axs[i, 3]
    lay0 = lays[min(1, len(lays) - 1)]
    for t, ls in [('storage', '-'), (TERMS[2], '-')]:
        g = LG[(LG.region == reg) & (LG.term == t) & (LG.layer == lay0)].set_index('lag')
        ax.plot(g.index, g.r_al, ls, marker='o', color=TCOL[t], label=TLAB[t] + r', $\tau_{al}$')
        ax.plot(g.index, g.r_cr, '--', marker='s', color=TCOL[t], label=TLAB[t] + r', $\tau_{cr}$')
    ax.axhline(0, color='k', lw=0.6)
    ax.axvline(0, color='k', lw=0.4, ls=':')
    ax.set_xlabel('lag [d] (+ = wind leads)')
    ax.set_ylabel('r, layer %s' % lay0)
    ax.grid(alpha=0.3)
    if i == 0:
        axs[i, 0].legend(fontsize=8)
        ax.legend(fontsize=7)
fig.suptitle('%d DO supply terms vs Godin-filtered model wind stress (%s layers)' % (args.year, args.src),
             x=0.01, ha='left')
fig.tight_layout()
fig.savefig(out_dir / ('wind_regress_%s_%d.png' % (args.src, args.year)), dpi=150, transparent=True)
plt.close(fig)
print('saved', out_dir)
