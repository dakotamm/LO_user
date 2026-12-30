"""
WHY does pc_lj residence get long?  Step 2b: what sets the GAIN of the tidal-band layered exchange?
(20261229_pc_residence_tidal_split.py: tid_lay = A_lay x gain, A = stationary-tide layered exchange; residence needs both)

Per release (2024, 3-d window), per section pc_cp / pc_lj / pc_lp:
    log gain = log tid_lay - log A_lay
    drivers  own-section N2 (xsec, 20261228_pc_N2_sections_ts), drho, SP-head ds/dx, 3-river flow, sp_mid surface S,
             |tau|, tau_al (+ up-cove), tau_cr, D1_fast (13.66-d tropic part), D1_slow, D2, net heat flux
    A shares the denominator of gain, so log A is the control in every fit:
        r          log gain vs driver
        partial r  same with log A removed from both (n_eff from lag-1 autocorrelations)
        joint fit  standardized OLS of log gain on log A + a compact driver set; monthly medians observed vs fitted

python 20261229_pc_residence_gain_drivers.py [-res never_efold_all] [-win 3]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-res', default='never_efold_all')
p.add_argument('-win', type=float, default=3.0)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_residence_gain_drivers'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']

# ------------------------------------------------------------------ BLOCK 1: gain + drivers per release
R = pd.read_csv(D / '20261229_pc_residence_tidal_split' / ('releases_%s.csv' % tag), parse_dates=['t0'])
TC = pd.read_csv(D / '20261229_pc_lj_residence_terciles' / ('releases_never_efold_all_win%gd.csv' % args.win))
D1 = pd.read_csv(D / '20261229_pc_lj_residence_D1' / 'releases_2024.csv')
R = (R.merge(TC[['sub_tag', 'drho', 'tau_al', 'tau_cr', 'tau_mag', 'D2', 'shflux_mean', 'Q_3riv', 'dsdx', 'Ssurf_sp_mid']], on='sub_tag')
      .merge(D1[['sub_tag', 'D1_fast', 'D1_slow']], on='sub_tag').sort_values('t0').reset_index(drop=True))
N2 = pd.read_csv(D / '20261228_pc_N2_sections_ts' / 'N2_sections_daily.csv', header=[0, 1], index_col=0, parse_dates=True)
for sn in SECTS:
    n = N2[(sn, 'xsec')]
    R['%s_N2' % sn] = [n[(n.index >= t0) & (n.index < t0 + pd.Timedelta(days=args.win))].mean() for t0 in R.t0]
    R['%s_lgain' % sn] = np.log(R['%s_tid_lay' % sn] / R['%s_A_lay' % sn])
    R['%s_lA' % sn] = np.log(R['%s_A_lay' % sn])
DRV = ['N2', 'drho', 'dsdx', 'Q_3riv', 'Ssurf_sp_mid', 'tau_mag', 'tau_al', 'tau_cr', 'D1_fast', 'D1_slow', 'D2', 'shflux_mean']
LAB = {'N2': 'own-section N2', 'drho': r'$\Delta\rho$ cove', 'dsdx': 'SP-head ds/dx', 'Q_3riv': '3-river flow',
       'Ssurf_sp_mid': 'sp_mid surface S', 'tau_mag': r'|$\tau$|', 'tau_al': r'$\tau_{al}$ (+ up-cove)', 'tau_cr': r'$\tau_{cr}$',
       'D1_fast': 'D1 fast (tropic)', 'D1_slow': 'D1 slow (semiannual)', 'D2': 'D2', 'shflux_mean': 'net heat flux'}
print('n %d releases; missing N2: %s' % (len(R), {sn: int(R['%s_N2' % sn].isna().sum()) for sn in SECTS}))

# ------------------------------------------------------------------ BLOCK 2: statistics
LOGV = {'N2', 'Q_3riv', 'tau_mag'}


def xv(sn, v):
    x = R['%s_%s' % (sn, v)] if v == 'N2' else R[v]
    return np.log(x.to_numpy()) if v in LOGV else x.to_numpy()


def r1(e):
    return np.corrcoef(e[:-1], e[1:])[0, 1]


def resid(a, c):
    return a - np.polyval(np.polyfit(c, a, 1), c)


def p_r(r, a, b):
    k = max(r1(a) * r1(b), 0)
    ne = len(a) * (1 - k) / (1 + k)
    return 2 * stats.t.sf(abs(r) * np.sqrt((ne - 2) / (1 - r ** 2)), ne - 2)


rows = []
for sn in SECTS:
    g, lA = R['%s_lgain' % sn].to_numpy(), R['%s_lA' % sn].to_numpy()
    gp = resid(g, lA)
    for v in ['lA'] + DRV:
        x = lA if v == 'lA' else xv(sn, v)
        r = np.corrcoef(x, g)[0, 1]
        xp = resid(x, lA)
        rp = np.nan if v == 'lA' else np.corrcoef(xp, gp)[0, 1]
        rows.append({'sect': sn, 'driver': v, 'r': r, 'p': p_r(r, x, g), 'partial_r': rp,
                     'p_partial': np.nan if v == 'lA' else p_r(rp, xp, gp), 'r_with_lA': np.corrcoef(x, lA)[0, 1]})
ST = pd.DataFrame(rows)
JV = ['lA', 'N2', 'dsdx', 'tau_mag', 'tau_al', 'D1_fast']
JT, FIT, CON = [], {}, {}
for sn in SECTS:
    g = R['%s_lgain' % sn].to_numpy()
    Xr = np.column_stack([R['%s_lA' % sn] if v == 'lA' else xv(sn, v) for v in JV])
    Z = (Xr - Xr.mean(0)) / Xr.std(0)
    b = np.linalg.lstsq(np.c_[np.ones(len(g)), Z], g, rcond=None)[0]
    FIT[sn] = b[0] + Z @ b[1:]
    CON[sn] = pd.DataFrame(Z * b[1:], columns=JV)
    vif = []
    for j in range(len(JV)):                                   # VIF = 1 / (1 - R2 of driver j on the others)
        O = np.c_[np.ones(len(g)), np.delete(Z, j, 1)]
        ej = Z[:, j] - O @ np.linalg.lstsq(O, Z[:, j], rcond=None)[0]
        vif.append(np.sum(Z[:, j] ** 2) / np.sum(ej ** 2))
    e = g - FIT[sn]
    R2 = 1 - e.var() / g.var()
    R2A = np.corrcoef(Z[:, 0], g)[0, 1] ** 2
    JT.append({'sect': sn, **{'b_' + v: bb / g.std() for v, bb in zip(JV, b[1:])}, **{'vif_' + v: vv for v, vv in zip(JV, vif)},
               'R2': R2, 'R2_lA_only': R2A})
JT = pd.DataFrame(JT)
ST.to_csv(out_dir / ('gain_driver_r_%s.csv' % tag), index=False, float_format='%.4g')
JT.to_csv(out_dir / ('gain_joint_%s.csv' % tag), index=False, float_format='%.4g')
with pd.option_context('display.width', 250):
    print(ST.to_string(index=False, float_format='%.3g'))
    print(JT.to_string(index=False, float_format='%.3g'))

# ------------------------------------------------------------------ BLOCK 3: figure
SCOL = {'pc_cp': '#009E73', 'pc_lj': '#CC79A7', 'pc_lp': '#E69F00'}
JCOL = {'lA': '#0072B2', 'N2': '#D55E00', 'dsdx': '#E69F00', 'tau_mag': '#009E73', 'tau_al': '#56B4E9', 'D1_fast': '#999999'}
MON = [pd.Timestamp(2024, m, 1).strftime('%b')[0] for m in range(1, 13)]
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=.5, wspace=.25)
for j, (col, lab) in enumerate([('r', 'r, log gain vs driver'), ('partial_r', 'partial r, log A removed from both')]):
    ax = fig.add_subplot(gs[0, 0] if j == 0 else gs[0, 1:])
    dv = DRV if col == 'partial_r' else ['lA'] + DRV
    for i, sn in enumerate(SECTS):
        v = ST[ST.sect == sn].set_index('driver').loc[dv, col]
        ax.bar(np.arange(len(dv)) + (i - 1) * .27, v, .27, color=SCOL[sn], label=sn)
    ax.axhline(0, c='k', lw=.6)
    ax.set_xticks(np.arange(len(dv)), [('log A' if v == 'lA' else LAB[v]) for v in dv], rotation=40, ha='right', fontsize=8)
    ax.set_title(lab, loc='left', fontsize=10)
    ax.grid(alpha=.3, axis='y')
    ax.legend(fontsize=8, frameon=False)
for i, sn in enumerate(SECTS):
    ax = fig.add_subplot(gs[1, i])
    m = R.t0.dt.month
    obs = pd.Series(R['%s_lgain' % sn].to_numpy() - R['%s_lgain' % sn].mean()).groupby(m.values).median()
    fit = pd.Series(FIT[sn] - FIT[sn].mean()).groupby(m.values).median()
    C = CON[sn].groupby(m.values).median()
    w = .13
    for k, v in enumerate(JV):
        ax.bar(C.index + (k - 2.5) * w, C[v], w, color=JCOL[v], label='log A' if v == 'lA' else LAB[v])
    ax.plot(obs.index, obs, 'ko-', lw=2, label='observed log gain')
    ax.plot(fit.index, fit, 'k--', lw=1.5, label='joint fit')
    ax.axhline(0, c='k', lw=.6)
    ax.set_xticks(range(1, 13), MON)
    r = JT.set_index('sect').loc[sn]
    ax.set_title('%s: monthly medians, contributions to log gain\nR$^2$ %.2f (log A alone %.2f)' % (sn, r.R2, r.R2_lA_only), loc='left', fontsize=9)
    ax.grid(alpha=.3)
    if i == 0:
        ax.legend(fontsize=7, frameon=False, ncol=2)
for i, sn in enumerate(SECTS):
    ax = fig.add_subplot(gs[2, i])
    lA = R['%s_lA' % sn].to_numpy()
    x, g = resid(xv(sn, 'N2'), lA), resid(R['%s_lgain' % sn].to_numpy(), lA)
    sc = ax.scatter(x, g, c=R.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=14, edgecolor='k', lw=.2)
    ax.set_xlabel('log own-section N2, log A removed')
    ax.set_ylabel('log gain, log A removed')
    ax.set_title('%s: partial r %+.2f' % (sn, ST[(ST.sect == sn) & (ST.driver == 'N2')].partial_r.iloc[0]), loc='left', fontsize=9)
    ax.grid(alpha=.3)
fig.colorbar(sc, ax=ax, pad=.02).set_label('month')
fig.suptitle('What sets the gain of the tidal-band layered exchange (tidal-band / stationary tide)? 2024 releases, %g-d window' % args.win, y=.94)
fig.savefig(out_dir / ('gain_drivers_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
