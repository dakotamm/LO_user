"""
Is the diurnal tidal envelope (D1) a real residence predictor, or a season proxy?

D1 (ind_var_ts.p: envelope of K1+O1+P1+Q1 at pc_lp) has two astronomical cycles:
    slow  = solstice/equinox cycle   -> 30-d centred running mean of hourly D1
    fast  = tropic/equatorial cycle (13.66 d) -> D1 - slow
Only 'fast' is independent of season (and so of strat / river flow / wind climatology).

STEP 1  per release, 3-d mean (t0..t0+WIN) of D1, D1_slow, D1_fast, drho, |tau|, 3-river flow
STEP 2  r and partial r (controls drho, |tau|, Q_3riv) for D1, D1_slow, D1_fast; r within trimester
        2024 = pc_lj never_efold_all (226 releases)
        2025 = pcmap whole-cove never_efold (218 releases; a different domain, used as replication)
STEP 3  figure: D1 time series + release colours, residence vs D1_slow / D1_fast, r bars

python 20261229_pc_lj_residence_D1.py
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-win', type=float, default=3.0)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_lj_residence_D1'
Lfun.make_dir(out_dir)

H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
H['drho'] = H[['drho_pc_cp', 'drho_pc_lj', 'drho_pc_lp']].mean(axis=1)
H['tau_mag'] = np.hypot(H['tau_ew'], H['tau_ns'])
H['D1_slow'] = H['D1'].rolling(30 * 24, center=True, min_periods=15 * 24).mean()
H['D1_fast'] = H['D1'] - H['D1_slow']
LB = pd.read_csv(D / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)

LU = pd.read_csv(D / '20261229_pc_lineup_residence' / 'lineup_residence.csv', parse_dates=['t0'])
SETS = {2024: LU[LU.year == 2024].assign(res=lambda x: x['never_efold_all']),
        2025: LU[LU.year == 2025].assign(res=lambda x: x['never_efold'])}
SETLAB = {2024: 'pc_lj never-left e-fold (2024)', 2025: 'pcmap whole-cove never-left e-fold (2025)'}
HV = ['D1', 'D1_slow', 'D1_fast', 'D2', 'drho', 'tau_mag']
CTRL = ['drho', 'tau_mag', 'Q_3riv']


def partial_r(df, y, x, ctrl):
    Z = np.column_stack([np.ones(len(df))] + [df[c] for c in ctrl])
    ry = df[y] - Z @ np.linalg.lstsq(Z, df[y], rcond=None)[0]
    rx = df[x] - Z @ np.linalg.lstsq(Z, df[x], rcond=None)[0]
    return np.corrcoef(ry, rx)[0, 1]


# ---------------------------------------------------------- STEP 1 + 2 ---
stats = []
for yr, R in SETS.items():
    R = R.dropna(subset=['res']).reset_index(drop=True)
    for i, t0 in enumerate(R['t0']):
        t1 = t0 + pd.Timedelta(days=args.win)
        h = H.loc[(H.index >= t0) & (H.index < t1), HV].mean()
        for v in HV:
            R.loc[i, v] = h[v]
        R.loc[i, 'Q_3riv'] = LB.loc[(LB.index >= t0.normalize()) & (LB.index < t1), 'Q_3riv'].mean()
    R = R.dropna(subset=HV + ['Q_3riv']).reset_index(drop=True)
    edges = R['res'].quantile([1 / 3, 2 / 3]).to_numpy()
    R['terc'] = np.where(R['res'] <= edges[0], 'low', np.where(R['res'] <= edges[1], 'mid', 'high'))
    SETS[yr] = R
    for v in ['D1', 'D1_slow', 'D1_fast', 'D2', 'drho', 'Q_3riv', 'tau_mag']:
        s = {'year': yr, 'var': v, 'n': len(R), 'r': R[['res', v]].corr().iloc[0, 1],
             'partial_r': partial_r(R, 'res', v, [c for c in CTRL if c != v])}
        for sea, g in R.groupby('season'):
            s['r_' + sea] = g[['res', v]].corr().iloc[0, 1]
        stats.append(s)
    print('%d: corr among drivers' % yr)
    print(R[['D1', 'D1_slow', 'D1_fast', 'drho', 'Q_3riv', 'tau_mag']].corr().round(2).to_string())
S = pd.DataFrame(stats)
S.to_csv(out_dir / 'D1_stats.csv', index=False, float_format='%.3f')
for yr in SETS:
    SETS[yr].to_csv(out_dir / ('releases_%d.csv' % yr), index=False, float_format='%.5g')
pd.set_option('display.width', 200)
print(S.round(2).to_string(index=False))

# ------------------------------------------------------------------ STEP 3 ---
TCOL = {'low': '#0072B2', 'mid': '#999999', 'high': '#D55E00'}
fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=.45, wspace=.3)
for row, yr in enumerate(SETS):
    R = SETS[yr]
    ax = fig.add_subplot(gs[row, :2])
    hh = H.loc[str(yr)]
    ax.plot(hh.index, hh['D1'], color='0.75', lw=.5, label='D1 hourly')
    ax.plot(hh.index, hh['D1_slow'], color='k', lw=1.2, label='D1 slow (30-d mean)')
    ax2 = ax.twinx()
    for k in TCOL:
        m = R.terc == k
        ax2.scatter(R.loc[m, 't0'], R.loc[m, 'res'], s=10, c=TCOL[k], label=k + ' residence')
    ax.set_ylabel('D1 envelope')
    ax2.set_ylabel('residence [d]')
    ax.set_title(SETLAB[yr], loc='left', fontsize=10)
    if row == 0:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=5, loc='upper center', frameon=False)
    ax = fig.add_subplot(gs[row, 2])
    for v, c in [('D1_slow', 'k'), ('D1_fast', '#CC79A7')]:
        x = R[v] - R[v].mean()
        ax.scatter(x, R['res'], s=8, c=c, alpha=.6,
                   label='%s  r %+.2f' % (v, S.query('year==@yr and var==@v')['r'].iloc[0]))
    ax.set_xlabel('D1 part, anomaly about mean')
    ax.set_ylabel('residence [d]')
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.3)

ax = fig.add_subplot(gs[2, :])
VV = ['D1', 'D1_slow', 'D1_fast', 'D2', 'drho', 'Q_3riv', 'tau_mag']
w = .2
for j, (yr, col) in enumerate([(2024, 'r'), (2024, 'partial_r'), (2025, 'r'), (2025, 'partial_r')]):
    s = S[S.year == yr].set_index('var').loc[VV, col]
    ax.bar(np.arange(len(VV)) + (j - 1.5) * w, s, w, label='%d %s' % (yr, col),
           color=['#56B4E9', '#0072B2', '#E69F00', '#D55E00'][j])
ax.set_xticks(range(len(VV)), VV)
ax.axhline(0, color='k', lw=.6)
ax.set_ylabel('r with residence')
ax.set_title('correlation with residence; partial r controls drho, |tau|, 3-river flow (minus itself)', loc='left', fontsize=10)
ax.legend(fontsize=8, ncol=4, frameon=False)
ax.grid(alpha=.3, axis='y')
fig.savefig(out_dir / 'residence_D1.png', dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
