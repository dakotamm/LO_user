"""
pc_lj residence-time terciles (2024): what do conditions look like when particles stay longest?

Residence = never-left 1/e e-fold per release (whole column, all starters inside pc_lj), from
DM_outs/20261217_pc_lj_retention_vs_tef/pc_lj_retention_vs_tef_<gtx>_2024.csv (226 releases, E + F).
Use -res never_efold_bot for the bottom-third cohort.

STEP 1  load residence, split into year-wide terciles (low / mid / high)
STEP 2  forcing per release = mean over the first WIN days after release (default 3 d, as in the
        pcmap / pc_lj retention-vs-forcing work):
            hourly  (20261112_pc_ind_var_ts/ind_var_ts.p): drho (mean of pc_cp/lj/lp), tau_al (+ up-cove),
                    tau_cr, |tau|, D2 (semidiurnal envelope), D1 (diurnal envelope), Tair
            daily   (20261229_pc_daily_forcing_ts/daily_forcing.csv): net surface heat flux
                    (20261229_pc_lobe_drivers/daily_ztop20_zsal20_mid.csv): Skagit+Stilly+Snohomish flow,
                    Saratoga-head ds/dx (0-20 m), sp_mid surface salinity
STEP 3  table (median + IQR per tercile) and figure: time series coloured by tercile, box+strip per
        driver, month make-up of each tercile

python 20261229_pc_lj_residence_terciles.py
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-res', default='never_efold_all', help='residence column (never_efold_all | never_efold_bot | mean_resid_all ...)')
p.add_argument('-win', type=float, default=3.0, help='forcing window after release [d]')
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_lj_residence_terciles'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)

# ------------------------------------------------------------------ STEP 1 ---
R = pd.read_csv(D / '20261217_pc_lj_retention_vs_tef' / ('pc_lj_retention_vs_tef_%s_2024.csv' % args.gtx),
                parse_dates=['t0'])
R = R.dropna(subset=[args.res]).reset_index(drop=True)
edges = R[args.res].quantile([1 / 3, 2 / 3]).to_numpy()
R['terc'] = np.where(R[args.res] <= edges[0], 'low', np.where(R[args.res] <= edges[1], 'mid', 'high'))
TERC = ['low', 'mid', 'high']
TCOL = {'low': '#0072B2', 'mid': '#999999', 'high': '#D55E00'}
print('%s: n %d, tercile edges %.2f / %.2f d' % (args.res, len(R), *edges))

# ------------------------------------------------------------------ STEP 2 ---
H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
H['drho'] = H[['drho_pc_cp', 'drho_pc_lj', 'drho_pc_lp']].mean(axis=1)
H['tau_mag'] = np.hypot(H['tau_ew'], H['tau_ns'])
DF = pd.read_csv(D / '20261229_pc_daily_forcing_ts' / 'daily_forcing.csv', index_col=0, parse_dates=True)
LB = pd.read_csv(D / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)
DAY = pd.concat([DF[['shflux_mean']], LB[['Q_3riv', 'dsdx', 'Ssurf_sp_mid']]], axis=1)

HV = ['drho', 'tau_al', 'tau_cr', 'tau_mag', 'D2', 'D1', 'Tair']
DV = ['shflux_mean', 'Q_3riv', 'dsdx', 'Ssurf_sp_mid']
for i, t0 in enumerate(R['t0']):
    t1 = t0 + pd.Timedelta(days=args.win)
    h = H.loc[(H.index >= t0) & (H.index < t1), HV].mean()
    d = DAY.loc[(DAY.index >= t0.normalize()) & (DAY.index < t1), DV].mean()
    for v in HV:
        R.loc[i, v] = h[v]
    for v in DV:
        R.loc[i, v] = d[v]
R['month'] = R['t0'].dt.month

LAB = {'drho': r'$\Delta\rho$ bottom-top [kg m$^{-3}$]',
       'tau_al': r'$\tau_{al}$ (+ up-cove) [Pa]',
       'tau_cr': r'$\tau_{cr}$ [Pa]',
       'tau_mag': r'|$\tau$| [Pa]',
       'D2': 'D2 semidiurnal envelope',
       'D1': 'D1 diurnal envelope',
       'Tair': r'T$_{air}$ [$^\circ$C]',
       'shflux_mean': r'net surface heat flux [W m$^{-2}$]',
       'Q_3riv': r'3-river flow [m$^3$ s$^{-1}$]',
       'dsdx': r'SP-head ds/dx [g kg$^{-1}$ km$^{-1}$]',
       'Ssurf_sp_mid': 'sp_mid surface S [g/kg]'}
VARS = HV + DV

# ------------------------------------------------------------------ STEP 3 ---
rows = []
for v in [args.res] + VARS:
    r = {'var': v, 'r_with_res': R[[args.res, v]].corr().iloc[0, 1]}
    for k in TERC:
        x = R.loc[R.terc == k, v]
        r[k + '_med'] = x.median()
        r[k + '_q25'] = x.quantile(.25)
        r[k + '_q75'] = x.quantile(.75)
    rows.append(r)
T = pd.DataFrame(rows)
mon = pd.crosstab(R['month'], R['terc'])[TERC]
T.to_csv(out_dir / ('terciles_%s.csv' % tag), index=False, float_format='%.4g')
mon.to_csv(out_dir / ('months_%s.csv' % tag))
R.to_csv(out_dir / ('releases_%s.csv' % tag), index=False, float_format='%.5g')
pd.set_option('display.width', 200)
print(T[['var', 'r_with_res', 'low_med', 'mid_med', 'high_med']].to_string(index=False, float_format='%.3g'))
print(mon.T.to_string())

fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(5, 4, height_ratios=[1.1, 1, 1, 1, 1], hspace=.55, wspace=.35, top=.93)
ax = fig.add_subplot(gs[0, :3])
for k in TERC:
    m = R.terc == k
    ax.scatter(R.loc[m, 't0'], R.loc[m, args.res], s=14, c=TCOL[k], label='%s (n %d)' % (k, m.sum()))
for e in edges:
    ax.axhline(e, color='k', lw=.6, ls='--')
ax.set_ylabel('%s [d]' % args.res)
ax.set_title('pc_lj residence, 2024 - year-wide terciles (edges %.2f / %.2f d)' % tuple(edges), loc='left')
ax.legend(fontsize=8, ncol=3, frameon=False)
ax.grid(alpha=.3)

ax = fig.add_subplot(gs[0, 3])
mf = mon.div(mon.sum(axis=0), axis=1)
bot = np.zeros(len(TERC))
cm = plt.get_cmap('twilight', 13)
for mth in mf.index:
    ax.bar(TERC, mf.loc[mth].to_numpy(), bottom=bot, color=cm(mth), edgecolor='w', lw=.3)
    for j, k in enumerate(TERC):
        if mf.loc[mth, k] > .07:
            ax.text(j, bot[j] + mf.loc[mth, k] / 2, pd.Timestamp(2024, mth, 1).strftime('%b'),
                    ha='center', va='center', fontsize=7, color='w' if mth in (4, 5, 6, 7, 8, 9) else 'k')
    bot += mf.loc[mth].to_numpy()
ax.set_ylabel('share of releases')
ax.set_title('months in each tercile', loc='left')

for n, v in enumerate(VARS):
    ax = fig.add_subplot(gs[1 + n // 4, n % 4])
    data = [R.loc[R.terc == k, v].dropna() for k in TERC]
    bp = ax.boxplot(data, widths=.55, showfliers=False, patch_artist=True, medianprops={'color': 'k'})
    for b, k in zip(bp['boxes'], TERC):
        b.set_facecolor(TCOL[k])
        b.set_alpha(.35)
    for j, (x, k) in enumerate(zip(data, TERC)):
        ax.scatter(j + 1 + np.random.uniform(-.18, .18, len(x)), x, s=5, c=TCOL[k], alpha=.7)
    ax.set_xticks([1, 2, 3], TERC)
    ax.set_title('%s\nr = %+.2f' % (LAB[v], T.set_index('var').loc[v, 'r_with_res']), fontsize=9, loc='left')
    ax.grid(alpha=.3, axis='y')
    if v in ('tau_al', 'tau_cr', 'shflux_mean'):
        ax.axhline(0, color='k', lw=.6)

fig.suptitle('Conditions over the first %g d after release, by pc_lj residence tercile (%s, %s)'
             % (args.win, args.res, args.gtx), y=.995)
fig.savefig(out_dir / ('residence_terciles_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
