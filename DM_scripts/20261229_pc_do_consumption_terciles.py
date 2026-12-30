"""
Penn Cove DO consumption terciles (2024): what do conditions look like on the days the cove
uses the most oxygen? Built like 20261229_pc_lj_residence_terciles.py.

STEP 1  consumption = nitrification + remineralization + SOD below 10 m (-zb), per volume
        [mmol m-3 d-1], daily (Godin, 12:30), from 20261229_pc_do_consumption_ts/consumption_daily.csv.
        Raw (not deseasoned) year-wide terciles over 2024, separately for each region:
            cove  = pc_cp_m + pc_cp_p + pc_lp_m (west of pc_lp)
            inner = pc_cp_m (west of pc_cp)
        -metric storage: split instead on the DO storage term below -zb, d/dt of the O2 content
        below z = -zb per volume [mmol m-3 d-1] (Godin, daily, from the same segment pickles);
        low = fastest DO loss, high = fastest DO gain. Extra panels: the budget terms below -zb
        (consumption, physical supply = lateral + vertical + river, photosynthesis) and DO below -zb.
        Outputs then start with storage_ instead of consumption_.
STEP 2  conditions per day = mean over the -win days ending on that day (default 1 = same day):
            hourly  (20261112_pc_ind_var_ts/ind_var_ts.p): drho, tau_al, tau_cr, |tau|, D2, D1, Tair
            daily   (20261229_pc_daily_forcing_ts/daily_forcing.csv): net surface heat flux
                    (20261229_pc_lobe_drivers/daily_ztop20_zsal20_mid.csv): 3-river flow,
                    Saratoga-head ds/dx, sp_mid surface salinity
        plus
            photosynthesis  whole column of the same region, mean over the -plag days ending on
                            that day (default 7: SOD in fennel.h is sinking detritus from earlier
                            production), per volume of the region [mmol m-3 d-1]
            temp, Chl, NO3, NH4   region volume means from the tef2 segments file (whole column,
                            daily mean)
            swrad           surface shortwave over the pc region (20260806_wind/wind_hourly_atm00
                            pickle, the forcing the model used), mean over the same -plag window as
                            photosynthesis
            upper-layer     if DM_outs/20261229_pc_nut_light_layers/<gtx>/nutlight_<year>.01.01_<year>.12.31.nc
                            exists (apogee, 20261229_pc_nut_light_layers.py): NO3, NH4 above 10 m (same
                            day) and underwater PAR, light limitation fI, nutrient limitation
                            LNO3 + LNH4 above 10 m (prior -plag days), region volume-weighted
            residence       pc_lj never-left e-fold of the E/F releases starting that day
                            (20261217_pc_lj_retention_vs_tef), linearly interpolated over days
                            without a release
STEP 3  table (median + IQR per tercile, r with consumption) and one figure per region:
        time series coloured by tercile, box + strip per condition, month make-up of each tercile

python 20261229_pc_do_consumption_terciles.py
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-zb', type=float, default=10.0, help='consumption below this depth [m]')
p.add_argument('-win', type=int, default=1, help='forcing window ending on the day [d]')
p.add_argument('-plag', type=int, default=7, help='photosynthesis window ending on the day [d]')
p.add_argument('-year', type=int, default=2024)
p.add_argument('-metric', default='cons', choices=['cons', 'storage'], help='what the terciles split on')
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_do_consumption_terciles'
Lfun.make_dir(out_dir)
tag = 'Z%g_win%dd_plag%dd_%d' % (args.zb, args.win, args.plag, args.year)
MET_ = args.metric
PRE = {'cons': 'consumption', 'storage': 'storage'}[MET_]
MLAB = {'cons': 'consumption below %g m\n[mmol m$^{-3}$ d$^{-1}$]' % args.zb,
        'storage': 'DO storage below %g m\n[mmol m$^{-3}$ d$^{-1}$]' % args.zb}[MET_]

REG = {'cove': ['pc_cp_m', 'pc_cp_p', 'pc_lp_m'], 'inner': ['pc_cp_m']}
RLAB = {'cove': 'Penn Cove (west of pc_lp)', 'inner': 'inner cove (west of pc_cp)'}
TERC = ['low', 'mid', 'high']
TCOL = {'low': '#0072B2', 'mid': '#999999', 'high': '#D55E00'}
yr = str(args.year)

# ------------------------------------------------------------------ inputs ---
C = pd.read_csv(D / '20261229_pc_do_consumption_ts' / 'consumption_daily.csv', index_col=0, parse_dates=True)

H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
H['drho'] = H[['drho_pc_cp', 'drho_pc_lj', 'drho_pc_lp']].mean(axis=1)
H['tau_mag'] = np.hypot(H['tau_ew'], H['tau_ns'])
HV = ['drho', 'tau_al', 'tau_cr', 'tau_mag', 'D2', 'D1', 'Tair']
Hd = H[HV].resample('D').mean()

DF = pd.read_csv(D / '20261229_pc_daily_forcing_ts' / 'daily_forcing.csv', index_col=0, parse_dates=True)
LB = pd.read_csv(D / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)
DV = ['shflux_mean', 'Q_3riv', 'dsdx', 'Ssurf_sp_mid']
DAY = pd.concat([Hd, DF[['shflux_mean']], LB[['Q_3riv', 'dsdx', 'Ssurf_sp_mid']]], axis=1)
DAY.index = DAY.index.normalize()
DAY = DAY.rolling(args.win, min_periods=1).mean()

# segment volume means of temp and Chl (whole column), hourly -> daily
sg = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2' /
                     'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
# whole-column photosynthesis per segment (daily Godin) for the lagged production term
seg_all = {s: pickle.load(open(D / '20261228_do_zbudget_segments' / ('daily_%s.p' % s), 'rb'))
           for s in ['pc_cp_m', 'pc_cp_p', 'pc_lp_m']}
seg_daily = {s: seg_all[s][0.0] for s in seg_all}

# surface shortwave over Penn Cove (hourly forcing) -> daily, then the -plag-day window
MET = pickle.load(open(D / '20260806_wind' / 'wind_hourly_atm00_2024.01.01_2025.12.31.p', 'rb'))['M']
SW = MET['swrad_pc'].resample('D').mean().rolling(args.plag, min_periods=args.plag).mean()

# upper-layer nutrients + underwater light (apogee extraction), optional
nl_fn = D / '20261229_pc_nut_light_layers' / args.gtx / ('nutlight_%d.01.01_%d.12.31.nc' % (args.year, args.year))
NL = xr.open_dataset(nl_fn).sel(layer='up') if nl_fn.exists() else None
print('upper-layer nutrients/light: ' + ('found' if NL is not None else 'not found (%s)' % nl_fn.name))

# pc_lj residence per release -> daily
R = pd.read_csv(D / '20261217_pc_lj_retention_vs_tef' / ('pc_lj_retention_vs_tef_%s_2024.csv' % args.gtx),
                parse_dates=['t0'])
res = R.groupby(R['t0'].dt.normalize())['never_efold_all'].mean()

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
       'Ssurf_sp_mid': 'sp_mid surface S [g/kg]',
       'photo': 'photosynthesis, prior %d d [mmol m$^{-3}$ d$^{-1}$]' % args.plag,
       'temp': r'region water T [$^\circ$C]',
       'chl': r'region Chl [mg m$^{-3}$]',
       'swrad': 'surface shortwave, prior %d d [W m$^{-2}$]' % args.plag,
       'NO3': r'region NO$_3$ [mmol m$^{-3}$]',
       'NH4': r'region NH$_4$ [mmol m$^{-3}$]',
       'res': 'pc_lj residence (never-left e-fold) [d]',
       'cons': 'consumption below %g m [mmol m$^{-3}$ d$^{-1}$]' % args.zb,
       'supply': 'physical supply below %g m [mmol m$^{-3}$ d$^{-1}$]' % args.zb,
       'photo_b': 'photosynthesis below %g m [mmol m$^{-3}$ d$^{-1}$]' % args.zb,
       'DO_b': 'DO below %g m [mg L$^{-1}$]' % args.zb,
       'NO3_up': r'NO$_3$ above 10 m [mmol m$^{-3}$]',
       'NH4_up': r'NH$_4$ above 10 m [mmol m$^{-3}$]',
       'PAR_up': 'PAR above 10 m, prior %d d [W m$^{-2}$]' % args.plag,
       'fI_up': 'light limitation above 10 m, prior %d d' % args.plag,
       'LN_up': 'nutrient limitation above 10 m, prior %d d' % args.plag}
VARS = HV + DV + ['photo', 'swrad', 'temp', 'chl', 'NO3', 'NH4', 'res']
if NL is not None:
    VARS += ['NO3_up', 'NH4_up', 'PAR_up', 'fI_up', 'LN_up']
if MET_ == 'storage':
    VARS = ['cons', 'supply', 'photo_b', 'DO_b'] + VARS

pd.set_option('display.width', 220)
for reg, sl in REG.items():
    # -------------------------------------------------------------- STEP 1 ---
    c = C[(C.region == reg) & (C.Z == args.zb)].loc[yr]
    X = pd.DataFrame({'cons': c['rate'], 'SODshare': c['SOD'] / c['total'], 'DO': c['DO']})
    X.index = X.index.normalize()
    if MET_ == 'storage':
        zb = [seg_all[s][args.zb] for s in sl]
        Vb = sum(d['V'] for d in zb)
        b = lambda col: (sum(d[col] for d in zb) * 86400 / Vb)
        B = pd.DataFrame({'storage': b('storage'), 'supply': b('lat') + b('riv') + b('vert'),
                          'photo_b': b('photo'), 'DO_b': sum(d['DO'] * d['V'] for d in zb) / Vb})
        B.index = B.index.normalize()
        X = X.join(B)
    edges = X[MET_].quantile([1 / 3, 2 / 3]).to_numpy()
    X['terc'] = np.where(X[MET_] <= edges[0], 'low', np.where(X[MET_] <= edges[1], 'mid', 'high'))

    # -------------------------------------------------------------- STEP 2 ---
    X = X.join(DAY[HV + DV])
    V0 = sum(seg_daily[s]['V'] for s in sl)
    ph = sum(seg_daily[s]['photo'] for s in sl) * 86400 / V0          # mmol m-3 d-1, whole column
    ph.index = ph.index.normalize()
    X['photo'] = ph.rolling(args.plag, min_periods=args.plag).mean().reindex(X.index)
    vol = sg.volume.sel(seg=sl)
    X['swrad'] = SW.reindex(X.index)
    for v, nm in [('temp', 'temp'), ('chl', 'chlorophyll'), ('NO3', 'NO3'), ('NH4', 'NH4')]:
        s = ((sg[nm].sel(seg=sl) * vol).sum('seg') / vol.sum('seg')).to_series()
        X[v] = s.resample('D').mean().reindex(X.index)
    if NL is not None:
        nv = NL.V.sel(seg=sl)
        m = lambda x: ((x.sel(seg=sl) * nv).sum('seg') / nv.sum('seg')).to_series().resample('D').mean()
        for v in ['NO3', 'NH4']:
            X[v + '_up'] = m(NL[v]).reindex(X.index)
        for v, x in [('PAR', NL.PAR), ('fI', NL.fI), ('LN', NL.LNO3 + NL.LNH4)]:
            X[v + '_up'] = m(x).rolling(args.plag, min_periods=args.plag).mean().reindex(X.index)
    X['res'] = res.reindex(res.index.union(X.index)).interpolate('time', limit_area='inside').reindex(X.index)
    X['month'] = X.index.month

    # -------------------------------------------------------------- STEP 3 ---
    rows = []
    for v in [MET_] + [v for v in VARS if v != MET_]:
        r = {'var': v, 'r_with_metric': X[[MET_, v]].corr().iloc[0, 1]}
        for k in TERC:
            x = X.loc[X.terc == k, v]
            r[k + '_med'] = x.median()
            r[k + '_q25'] = x.quantile(.25)
            r[k + '_q75'] = x.quantile(.75)
        rows.append(r)
    T = pd.DataFrame(rows)
    mon = pd.crosstab(X['month'], X['terc']).reindex(columns=TERC, fill_value=0)
    T.to_csv(out_dir / ('%s_terciles_%s_%s.csv' % (PRE, reg, tag)), index=False, float_format='%.4g')
    mon.to_csv(out_dir / ('%s_months_%s_%s.csv' % (PRE, reg, tag)))
    X.to_csv(out_dir / ('%s_days_%s_%s.csv' % (PRE, reg, tag)), float_format='%.5g')
    print('\n==== %s: n %d, tercile edges %.2f / %.2f mmol m-3 d-1' % (reg, len(X), *edges))
    print(T[['var', 'r_with_metric', 'low_med', 'mid_med', 'high_med']].to_string(index=False, float_format='%.3g'))
    print(mon.T.to_string())

    nrow = 1 + int(np.ceil(len(VARS) / 4))
    fig = plt.figure(figsize=(14, 2.7 * nrow))
    gs = fig.add_gridspec(nrow, 4, height_ratios=[1.1] + [1] * (nrow - 1), hspace=.6, wspace=.35, top=.94)
    ax = fig.add_subplot(gs[0, :3])
    for k in TERC:
        m = X.terc == k
        ax.scatter(X.index[m], X.loc[m, MET_], s=10, c=TCOL[k], label='%s (n %d)' % (k, m.sum()))
    for e in edges:
        ax.axhline(e, color='k', lw=.6, ls='--')
    ax.set_ylabel(MLAB)
    if MET_ == 'storage':
        ax.axhline(0, color='k', lw=.8)
    ax.set_title('%s, %s - year-wide terciles (edges %.2f / %.2f)' % (RLAB[reg], yr, *edges), loc='left')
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
    ax.set_ylabel('share of days')
    ax.set_title('months in each tercile', loc='left')

    for n, v in enumerate(VARS):
        ax = fig.add_subplot(gs[1 + n // 4, n % 4])
        data = [X.loc[X.terc == k, v].dropna() for k in TERC]
        bp = ax.boxplot(data, widths=.55, showfliers=False, patch_artist=True, medianprops={'color': 'k'})
        for b, k in zip(bp['boxes'], TERC):
            b.set_facecolor(TCOL[k])
            b.set_alpha(.35)
        for j, (x, k) in enumerate(zip(data, TERC)):
            ax.scatter(j + 1 + np.random.uniform(-.18, .18, len(x)), x, s=4, c=TCOL[k], alpha=.6)
        ax.set_xticks([1, 2, 3], TERC)
        ax.set_title('%s\nr = %+.2f' % (LAB[v], T.set_index('var').loc[v, 'r_with_metric']), fontsize=9, loc='left')
        ax.grid(alpha=.3, axis='y')
        if v in ('tau_al', 'tau_cr', 'shflux_mean', 'supply'):
            ax.axhline(0, color='k', lw=.6)

    fig.suptitle('Conditions by DO-%s tercile (below %g m), %s; forcing window %d d, photosynthesis %d d (%s)'
                 % (PRE, args.zb, RLAB[reg], args.win, args.plag, args.gtx), y=.995)
    fig.savefig(out_dir / ('%s_terciles_%s_%s.png' % (PRE, reg, tag)), dpi=150, bbox_inches='tight',
                transparent=True)
    plt.close(fig)
print('saved', out_dir)
