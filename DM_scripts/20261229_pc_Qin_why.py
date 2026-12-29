"""
WHY is Penn Cove Qin (Eulerian and TEF, pc_lp and pc_lj) higher in high river flow?  Mac only, wb1_t0_xn11abbur00.

Candidates, each Godin-filtered and sampled daily at 12:30 like the Qin table (20261229_pc_Qin_flowclass.py):
  NOTE the 0-20 m MEAN of (pc_lp - pc_cp) is ~0 in every class: the mouth is lighter at the surface and denser
      below, and the two cancel. So the cove index is the SHEARED pressure (P_shear below), not the mean difference.
  HORIZONTAL density difference  sigma0 averaged over the same depth bins below the moving surface at each section
      (pc_cp, pc_lj, pc_lp, sp_mid; extractions_avg salt/temp, TEOS-10), so sections of different depth are compared
      level by level. Index: 0-20 m mean of (outer - inner) sigma0, for pc_lp - pc_cp (along the cove) and
      sp_mid - pc_lp (Saratoga vs the mouth). + = denser seaward = the sense that drives bottom inflow.
      Baroclinic pressure profile dp(z) = g int_0^z d_rho dz', shown minus its 0-20 m mean (the part that can drive
      an exchange once the surface slope has cancelled the depth mean).
  VERTICAL stratification  sigma0 (bottom 5 m) - (top 5 m) at pc_lp.
  TIDE  D1 and D2 envelopes (20261112_pc_ind_var_ts).   WIND  Saratoga-head along / cross stress (rotated, 329 deg).
ATTRIBUTION  daily multiple regression Qin = sum b_k x_k + c over the 2 years; the high - low flow difference is
      split into b_k (mean_high(x_k) - mean_low(x_k)); the remainder is what the drivers do not carry. Each driver's
      single-driver share is printed too (collinearity check).
      + Saratoga-head ds/dx (0-20 m, sp_mid -> skagit_sp, from 20261229_pc_lobe_drivers).
COLLAPSE TEST  Qin binned by each candidate, one line per flow class: lines that coincide = the candidate carries it.

OUTPUT LO_output/DM_outs/20261229_pc_Qin_why/
run 20261229_pc_Qin_why.py
"""
import gsw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun
from flow_seasons import FS_ORDER, FS_COL

GTAGEX = 'wb1_t0_xn11abbur00'
Ldir = Lfun.Lstart(gridname='wb1')
ex_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / 'extractions_avg_2024.01.01_2025.12.31'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_Qin_why'
out_dir.mkdir(parents=True, exist_ok=True)
DF = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261229_pc_Qin_flowclass' / 'daily_Qin.csv', index_col=0, parse_dates=True)
DD = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp', 'sp_mid']
ZB = np.array([0, 2, 5, 10, 15, 20])                        # depth bins below the moving surface [m]; pc_cp is ~19 m deep
ZC = 0.5 * (ZB[1:] + ZB[:-1])
G0 = 9.81

# ------------------------------------------------------------------ BLOCK 1: sigma0 in depth bins, Godin, daily
RHO = {}                                                    # sect -> (nd, nbin)
for sn in SECTS:
    X = xr.open_dataset(ex_dir / ('%s.nc' % sn))
    TH = pd.DatetimeIndex(X.time.values)
    lon, lat = -122.65, 48.22
    s, t = X.salt.values, X.temp.values
    SA = gsw.SA_from_SP(s, 0, lon, lat)
    r = gsw.sigma0(SA, gsw.CT_from_pt(SA, t))
    ok = np.isfinite(r) & (s > 0)
    dz = np.where(ok & np.isfinite(X.DZ.values), X.DZ.values, 0.0)
    dbot = np.cumsum(dz[:, ::-1, :], axis=1)[:, ::-1, :]
    dtop = dbot - dz
    r = np.where(ok, r, 0.0)
    out = np.full((len(DF), len(ZC)), np.nan)
    i12 = TH.hour == 12
    for k in range(len(ZC)):
        ov = np.clip(np.minimum(dbot, ZB[k + 1]) - np.maximum(dtop, ZB[k]), 0, None) * X.dd.values[None, None, :]
        v = (r * ov).sum((1, 2)) / np.where(ov.sum((1, 2)) > 0, ov.sum((1, 2)), np.nan)
        out[:, k] = pd.Series(zfun.lowpass(v, f='godin')[i12], index=TH[i12].normalize()).reindex(DF.index).to_numpy()
    RHO[sn] = out
    up = (dtop < 5) & ok
    dbmax = dbot[:, :1, :]                                   # column depth
    lo = (dtop > dbmax - 5) & ok
    for nm, m in [('top5', up), ('bot5', lo)]:
        w = np.where(m, dz, 0) * X.dd.values[None, None, :]
        v = (r * w).sum((1, 2)) / w.sum((1, 2))
        DF['rho_%s_%s' % (nm, sn)] = pd.Series(zfun.lowpass(v, f='godin')[i12], index=TH[i12].normalize()).reindex(DF.index).to_numpy()
    print(sn, 'deepest bin with water: %d-%d m' % (ZB[np.flatnonzero(np.isfinite(out).any(0))[-1]], ZB[np.flatnonzero(np.isfinite(out).any(0))[-1] + 1]))
K20 = ZB[1:] <= 20
DZB = np.diff(ZB)
DF['drx_cove'] = np.nansum(((RHO['pc_lp'] - RHO['pc_cp']) * DZB)[:, K20], 1) / DZB[K20].sum()
# the depth-varying baroclinic push along the cove: dp(z) = g int_0^z (rho_pc_lp - rho_pc_cp) dz', evaluated at the
# bin centres, minus its 0-20 m mean; index = mean over 10-20 m minus mean over 0-10 m [Pa]
# (+ = pushes in at depth relative to the surface layer = the estuarine sense)
_d = RHO['pc_lp'] - RHO['pc_cp']
_dp = G0 * (np.cumsum(_d * DZB, 1) - 0.5 * _d * DZB)
_dp = _dp - (_dp * DZB).sum(1, keepdims=True) / DZB.sum()
_lo, _up = ZC > 10, ZC < 10
DF['P_shear'] = (_dp[:, _lo] * DZB[_lo]).sum(1) / DZB[_lo].sum() - (_dp[:, _up] * DZB[_up]).sum(1) / DZB[_up].sum()
DF['drx_out'] = np.nansum(((RHO['sp_mid'] - RHO['pc_lp']) * DZB)[:, K20], 1) / DZB[K20].sum()
DF['strat_pc_lp'] = DF['rho_bot5_pc_lp'] - DF['rho_top5_pc_lp']
b = np.deg2rad(329.12)
DF['ta'] = DD.tau_ew * np.sin(b) + DD.tau_ns * np.cos(b)
DF['tx'] = DD.tau_ew * np.sin(b + np.pi / 2) + DD.tau_ns * np.cos(b + np.pi / 2)
DF['D1'], DF['D2'], DF['Q3'], DF['dsdx'] = DD.D1, DD.D2, DD.Q_3riv, DD.dsdx    # dsdx: Saratoga head, 0-20 m, sp_mid -> skagit_sp
DF.to_csv(out_dir / 'daily_why.csv')

# ------------------------------------------------------------------ BLOCK 2: profiles by flow class
fig, axs = plt.subplots(1, 4, figsize=(16, 5.5), sharey=True, layout='constrained')
for cl in FS_ORDER:
    m = (DF.fc == cl).to_numpy()
    ls = {'high flow': '-', 'moderate flow': '--', 'low flow': ':'}[cl]
    for sn, c_ in zip(SECTS, ['#CC79A7', '#009E73', 'k', '#0072B2']):
        if cl != 'moderate flow':
            axs[0].plot(np.nanmean(RHO[sn][m], 0), ZC, ls, c=c_, lw=1.6, marker='o', ms=3, label='%s, %s' % (sn, cl))
    for j, (a, bb) in enumerate([('pc_lp', 'pc_cp'), ('sp_mid', 'pc_lp')]):
        d = np.nanmean((RHO[a] - RHO[bb])[m], 0)
        axs[1 + j].plot(d, ZC, '-o', c=FS_COL[cl], ms=3, lw=2, label=cl)
    d = np.nanmean((RHO['pc_lp'] - RHO['pc_cp'])[m], 0)
    dp = G0 * (np.cumsum(d * DZB) - 0.5 * d * DZB)           # Pa at the bin centres
    dp = dp - (dp * DZB).sum() / DZB.sum()
    axs[3].plot(dp, ZC, '-o', c=FS_COL[cl], ms=3, lw=2, label='%s (index %.1f Pa)' % (cl, DF.P_shear[m].mean()))
axs[0].set_xlabel(r'$\sigma_0$ [kg/m3]')
axs[0].set_title('density by depth (high solid, low dotted)', fontsize=9)
axs[0].legend(fontsize=6.5)
axs[1].set_title('pc_lp - pc_cp (mouth - inner)', fontsize=9)
axs[2].set_title('sp_mid - pc_lp (Saratoga - mouth)', fontsize=9)
for ax in axs[1:3]:
    ax.set_xlabel(r'$\Delta\sigma_0$ [kg/m3], + denser seaward')
axs[3].set_xlabel('Pa, minus 0-20 m mean\nindex = (10-20 m) - (0-10 m)')
axs[3].set_title('baroclinic pressure difference pc_lp - pc_cp\n(+ pushes INTO the cove)', fontsize=9)
for ax in axs:
    ax.axvline(0, c='k', lw=0.5)
    ax.grid(alpha=0.3)
axs[1].legend(fontsize=8)
axs[0].set_ylabel('depth below surface [m]')
axs[0].set_ylim(20, 0)
axs[0].set_xlim(17, 24)
axs[3].legend(fontsize=7)
fig.suptitle('Flow-class mean density structure (Godin, daily, 2024-2025)', fontsize=10)
fig.savefig(out_dir / 'density_profiles.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ BLOCK 3 + 4: drivers by class, attribution
DRV = [('dsdx', 'ds/dx Saratoga head'), ('P_shear', 'sheared pressure\npc_lp-pc_cp'), ('drx_out', r'$\Delta\rho_x$ sp_mid-pc_lp'), ('strat_pc_lp', r'$\Delta\rho_z$ pc_lp'),
       ('D1', 'D1'), ('D2', 'D2'), ('ta', r'$\tau$ along SP'), ('tx', r'$\tau$ cross SP')]
YV = [('pc_lp_Qin_eul', 'pc_lp Eulerian'), ('pc_lp_Qin_tef', 'pc_lp TEF'), ('pc_lj_Qin_eul', 'pc_lj Eulerian'), ('pc_lj_Qin_tef', 'pc_lj TEF')]
H, L = (DF.fc == 'high flow').to_numpy(), (DF.fc == 'low flow').to_numpy()
cm = DF.groupby('fc')[[d for d, _ in DRV] + [y for y, _ in YV] + ['Q3']].mean().loc[FS_ORDER].T
print(cm.round(3))
rows = []
fig, axs = plt.subplots(1, 4, figsize=(17, 4.8), layout='constrained')
for ax, (y, ylab) in zip(axs, YV):
    d = DF[[x for x, _ in DRV] + [y]].dropna()
    A = np.column_stack([d[[x for x, _ in DRV]].to_numpy(), np.ones(len(d))])
    bb, *_ = np.linalg.lstsq(A, d[y].to_numpy(), rcond=None)
    r2 = 1 - np.var(d[y] - A @ bb) / np.var(d[y])
    dobs = DF[y][H].mean() - DF[y][L].mean()
    contrib = [bb[k] * (DF[x][H].mean() - DF[x][L].mean()) for k, (x, _) in enumerate(DRV)]
    single = []
    for x, _ in DRV:
        A1 = np.column_stack([d[x], np.ones(len(d))])
        b1 = np.linalg.lstsq(A1, d[y].to_numpy(), rcond=None)[0][0]
        single.append(b1 * (DF[x][H].mean() - DF[x][L].mean()))
    for k, (x, lab) in enumerate(DRV):
        rows.append({'Qin': y, 'driver': x, 'coef': bb[k], 'contrib_multi': contrib[k], 'contrib_single': single[k], 'obs_H_minus_L': dobs, 'R2': r2})
    labs = [lab for _, lab in DRV] + ['not carried']
    vals = contrib + [dobs - sum(contrib)]
    cols = ['k', '#0072B2', '#56B4E9', '#009E73', '#E69F00', '#F0E442', '#D55E00', '#CC79A7', '0.6']
    ax.barh(range(len(vals)), vals, color=cols, edgecolor='k', lw=0.3)
    ax.plot(single, range(len(DRV)), 'k|', ms=12, mew=2, label='single-driver regression')
    ax.axvline(0, c='k', lw=0.6)
    ax.set_yticks(range(len(vals)), labs, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlabel('share of high - low flow Qin [m3/s]')
    ax.set_title('%s Qin: high - low = %+.0f m3/s\nmultiple regression, daily R$^2$ %.2f' % (ylab, dobs, r2), fontsize=9)
axs[0].legend(fontsize=7, loc='lower right')
fig.suptitle('What carries the high- vs low-flow difference in Qin?  bars: b_k x (mean_high - mean_low) of each driver from one '
             'multiple regression; | = that driver alone', fontsize=10)
fig.savefig(out_dir / 'attribution.png', dpi=200, transparent=True)
plt.close(fig)
AT = pd.DataFrame(rows)

# ------------------------------------------------------------------ BLOCK 5: collapse test
# if a driver carries the flow-class difference, Qin binned by that driver is the same in every class
CB = {'dsdx': ([0, 0.05, 0.075, 0.1, 0.13, 0.17, 0.4], 'ds/dx Saratoga head, 0-20 m [g/kg/km]'),
      'strat_pc_lp': ([0, 1.5, 2.5, 3.5, 5, 8, 20], r'$\Delta\rho_z$ pc_lp, bottom 5 m - top 5 m [kg/m3]'),
      'P_shear': ([-10, -1, 0, 1, 2, 4, 20], 'sheared pressure pc_lp - pc_cp [Pa]')}
fig, axs = plt.subplots(len(CB), 4, figsize=(17, 11), layout='constrained')
for i, (x, (bins, xl)) in enumerate(CB.items()):
    for j, (y, ylab) in enumerate(YV):
        ax = axs[i, j]
        for cl in FS_ORDER:
            d = DF[DF.fc == cl]
            g = d.groupby(pd.cut(d[x], bins), observed=False)
            mx, my, n = g[x].mean(), g[y].mean(), g[y].size()
            ok = n >= 5
            ax.plot(mx[ok], my[ok], '-o', c=FS_COL[cl], ms=4, lw=1.8, label=cl)
            ax.scatter(d[x], d[y], s=2, c=FS_COL[cl], alpha=0.25, lw=0)
        ax.set_ylim(np.nanpercentile(DF[y], 1) * 0.8, np.nanpercentile(DF[y], 99) * 1.05)
        ax.set_xlim(bins[0] if x != 'P_shear' else -6, np.nanpercentile(DF[x], 99.5))
        ax.grid(alpha=0.3)
        ax.set_xlabel(xl, fontsize=8)
        if i == 0:
            ax.set_title('%s Qin [m3/s]' % ylab, fontsize=9)
axs[0, 0].legend(fontsize=8)
fig.suptitle('Collapse test: Qin vs each candidate, by flow class (dots = days; lines = bin means, >= 5 days). '
             'Lines that fall on top of each other = that driver carries the class difference', fontsize=10)
fig.savefig(out_dir / 'collapse.png', dpi=200, transparent=True)
plt.close(fig)
AT.to_csv(out_dir / 'attribution.csv', index=False)
with pd.option_context('display.width', 250, 'display.precision', 1):
    print(AT.pivot_table(index='driver', columns='Qin', values='contrib_multi').loc[[x for x, _ in DRV]])
    print(AT.pivot_table(index='driver', columns='Qin', values='contrib_single').loc[[x for x, _ in DRV]])
    print(AT.groupby('Qin')[['obs_H_minus_L', 'R2']].first())
    print(DF[[x for x, _ in DRV] + ['Q3']].corr().round(2))
print('saved to', out_dir)
