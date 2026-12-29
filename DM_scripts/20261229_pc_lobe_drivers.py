"""
Does FRESHWATER (and WIND) change the Saratoga Passage head flow in a way that forces Penn Cove's lateral LOBE
(in on the north, out on the south) more or less?  Mac only, wb1_t0_xn11abbur00 2024-2025, daily subtidal.

THE CHAIN TESTED   freshwater -> Saratoga head (salinity, ds/dx, stratification, flow past the cove) -> lobe;
                   wind -> each link.
LOBE (pc_lp, and pc_lj)  residual = Godin-filtered q and area per face-cell, THEN split (so this is the residual
    lobe, not the tidal sloshing that |hourly lateral| also counts; the 20260818 script did the reverse):
        u = q / A, + INTO the cove
        depth-uniform lateral   q'_p = Q_p - Q_net A_p / A        (each face's column transport about the mean)
        baroclinic lateral      u_bc = u - <u>_z(p) - <u - <u>_z>_p(z)   (zero depth mean per face, zero width mean
                                per level: the lateral structure of the shear only), as 20260818_pc_lateral_baroclinic
    SIGNED by the sign of each face's (cell's) own 2-year mean pattern, so a reversed lobe goes negative:
        Q_DU = 0.5  sum_p sign(mean q'_p) q'_p          (= 20260818 QLAT when the pattern matches its mean)
        Q_BC = 0.25 sum_zp sign(mean u_bc) u_bc A       (= 20260818 QLAT_BC likewise)
SARATOGA FLOW (stand-in until a mouth section exists): sp_mid WEST half (the Whidbey / Penn Cove side) and EAST half,
    residual transport in the top ZTOP m and below, + north. Top layer = fraction of each s-cell above ZTOP m below
    the moving surface, every hour, before filtering.
FRESHWATER   Skagit and Skagit + Stillaguamish + Snohomish daily flow (model forcing, USGS-filled);
             Godin surface (top s-layer, width-weighted) salinity at sp_mid and skagit_sp (tef2 strat file).
ds/dx        salinity AVERAGED over 0 - ZSAL m below the moving surface (default 20 m), each s-cell weighted by
             its overlap with that layer x face width (skagit_sp is <= 20 m deep, so there it is the whole
             section); ds/dx = (S_sp_mid - S_skagit_sp) / L, L = length of the along-channel path through the
             head's WATER cells (sp_head_path.py: -path mid = mid-channel, 13.7 km; thalweg 12.3 km), replacing
             the 11.7 km straight centroid line, which crossed land. + = saltier toward sp_mid. Godin, daily.
STRAT        Godin delta sigma0 bottom - top at sp_mid, skagit_sp (TEOS-10 from the tef2 strat file) and Penn Cove
             (drho_pc_lp from 20261112_pc_ind_var_ts, hourly, Godin here).
WIND         the stress ROMS applied (20261112_pc_ind_var_ts.p, already hourly): cove tau_al (+ up-cove), tau_cr
             (+ toward the north shore); Saratoga head (segment pc_lp_p) tau_ew (+ east), tau_ns (+ north). Godin.
DAILY        every Godin series sampled at 12:30 UTC (the tef2 hh:30 clock; ind_var_ts hh:00 values are interpolated
             onto it, a 30 min shift that a subtidal series cannot feel).

OUTPUT LO_output/DM_outs/20261229_pc_lobe_drivers/
run 20261229_pc_lobe_drivers.py [-ztop 20] [-zsal 20] [-path mid|thalweg]
"""
import argparse

import gsw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

parser = argparse.ArgumentParser()
parser.add_argument('-ztop', default=20.0, type=float)   # Saratoga top layer: 0 - ztop m below the surface
parser.add_argument('-zsal', default=20.0, type=float)   # ds/dx salinities = mean over 0 - zsal m below the surface
parser.add_argument('-path', default='mid', choices=['mid', 'thalweg'])   # along-channel path for ds/dx (sp_head_path.py)
args = parser.parse_args()
ZTOP, ZSAL, PATH = args.ztop, args.zsal, args.path
TAG = 'ztop%g_zsal%g_%s' % (ZTOP, ZSAL, PATH)

GTAGEX = 'wb1_t0_xn11abbur00'
Ldir = Lfun.Lstart(gridname='wb1')
tef_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2'
ex_dir = tef_dir / 'extractions_avg_2024.01.01_2025.12.31'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_drivers'
out_dir.mkdir(parents=True, exist_ok=True)
ST = xr.open_dataset(tef_dir / 'structure_2024.01.01_2025.12.31_wb1_pc1.nc')


def godin(a):
    return zfun.lowpass(np.asarray(a, dtype=float), f='godin')


def depth_below_surface(DZ):
    """(t, z, p) top and bottom depth below the moving surface of each s-cell; layer 0 is the bottom"""
    dz = np.where(np.isfinite(DZ), DZ, 0.0)
    dbot = np.cumsum(dz[:, ::-1, :], axis=1)[:, ::-1, :]
    return dbot - dz, dbot, dz


# ------------------------------------------------------------------ STEP 1a: hourly -> Godin -> daily at 12:30
X0 = xr.open_dataset(ex_dir / 'pc_lp.nc')
TH = pd.DatetimeIndex(X0.time.values)                       # hh:30, 17544 h
iday = np.flatnonzero((TH.hour == 12))                     # 12:30 every day
TD = TH[iday]
iday = iday[np.isfinite(godin(np.ones(len(TH)))[iday])]    # drop the Godin NaN ends
TD = TH[iday]
DF = pd.DataFrame(index=TD.normalize())
print('daily samples: %d (%s .. %s)' % (len(TD), TD[0].date(), TD[-1].date()))


def flood_sign(sect):
    """+1 if tef2 + is the flood direction (corr of Q with d zeta / dt), as the 20261111 scripts"""
    X = xr.open_dataset(ex_dir / ('%s.nc' % sect))
    Q = np.nansum(X.q.values, axis=(1, 2))
    return np.sign(np.corrcoef(Q, np.gradient(np.nanmean(X.zeta.values, 1)))[0, 1])


# --- the LOBE at pc_lp and pc_lj (+ into the cove)
LOBE_MEAN = {}
for sect in ['pc_lp', 'pc_lj']:
    X = xr.open_dataset(ex_dir / ('%s.nc' % sect))
    sgn = flood_sign(sect)                                  # pc_lp, pc_lj: flood = into the cove
    q = sgn * X.q.values
    A = X.DZ.values * X.dd.values[None, None, :]
    q, A = np.where(np.isfinite(q), q, 0.0), np.where(np.isfinite(A), A, 0.0)
    q, A = godin(q)[iday], godin(A)[iday]                   # residual field, daily (nd, z, p)
    u = q / A
    Qp, Ap = q.sum(1), A.sum(1)
    Qn = Qp.sum(1)
    qlat = Qp - Qn[:, None] * Ap / Ap.sum(1, keepdims=True)  # depth-uniform lateral, per face
    ubc = u - (Qp / Ap)[:, None, :]
    ubc = ubc - ((ubc * A).sum(2) / A.sum(2))[:, :, None]  # baroclinic lateral, per cell
    s_du, s_bc = np.sign(qlat.mean(0)), np.sign((ubc * A).mean(0))
    DF[sect + '_Q_DU'] = 0.5 * (s_du[None] * qlat).sum(1)
    DF[sect + '_Q_BC'] = 0.25 * (s_bc[None] * ubc * A).sum((1, 2))
    DF[sect + '_QLAT_abs'] = 0.5 * np.abs(qlat).sum(1)       # unsigned, for comparison with 20260818
    DF[sect + '_QLAT_BC_abs'] = 0.25 * np.abs(ubc * A).sum((1, 2))
    LOBE_MEAN[sect] = {'qlat': qlat.mean(0), 'ubc': (ubc * A).mean(0) / A.mean(0), 'yc': None}
    print('%s: Q_DU %.0f (abs %.0f), Q_BC %.0f (abs %.0f) m3/s; Q_DU < 0 on %.1f%% of days, Q_BC < 0 on %.1f%%'
          % (sect, DF[sect + '_Q_DU'].mean(), DF[sect + '_QLAT_abs'].mean(), DF[sect + '_Q_BC'].mean(),
             DF[sect + '_QLAT_BC_abs'].mean(), 100 * (DF[sect + '_Q_DU'] < 0).mean(), 100 * (DF[sect + '_Q_BC'] < 0).mean()))
    del q, A, u, ubc

# --- SARATOGA flow at sp_mid, west and east halves, top ZTOP m and below (+ north)
X = xr.open_dataset(ex_dir / 'sp_mid.nc')
sgn = flood_sign('sp_mid')
q = sgn * X.q.values
q = np.where(np.isfinite(q), q, 0.0)
dtop, dbot, dz = depth_below_surface(X.DZ.values)
ftop = np.clip((ZTOP - dtop) / np.where(dz > 0, dz, 1.0), 0.0, 1.0)
lon, lat = ST['sp_mid_lon'].values, ST['sp_mid_lat'].values
yc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(lon) * 111.32 * np.cos(np.deg2rad(lat.mean())), np.diff(lat) * 110.57))])
WEST = yc < 0.5 * yc[-1]
for half, m in [('W', WEST), ('E', ~WEST)]:
    top = (ftop * q)[:, :, m].sum((1, 2))
    tot = q[:, :, m].sum((1, 2))
    DF['spmid_%s_top' % half] = godin(top)[iday]
    DF['spmid_%s_deep' % half] = godin(tot - top)[iday]
print('sp_mid west half = %d faces (%.1f km), east = %d' % (WEST.sum(), yc[WEST][-1] + 0.2, (~WEST).sum()))
del q, ftop, dtop, dbot, dz


# --- SALINITY averaged over 0 - ZSAL m below the moving surface -> ds/dx between sp_mid and skagit_sp
def salt_top_mean(sect, zd):
    """area-weighted salinity of the section's water within zd m of the surface (each s-cell weighted by
    its overlap with 0 - zd m x face width; faces shallower than zd count their whole column); hourly"""
    X = xr.open_dataset(ex_dir / ('%s.nc' % sect))
    s = X.salt.values.astype(float)
    dtop, dbot, dz = depth_below_surface(X.DZ.values)
    ov = np.clip(np.minimum(dbot, zd) - dtop, 0.0, None)    # m of each cell inside 0 - zd
    w = ov * X.dd.values[None, None, :]
    w[~np.isfinite(s) | (s == 0)] = 0.0                     # dry cell-hours
    return np.nansum(np.where(w > 0, s, 0.0) * w, (1, 2)) / w.sum((1, 2))


from sp_head_path import along_path
cen = {s_: (ST[s_ + '_lon'].values.mean(), ST[s_ + '_lat'].values.mean()) for s_ in ['sp_mid', 'skagit_sp']}   # for TEOS-10
L = along_path(PATH)[2]                                     # km along the water-cell path (sp_head_path.py)
DF['Stop_sp_mid'] = godin(salt_top_mean('sp_mid', ZSAL))[iday]
DF['Stop_skagit_sp'] = godin(salt_top_mean('skagit_sp', ZSAL))[iday]
DF['dsdx'] = (DF['Stop_sp_mid'] - DF['Stop_skagit_sp']) / L      # g/kg per km, + saltier toward sp_mid
print('ds/dx, 0-%g m mean salinity, %s path L = %.1f km: mean %.3f g/kg/km (S sp_mid %.2f, skagit_sp %.2f)'
      % (ZSAL, PATH, L, DF['dsdx'].mean(), DF['Stop_sp_mid'].mean(), DF['Stop_skagit_sp'].mean()))

# --- FRESHWATER, STRAT, WIND, TIDE
RV = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20260806_river_hydrographs' / 'daily_flow.csv', index_col=0, parse_dates=True)
DF['Q_skagit'] = RV['skagit'].reindex(DF.index).values
DF['Q_3riv'] = RV[['skagit', 'stillaguamish', 'snohomish']].sum(1).reindex(DF.index).values
S_ = xr.open_dataset(tef_dir / 'strat_2024.01.01_2025.12.31_wb1_pc1.nc')
assert (pd.DatetimeIndex(S_.time.values) == TH).all()
for sect in ['sp_mid', 'skagit_sp']:
    x = S_.sel(sect=sect)
    lo_, la_ = cen[sect]
    SAb, SAt = gsw.SA_from_SP(x.s_bot.values, 0, lo_, la_), gsw.SA_from_SP(x.s_top.values, 0, lo_, la_)
    dr = gsw.sigma0(SAb, gsw.CT_from_pt(SAb, x.t_bot.values)) - gsw.sigma0(SAt, gsw.CT_from_pt(SAt, x.t_top.values))
    DF['Ssurf_' + sect] = godin(x.s_top.values)[iday]
    DF['drho_' + sect] = godin(dr)[iday]
IV = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
for c in ['tau_al', 'tau_cr', 'tau_ew', 'tau_ns', 'drho_pc_lp', 'D2', 'D1']:
    x = IV[c].to_numpy(dtype=float)
    xg = x if c in ('D2', 'D1') else godin(x)              # D2 / D1 are tidal envelopes already; stress, drho hourly
    DF[c] = np.interp(TD.asi8, IV.index.asi8, xg)            # hh:00 -> hh:30
DF.to_csv(out_dir / ('daily_%s.csv' % TAG))
with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.precision', 3):
    print(DF.describe().T[['mean', 'std', 'min', 'max']])


# ------------------------------------------------------------------ STEP 2: figures
from scipy import stats

SH = {'storm': [11, 12, 1, 2], 'transition': [3, 4], 'freshet': [5, 6, 7], 'low flow': [8, 9, 10]}
HC = {'storm': '#0072B2', 'transition': '#009E73', 'freshet': '#E69F00', 'low flow': '#D55E00'}
DS5 = 'dsdx'
CHAIN = [('Ssurf_sp_mid', 'S surf sp_mid'), ('Ssurf_skagit_sp', 'S surf skagit_sp'), (DS5, 'ds/dx 0-%g m' % ZSAL),
         ('drho_sp_mid', r'$\Delta\sigma$ sp_mid'), ('drho_pc_lp', r'$\Delta\sigma$ pc_lp'),
         ('spmid_W_top', 'sp_mid W top'), ('spmid_W_deep', 'sp_mid W deep'), ('spmid_E_top', 'sp_mid E top'),
         ('spmid_E_deep', 'sp_mid E deep'), ('pc_lp_Q_DU', 'pc_lp lobe DU'), ('pc_lp_Q_BC', 'pc_lp lobe BC'),
         ('pc_lj_Q_DU', 'pc_lj lobe DU'), ('pc_lj_Q_BC', 'pc_lj lobe BC')]
DRIVERS = [('Q_skagit', 'Skagit'), ('Q_3riv', '3 rivers'), ('Ssurf_sp_mid', 'S surf sp_mid'), (DS5, 'ds/dx 0-%g m' % ZSAL),
           ('drho_sp_mid', r'$\Delta\sigma$ sp_mid'), ('drho_pc_lp', r'$\Delta\sigma$ pc_lp'),
           ('spmid_W_top', 'sp_mid W top'), ('spmid_E_top', 'sp_mid E top'),
           ('tau_ns', r'$\tau_N$ SP'), ('tau_ew', r'$\tau_E$ SP'), ('tau_al', r'$\tau$ up-cove'),
           ('tau_cr', r'$\tau$ cross-cove'), ('D2', 'D2'), ('D1', 'D1')]


def shade(ax):
    for d0 in pd.date_range('2024-01-01', '2025-12-01', freq='MS'):
        s = [k for k, v in SH.items() if d0.month in v][0]
        c = 1 - 0.12 * (1 - np.array(matplotlib.colors.to_rgb(HC[s])))
        ax.axvspan(d0, d0 + pd.offsets.MonthBegin(1), color=c, lw=0, zorder=0)


def neff_r(x, y):
    """r with a Bretherton effective sample size (lag-1 autocorrelation of each daily series)"""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = np.corrcoef(x, y)[0, 1]
    ac = lambda a: np.corrcoef(a[:-1], a[1:])[0, 1]
    ne = max(len(x) * (1 - ac(x) * ac(y)) / (1 + ac(x) * ac(y)), 3.0)
    t = r * np.sqrt((ne - 2) / max(1 - r ** 2, 1e-12))
    return r, ne, 2 * stats.t.sf(abs(t), ne - 2)


# --- FIGURE 1: daily time series of the chain
PAN = [([('Q_skagit', 'Skagit', '#0072B2'), ('Q_3riv', '3 rivers', '0.4')], 'river [m3/s]'),
       ([('Ssurf_sp_mid', 'surface sp_mid', 'k'), ('Ssurf_skagit_sp', 'surface skagit_sp', '#CC79A7'),
         ('Stop_sp_mid', '0-%g m sp_mid' % ZSAL, '0.5'), ('Stop_skagit_sp', '0-%g m skagit_sp' % ZSAL, '#E69F00')], 'salinity [g/kg]'),
       ([(DS5, '(S sp_mid - S skagit_sp), 0-%g m mean, / %.1f km (%s path)' % (ZSAL, L, PATH), 'k')], 'ds/dx [g/kg/km]'),
       ([('drho_sp_mid', 'sp_mid', 'k'), ('drho_skagit_sp', 'skagit_sp', '#CC79A7'), ('drho_pc_lp', 'pc_lp', '#009E73')], r'$\Delta\sigma_0$ [kg/m3]'),
       ([('tau_ns', 'SP head toward N', 'k'), ('tau_ew', 'SP head toward E', '#E69F00'), ('tau_al', 'cove up-cove', '#0072B2'),
         ('tau_cr', 'cove toward N shore', '#CC79A7')], 'model stress [Pa]'),
       ([('spmid_W_top', 'W half top %g m' % ZTOP, '#D55E00'), ('spmid_W_deep', 'W half deep', '#D55E00'),
         ('spmid_E_top', 'E half top %g m' % ZTOP, '#0072B2'), ('spmid_E_deep', 'E half deep', '#0072B2')], 'sp_mid Q, + north [m3/s]'),
       ([('pc_lp_Q_DU', 'pc_lp', 'k'), ('pc_lj_Q_DU', 'pc_lj', '#009E73')], 'lobe depth-uniform [m3/s]'),
       ([('pc_lp_Q_BC', 'pc_lp', 'k'), ('pc_lj_Q_BC', 'pc_lj', '#009E73')], 'lobe baroclinic [m3/s]')]
fig, axs = plt.subplots(len(PAN), 1, figsize=(13, 2.1 * len(PAN)), sharex=True, layout='constrained')
for ax, (lines, yl) in zip(axs, PAN):
    shade(ax)
    for c, lab, col in lines:
        ls = '--' if c.endswith('_deep') else '-'
        ax.plot(DF.index, DF[c], ls, c=col, lw=1, label=lab)
    ax.axhline(0, c='k', lw=0.4)
    ax.set_ylabel(yl, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper left', ncol=4)
axs[0].set_title('Saratoga head -> Penn Cove lobe, daily subtidal (Godin, 12:30); shading = hydrologic season '
                 '(storm blue, transition green, freshet orange, low flow red)', fontsize=10)
axs[-1].set_xlim(pd.Timestamp(2024, 1, 1), pd.Timestamp(2026, 1, 1))
fig.savefig(out_dir / ('daily_ts_%s.png' % TAG), dpi=200, transparent=True)
plt.close(fig)

# --- FIGURE 2: r matrix, raw and deseasoned (30 d centred running mean removed)
DSEAS = DF - DF.rolling(30, center=True, min_periods=15).mean()
fig, axs = plt.subplots(1, 2, figsize=(17, 7.5), layout='constrained')
rows = []
for ax, (ver, D) in zip(axs, [('raw', DF), ('deseasoned', DSEAS)]):
    M = np.full((len(CHAIN), len(DRIVERS)), np.nan)
    P = np.ones_like(M)
    for i, (y, _) in enumerate(CHAIN):
        for j, (x, _) in enumerate(DRIVERS):
            if x == y:
                continue
            r, ne, p = neff_r(D[x].to_numpy(), D[y].to_numpy())
            M[i, j], P[i, j] = r, p
            rows.append({'version': ver, 'response': y, 'driver': x, 'r': r, 'n_eff': ne, 'p': p})
    im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, '%.2f%s' % (M[i, j], '*' if P[i, j] < 0.05 else ''), ha='center', va='center', fontsize=6.5,
                        color='w' if abs(M[i, j]) > 0.6 else 'k')
    ax.set_xticks(range(len(DRIVERS)), [d[1] for d in DRIVERS], rotation=50, ha='right', fontsize=8)
    ax.set_yticks(range(len(CHAIN)), [c[1] for c in CHAIN], fontsize=8)
    ax.set_title('%s daily (n = %d); * p < 0.05 with Bretherton n_eff' % (ver, len(DF)), fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.6, label='r')
fig.suptitle('Lag-0 correlation: rows = links of the chain, columns = candidate drivers (signs: + north, + into cove, '
             '+ saltier toward sp_mid, stress + toward N / E / up-cove / N shore)', fontsize=10)
fig.savefig(out_dir / ('corr_%s.png' % TAG), dpi=200, transparent=True)
plt.close(fig)
pd.DataFrame(rows).to_csv(out_dir / ('corr_%s.csv' % TAG), index=False)

# --- FIGURE 3: river lag scan (river leads by 0 - 15 d)
LAGS = np.arange(0, 16)
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), layout='constrained', sharey=True)
BEST = {}
for ax, riv in zip(axs, ['Q_skagit', 'Q_3riv']):
    for k, (y, lab) in enumerate(CHAIN):
        rr = [neff_r(DF[riv].shift(lg).to_numpy(), DF[y].to_numpy())[0] for lg in LAGS]
        BEST[(riv, y)] = LAGS[np.nanargmax(np.abs(rr))]
        ax.plot(LAGS, rr, '-o', ms=3, lw=1.3, c=plt.cm.tab20(k), label=lab)
    ax.axhline(0, c='k', lw=0.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel('river leads by [days]')
    ax.set_title('%s (raw daily)' % riv, fontsize=10)
axs[0].set_ylabel('r')
axs[1].legend(fontsize=7, ncol=2, loc='lower right')
fig.savefig(out_dir / ('river_lags_%s.png' % TAG), dpi=200, transparent=True)
plt.close(fig)
LAG = int(round(np.median([BEST[('Q_3riv', y)] for y in ['Ssurf_sp_mid', 'Ssurf_skagit_sp', 'drho_sp_mid', 'drho_pc_lp']])))
print('3-river lag (median best lag to surface salinity / stratification): %d d' % LAG)

# --- FIGURE 4: separate freshwater from wind
# freshwater terciles (record-wide): 3-river flow lagged by LAG d, and sp_mid surface salinity (low = fresh);
# calm = Saratoga-head model stress |tau| <= 0.01 Pa; sectors = the direction the SP-head stress points TOWARD (+-45 deg).
DF['Q_3riv_lag'] = DF['Q_3riv'].shift(LAG)
tsp = np.hypot(DF.tau_ew, DF.tau_ns)
th = np.degrees(np.arctan2(DF.tau_ns, DF.tau_ew))
WCL = {'calm': tsp <= 0.01, 'toward N': (tsp > 0.01) & (th > 45) & (th <= 135), 'toward S': (tsp > 0.01) & (th > -135) & (th <= -45),
       'toward E': (tsp > 0.01) & (th > -45) & (th <= 45), 'toward W': (tsp > 0.01) & ((th > 135) | (th <= -135))}
WCOL = {'calm': '0.6', 'toward N': '#D55E00', 'toward S': '#0072B2', 'toward E': '#E69F00', 'toward W': '#009E73'}
RESP = [('spmid_W_top', 'sp_mid W top'), ('spmid_E_top', 'sp_mid E top'), (DS5, 'ds/dx 0-%g m' % ZSAL), ('drho_pc_lp', r'$\Delta\sigma$ pc_lp'),
        ('pc_lp_Q_DU', 'pc_lp lobe DU'), ('pc_lp_Q_BC', 'pc_lp lobe BC'), ('pc_lj_Q_DU', 'pc_lj lobe DU'), ('pc_lj_Q_BC', 'pc_lj lobe BC')]
FW = [('Q_3riv_lag', '3 rivers, lag %d d' % LAG, False), ('Ssurf_sp_mid', 'S surf sp_mid', True)]
fig, axs = plt.subplots(len(FW), len(RESP), figsize=(20, 8), layout='constrained')
crow = []
for i, (fw, fwlab, low_is_fresh) in enumerate(FW):
    x = DF[fw]
    qs = np.nanpercentile(x, [100 / 3, 200 / 3])
    T3 = {'low': x <= qs[0], 'mid': (x > qs[0]) & (x <= qs[1]), 'high': x > qs[1]}
    if low_is_fresh:                                          # order the terciles dry -> fresh
        T3 = {'salty (dry)': T3['high'], 'mid': T3['mid'], 'fresh': T3['low']}
    else:
        T3 = {'low flow': T3['low'], 'mid': T3['mid'], 'high flow': T3['high']}
    for j, (y, ylab) in enumerate(RESP):
        ax = axs[i, j]
        w = 0.16
        for k, (wc, wm) in enumerate(WCL.items()):
            vals, ns = [], []
            for tk, tm in T3.items():
                m = tm & wm
                vals.append(DF[y][m].mean() if m.sum() >= 5 else np.nan)
                ns.append(int(m.sum()))
                crow.append({'freshwater': fw, 'tercile': tk, 'wind': wc, 'response': y, 'mean': DF[y][m].mean(), 'n': int(m.sum())})
            ax.bar(np.arange(3) + (k - 2) * w, vals, w, color=WCOL[wc], edgecolor='k', lw=0.3, label=wc if (i, j) == (0, 0) else None)
        ax.axhline(0, c='k', lw=0.5)
        ax.set_xticks(range(3), list(T3), fontsize=7)
        ax.grid(axis='y', alpha=0.3)
        ax.set_title('%s\nby %s' % (ylab, fwlab), fontsize=8)
axs[0, 0].legend(fontsize=7, title='SP-head stress', title_fontsize=7)
fig.suptitle('Freshwater terciles x Saratoga-head wind sector (bars need >= 5 days); calm = |tau| <= 0.01 Pa; '
             'units m3/s, g/kg/km, kg/m3', fontsize=10)
fig.savefig(out_dir / ('separate_%s.png' % TAG), dpi=200, transparent=True)
plt.close(fig)
pd.DataFrame(crow).to_csv(out_dir / ('separate_%s.csv' % TAG), index=False)
print('wind classes (days):', {k: int(v.sum()) for k, v in WCL.items()})
print('saved to', out_dir)
