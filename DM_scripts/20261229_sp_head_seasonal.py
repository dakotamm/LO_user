"""
Residual (tidally averaged) flow at the Saratoga Passage head (segment pc_lp_p, bounded by sp_mid to the south,
skagit_sp to the NE and pc_lp to the west) by SEASON, 2024 and 2025 separately.

SECTIONS  sp_mid (Saratoga Passage, lat 48.18), skagit_sp (Skagit Bay entrance), pc_lp (Penn Cove mouth, reference).
SIGN      + = the FLOOD direction, as 20261111_sp_conceptual_map.py: sign of corr(Q, d zeta/dt) per section.
          sp_mid: + north (into the head); skagit_sp: + into Skagit Bay (out of the head); pc_lp: + into the cove.
          So a positive net Q at both sp_mid and skagit_sp is THROUGHFLOW (Saratoga -> head -> Skagit Bay).
SEASONS   -season hydro (default): fixed months from the Skagit hydrograph:
              storm Nov-Feb | transition Mar-Apr | freshet May-Jul | low flow Aug-Oct
          -season cal: DJF | MAM | JJA | SON.
          Each year is its own CALENDAR year: a year's storm season / DJF pools its Jan-Feb with its own Nov-Dec
          (the record is Jan 2024 - Dec 2025, so only one full water year exists).
INPUTS (all on the Mac)
  hourly 1 m binned Q / A / S per section  DM_outs/20261111_sp_section_binned/binned_<sect>.nc
  daily TEF (salinity-layer) transports    extract/<gtagex>/tef2/bulk_avg_2024.01.01_2025.12.31/<sect>.nc
  hourly section stratification            extract/<gtagex>/tef2/strat_2024.01.01_2025.12.31_wb1_pc1.nc
  daily river flow (trapsN00)              DM_outs/20260806_river_hydrographs/daily_flow.csv
  hourly wb_north wind (atm00)             DM_outs/20260806_wind/wind_hourly_atm00_2024.01.01_2025.12.31.p

OUTPUT LO_output/DM_outs/20261229_sp_head_seasonal/

run 20261229_sp_head_seasonal.py [-season hydro|cal] [-phase residual|flood|ebb] [-ztop 20]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

parser = argparse.ArgumentParser()
parser.add_argument('-season', default='hydro', choices=['hydro', 'cal'])
parser.add_argument('-phase', default='residual', choices=['residual', 'flood', 'ebb'])
parser.add_argument('-ztop', default=20.0, type=float)   # top layer = 0 to ztop m below the moving surface
args = parser.parse_args()
SEASON, PHASE, ZTOP = args.season, args.phase, args.ztop

GTAGEX = 'wb1_t0_xn11abbur00'
YEARS = [2024, 2025]
SECTS = ['sp_mid', 'skagit_sp', 'pc_lp']
NAME = {'sp_mid': 'sp_mid (Saratoga Passage, lat 48.18)', 'skagit_sp': 'skagit_sp (Skagit Bay entrance)',
        'pc_lp': 'pc_lp (Penn Cove mouth)'}
PLUS = {'sp_mid': '+ north', 'skagit_sp': '+ into Skagit Bay', 'pc_lp': '+ into Penn Cove'}
ENDS = {'sp_mid': ('W', 'E'), 'skagit_sp': ('NW', 'SE'), 'pc_lp': ('N', 'S')}   # first face, last face
if SEASON == 'hydro':
    SEAS = {'storm': [11, 12, 1, 2], 'transition': [3, 4], 'freshet': [5, 6, 7], 'low flow': [8, 9, 10]}
    SCOL = {'storm': '#0072B2', 'transition': '#009E73', 'freshet': '#E69F00', 'low flow': '#D55E00'}
else:
    SEAS = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}
    SCOL = {'DJF': '#0072B2', 'MAM': '#009E73', 'JJA': '#E69F00', 'SON': '#D55E00'}
MON2SEAS = {m: s for s, ms in SEAS.items() for m in ms}

Ldir = Lfun.Lstart(gridname='wb1')
tef_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_sp_head_seasonal'
out_dir.mkdir(parents=True, exist_ok=True)


def season_mask(times, year, season):
    """hours / days of one season of one calendar year"""
    t = pd.DatetimeIndex(times)
    return np.asarray((t.year == year) & t.month.isin(SEAS[season]))


# ------------------------------------------------------------------ STEP 1: residual structure per section
# U(z) = sum_t Q_b / sum_t A_b (transport-weighted over the season's hours; 1 m bins of depth below the surface);
# U_d(y) = sum_t Q_p / sum_t A_p per face (depth-averaged residual across the channel);
# exchange split from the per-face, per-s-layer hourly q of extractions_avg (each column on its own, so a deep
# thalweg flowing one way under shallow sides flowing the other counts as LATERAL, not layered):
#   lateral = 0.5 sum_p |Q_p - Ubar A_p|                  (column means about the section mean)
#   layered = 0.5 sum_p sum_k |q_pk - (Q_p / A_p) a_pk|    (each column's profile about its own depth mean)
# Flood / ebb (-phase) = hours of the section's own hourly Q sign (flood direction +).
# skagit_sp is a 45 deg u/v STAIRCASE: areas x F (= line length / summed face widths) and u + v face PAIRS,
# as 20261111_sp_conceptual_map.py.
ST = xr.open_dataset(tef_dir / 'structure_2024.01.01_2025.12.31_wb1_pc1.nc')
R = {}                                        # per section: geometry + per (year, season) results
rows = []
for sect in SECTS:
    B = xr.open_dataset(Ldir['LOo'] / 'DM_outs' / '20261111_sp_section_binned' / ('binned_%s.nc' % sect))
    X = xr.open_dataset(tef_dir / 'extractions_avg_2024.01.01_2025.12.31' / ('%s.nc' % sect))
    assert (B.time.values == X.time.values).all(), 'binned and extraction hours differ'
    Q = B.Q.values
    sgn = np.sign(np.corrcoef(Q, np.gradient(B.zeta.values))[0, 1])   # + = flood direction
    Q = sgn * Q
    Qb, Ab = sgn * B.Qb.values.astype(float), B.Ab.values.astype(float)
    dd = X.dd.values
    q = sgn * X.q.values                      # (t, z, p) m3/s
    a = X.DZ.values * dd[None, None, :]       # (t, z, p) m2
    a[~np.isfinite(q)] = 0.0
    q[~np.isfinite(q)] = 0.0
    # TOP LAYER: fraction of each s-layer cell above ZTOP m below the moving surface, every hour
    # (layer 0 = bottom, so a cell's bottom depth below the surface = sum of DZ from it up to the surface)
    dz = np.where(np.isfinite(X.DZ.values), X.DZ.values, 0.0)
    dbot = np.cumsum(dz[:, ::-1, :], axis=1)[:, ::-1, :]
    ftop = np.clip((ZTOP - (dbot - dz)) / np.where(dz > 0, dz, 1.0), 0.0, 1.0)
    qt, at = (ftop * q).sum(1), (ftop * a).sum(1)        # (t, p) top-layer transport / area per face
    del dz, dbot, ftop
    flon, flat = ST[sect + '_lon'].values, ST[sect + '_lat'].values
    yc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(flon) * 111.32 * np.cos(np.deg2rad(flat.mean())), np.diff(flat) * 110.57))])
    F = (yc[-1] + (yc[1] - yc[0])) / (dd.sum() / 1000)
    pair = F < 0.95
    if not pair:
        F = 1.0
    Ab, a, at = F * Ab, F * a, F * at
    if pair:                                  # u + v face pairs
        q = q.reshape(q.shape[0], q.shape[1], -1, 2).sum(axis=-1)
        a = a.reshape(a.shape[0], a.shape[1], -1, 2).sum(axis=-1)
        qt, at = qt.reshape(len(qt), -1, 2).sum(-1), at.reshape(len(at), -1, 2).sum(-1)
        yc = yc.reshape(-1, 2).mean(axis=-1)
    E = B.edges.values
    R[sect] = {'dmid': 0.5 * (E[1:] + E[:-1]), 'yc': yc, 'amin': 0.5 * dd.mean() * F, 'F': F}
    ph = {'residual': np.ones(len(Q), bool), 'flood': Q > 0, 'ebb': Q < 0}[PHASE]
    print('%s: flood = %s, F = %.3f, %d columns' % (sect, PLUS[sect], F, q.shape[2]))
    for yr in YEARS:
        for s in SEAS:
            m = season_mask(B.time.values, yr, s) & ph
            n = m.sum()
            sQb, sAb = Qb[m].sum(0), Ab[m].sum(0)
            U = np.where(sAb / n >= R[sect]['amin'], sQb / np.where(sAb > 0, sAb, np.nan), np.nan)
            qk, ak = q[m].sum(0) / n, a[m].sum(0) / n          # (z, p) season-mean transport / area per cell
            Qp, Ap = qk.sum(0), ak.sum(0)
            Ubar = Qp.sum() / Ap.sum()
            lat = 0.5 * np.abs(Qp - Ubar * Ap).sum()
            lay = 0.5 * np.abs(qk - (Qp / Ap)[None, :] * ak).sum()
            Qt, At = qt[m].sum(0) / n, at[m].sum(0) / n       # season-mean top-layer transport / area per face
            R[sect][(yr, s)] = {'U': U, 'Ud': Qp / Ap, 'Qnet': Qp.sum(), 'lat': lat, 'lay': lay, 'n': n,
                                'Ut': np.where(At > 0, Qt / np.where(At > 0, At, 1), np.nan), 'Qtop': Qt.sum(),
                                'Qtop_pos': Qt[Qt > 0].sum(), 'Qtop_neg': Qt[Qt < 0].sum()}
            rows.append({'sect': sect, 'year': yr, 'season': s, 'phase': PHASE, 'hours': n, 'Qnet': Qp.sum(),
                         'Ubar_cm_s': 100 * Ubar, 'layered': lay, 'lateral': lat, 'area': Ap.sum(),
                         'Qtop': Qt.sum(), 'Qdeep': Qp.sum() - Qt.sum(), 'Qtop_faces_pos': Qt[Qt > 0].sum(),
                         'Qtop_faces_neg': Qt[Qt < 0].sum(), 'Atop': At.sum()})
            print('  %d %-10s %4d h  Qnet %+6.0f  layered %5.0f  lateral %5.0f | top %g m: Q %+6.0f (faces + %5.0f / - %5.0f), below %+6.0f m3/s'
                  % (yr, s, n, Qp.sum(), lay, lat, ZTOP, Qt.sum(), Qt[Qt > 0].sum(), Qt[Qt < 0].sum(), Qp.sum() - Qt.sum()))
    del q, a, X, qt, at
EX = pd.DataFrame(rows)
EX.to_csv(out_dir / ('exchange_split_%s_%s_top%g.csv' % (SEASON, PHASE, ZTOP)), index=False)


# ------------------------------------------------------------------ STEP 2: TEF exchange + drivers
# TEF from the daily bulk_avg salinity layers, flood direction +: Qin = sum q > 0, Qout = sum q < 0 per day;
# season / month values = mean of the daily values; Sin, Sout transport-weighted over the period (sum q s / sum q).
import gsw
T = {}
for sect in SECTS:
    B = xr.open_dataset(Ldir['LOo'] / 'DM_outs' / '20261111_sp_section_binned' / ('binned_%s.nc' % sect))
    sgn = np.sign(np.corrcoef(B.Q.values, np.gradient(B.zeta.values))[0, 1])
    D = xr.open_dataset(tef_dir / 'bulk_avg_2024.01.01_2025.12.31' / ('%s.nc' % sect))
    q, s = sgn * D.q.values, D.salt.values
    q = np.where(np.isfinite(q), q, 0.0)
    qin, qout = np.where(q > 0, q, 0.0), np.where(q < 0, q, 0.0)
    T[sect] = pd.DataFrame({'Qin': qin.sum(1), 'Qout': qout.sum(1), 'QSin': np.nansum(qin * s, 1),
                            'QSout': np.nansum(qout * s, 1)}, index=pd.DatetimeIndex(D.time.values).normalize())
# drivers
RV = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20260806_river_hydrographs' / 'daily_flow.csv', index_col=0, parse_dates=True)
RV = pd.DataFrame({'skagit': RV['skagit'], 'wb3': RV[['skagit', 'stillaguamish', 'snohomish']].sum(1)})
S_ = xr.open_dataset(tef_dir / 'strat_2024.01.01_2025.12.31_wb1_pc1.nc')
DR = {}
for sect in ['sp_mid', 'skagit_sp']:
    x = S_.sel(sect=sect)
    lo_, la_ = ST[sect + '_lon'].values.mean(), ST[sect + '_lat'].values.mean()
    sig = lambda Sp, Tp: gsw.sigma0(gsw.SA_from_SP(Sp, 0, lo_, la_), gsw.CT_from_pt(gsw.SA_from_SP(Sp, 0, lo_, la_), Tp))
    DR[sect] = sig(x.s_bot.values, x.t_bot.values) - sig(x.s_top.values, x.t_top.values)
DR = pd.DataFrame(DR, index=pd.DatetimeIndex(S_.time.values))
Wd = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20260806_wind' / 'wind_hourly_atm00_2024.01.01_2025.12.31.p')['W']
uw, vw = Wd.u_wb_north.to_numpy(), Wd.v_wb_north.to_numpy()
sp_ = np.hypot(uw, vw)
cd_ = np.where(sp_ < 10.0, 1.14e-3, (0.49 + 0.065 * sp_) * 1e-3)   # Large & Pond (1981), as 20260806_wind_reduce.py
TAU = pd.DataFrame({'tx': 1.22 * cd_ * sp_ * uw, 'ty': 1.22 * cd_ * sp_ * vw}, index=pd.DatetimeIndex(Wd.index))


def period_stats(m_day, m_hr_dr, m_hr_w, m_riv):
    """TEF + drivers over one set of days / hours"""
    out = {}
    for sect in ['sp_mid', 'skagit_sp', 'pc_lp']:
        d = T[sect][m_day]
        out[sect + '_Qin'], out[sect + '_Qout'] = d.Qin.mean(), d.Qout.mean()
        out[sect + '_Sin'], out[sect + '_Sout'] = d.QSin.sum() / d.Qin.sum(), d.QSout.sum() / d.Qout.sum()
    for sect in ['sp_mid', 'skagit_sp']:
        out[sect + '_drho'] = DR[sect][m_hr_dr].mean()
    out['tau_x'], out['tau_y'] = TAU.tx[m_hr_w].mean(), TAU.ty[m_hr_w].mean()
    out['Q_skagit'], out['Q_wb3'] = RV.skagit[m_riv].mean(), RV.wb3[m_riv].mean()
    return out


rows = []
for yr in YEARS:
    for s in SEAS:
        o = period_stats(season_mask(T['sp_mid'].index, yr, s), season_mask(DR.index, yr, s),
                         season_mask(TAU.index, yr, s), season_mask(RV.index, yr, s))
        rows.append({'year': yr, 'season': s, **o})
TS = pd.DataFrame(rows)
mrows = []
for (yr, mo), _ in T['sp_mid'].groupby([T['sp_mid'].index.year, T['sp_mid'].index.month]):
    f = lambda idx: np.asarray((idx.year == yr) & (idx.month == mo))
    mrows.append({'time': pd.Timestamp(yr, mo, 15), **period_stats(f(T['sp_mid'].index), f(DR.index), f(TAU.index), f(RV.index))})
TM = pd.DataFrame(mrows).set_index('time')
TS.to_csv(out_dir / ('tef_seasons_%s.csv' % SEASON), index=False)
TM.to_csv(out_dir / 'tef_monthly.csv')
with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.precision', 2):
    print(TS.drop(columns=['pc_lp_Sin', 'pc_lp_Sout']).round(2))


# ------------------------------------------------------------------ FIGURE A: residual profiles + across-channel
fig, axs = plt.subplots(3, 4, figsize=(15, 11), layout='constrained')
for i, sect in enumerate(SECTS):
    g = R[sect]
    dmax = max(np.nanmax(np.where(np.isfinite(g[(yr, s)]['U']), g['dmid'], np.nan)) for yr in YEARS for s in SEAS)
    ulim = 100 * max(np.nanmax(np.abs(g[(yr, s)]['U'])) for yr in YEARS for s in SEAS) * 1.05
    dlim = 100 * max(np.nanmax(np.abs(g[(yr, s)]['Ud'])) for yr in YEARS for s in SEAS) * 1.05
    for j, yr in enumerate(YEARS):
        ax, axl = axs[i, j], axs[i, j + 2]
        for s in SEAS:
            r = g[(yr, s)]
            ax.plot(100 * r['U'], g['dmid'], '-', c=SCOL[s], lw=2,
                    label='%s  Qnet %+.0f, layered %.0f, lateral %.0f' % (s, r['Qnet'], r['lay'], r['lat']))
            axl.plot(g['yc'], 100 * r['Ud'], '-o', c=SCOL[s], ms=3, lw=1.8, label=s)
        ax.axvline(0, c='k', lw=0.6)
        ax.set_ylim(dmax + 1, 0)
        ax.set_xlim(-ulim, ulim)
        ax.grid(alpha=0.3)
        ax.set_xlabel('U [cm/s]  (%s)' % PLUS[sect])
        ax.set_ylabel('depth below surface [m]')
        ax.set_title('%s %d: %s U(z)' % (sect, yr, PHASE), fontsize=10)
        ax.legend(fontsize=7, loc='lower left' if sect != 'skagit_sp' else 'lower right', title='m3/s', title_fontsize=7)
        axl.axhline(0, c='k', lw=0.6)
        axl.set_ylim(-dlim, dlim)
        axl.grid(alpha=0.3)
        axl.set_xlabel('km along section: %s -> %s' % ENDS[sect])
        axl.set_ylabel('depth-mean U [cm/s]  (%s)' % PLUS[sect])
        axl.set_title('%s %d: %s across-channel' % (sect, yr, PHASE), fontsize=10)
        if i == 0:
            axl.legend(fontsize=8)
fig.suptitle('Saratoga Passage head: %s flow by %s season (transport-weighted; legend: Qnet, layered, lateral exchange)'
             % (PHASE, 'hydrologic' if SEASON == 'hydro' else 'calendar'), fontsize=12)
fig.savefig(out_dir / ('profiles_%s_%s.png' % (SEASON, PHASE)), dpi=200, transparent=True)
plt.close(fig)


# ------------------------------------------------------------------ FIGURE B: monthly TEF + drivers stack
def shade(ax):
    SH = {'storm': [11, 12, 1, 2], 'transition': [3, 4], 'freshet': [5, 6, 7], 'low flow': [8, 9, 10]}
    HC = {'storm': '#0072B2', 'transition': '#009E73', 'freshet': '#E69F00', 'low flow': '#D55E00'}
    for yr in YEARS:
        for mo in range(1, 13):
            s = [k for k, v in SH.items() if mo in v][0]
            t0 = pd.Timestamp(yr, mo, 1)
            c = 1 - 0.12 * (1 - np.array(matplotlib.colors.to_rgb(HC[s])))   # pre-blended with white: opaque, so a
            ax.axvspan(t0, t0 + pd.offsets.MonthBegin(1), color=c, lw=0, zorder=0)   # transparent PNG still shows it light


fig, axs = plt.subplots(7, 1, figsize=(13, 17), sharex=True, layout='constrained')
ax = axs[0]
ax.plot(RV.index, RV.skagit, c='#0072B2', lw=1, label='Skagit')
ax.plot(RV.index, RV.wb3, c='0.4', lw=1, label='Skagit + Stillaguamish + Snohomish')
ax.set_ylabel('river [m3/s]')
ax.legend(fontsize=8, loc='upper left')
ax = axs[1]
DRd = DR.resample('D').mean()
for sect, c in [('sp_mid', 'k'), ('skagit_sp', '#CC79A7')]:
    ax.plot(DRd.index, DRd[sect], c=c, lw=0.8, alpha=0.6)
    ax.plot(TM.index, TM[sect + '_drho'], 'o-', c=c, lw=1.6, ms=4, label=sect)
ax.set_ylabel(r'$\Delta\sigma_0$ bot - top [kg/m3]')
ax.legend(fontsize=8, loc='upper left')
ax = axs[2]
TAd = TAU.resample('D').mean()
ax.plot(TAd.index, TAd.ty, c='k', lw=0.8, label=r'$\tau_y$ (+ toward N)')
ax.plot(TAd.index, TAd.tx, c='#E69F00', lw=0.8, label=r'$\tau_x$ (+ toward E)')
ax.axhline(0, c='k', lw=0.5)
ax.set_ylabel('wb_north stress [Pa]')
ax.legend(fontsize=8, loc='upper left')
for ax, sect in zip(axs[3:6], SECTS):
    d = T[sect]
    ax.plot(d.index, d.Qin, c='#D55E00', lw=0.6, alpha=0.5)
    ax.plot(d.index, -d.Qout, c='#0072B2', lw=0.6, alpha=0.5)
    ax.plot(TM.index, TM[sect + '_Qin'], 'o-', c='#D55E00', ms=4, lw=1.6, label='Qin (%s)' % PLUS[sect].replace('+ ', ''))
    ax.plot(TM.index, -TM[sect + '_Qout'], 'o-', c='#0072B2', ms=4, lw=1.6, label='|Qout|')
    ax.plot(TM.index, TM[sect + '_Qin'] + TM[sect + '_Qout'], 's-', c='k', ms=3, lw=1.2, label='Qnet')
    ax.axhline(0, c='k', lw=0.5)
    ax.set_ylabel('%s TEF [m3/s]' % sect)
    ax.legend(fontsize=8, loc='upper left', ncol=3)
ax = axs[6]
for sect, mk in [('sp_mid', 'o'), ('skagit_sp', 's')]:
    ax.plot(TM.index, TM[sect + '_Sin'], mk + '-', c='#D55E00', ms=4, lw=1.4, label='%s Sin' % sect)
    ax.plot(TM.index, TM[sect + '_Sout'], mk + '--', c='#0072B2', ms=4, lw=1.4, label='%s Sout' % sect)
ax.set_ylabel('TEF salinity [g/kg]')
ax.legend(fontsize=8, loc='lower left', ncol=4)
for ax in axs:
    shade(ax)
    ax.grid(alpha=0.3)
axs[-1].set_xlim(pd.Timestamp(2024, 1, 1), pd.Timestamp(2026, 1, 1))
axs[0].set_title('Saratoga Passage head: monthly TEF and drivers (thin = daily, markers = monthly; shading = hydrologic season: '
                 'storm blue, transition green, freshet orange, low flow red)', fontsize=10)
fig.savefig(out_dir / 'tef_monthly.png', dpi=200, transparent=True)
plt.close(fig)


# ------------------------------------------------------------------ FIGURE C: season bars, 2024 vs 2025
MET = [('Qin', 'TEF Qin'), ('Qout', 'TEF |Qout|'), ('Qnet', 'Qnet'), ('layered', 'layered exchange'), ('lateral', 'lateral exchange')]
DRV = [('Q_wb3', '3 rivers [m3/s]'), ('Q_skagit', 'Skagit [m3/s]'), ('sp_mid_drho', r'sp_mid $\Delta\sigma_0$'),
       ('skagit_sp_drho', r'skagit_sp $\Delta\sigma_0$'), ('tau_y', r'$\tau_y$ [Pa]')]
fig, axs = plt.subplots(4, 5, figsize=(16, 12), layout='constrained')
xs = np.arange(len(SEAS))
w = 0.38


def bars(ax, vals, title):
    for k, yr in enumerate(YEARS):
        ax.bar(xs + (k - 0.5) * w, vals[k], w, color=[SCOL[s] for s in SEAS], alpha=1.0 if k == 0 else 0.45,
               edgecolor='k', lw=0.5, label=str(yr))
    ax.set_xticks(xs, list(SEAS), fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.axhline(0, c='k', lw=0.5)
    ax.grid(axis='y', alpha=0.3)


for i, sect in enumerate(SECTS):
    for j, (m, lab) in enumerate(MET):
        vals = []
        for yr in YEARS:
            if m in ('Qin', 'Qout'):
                v = [abs(TS[(TS.year == yr) & (TS.season == s)][sect + '_' + m].item()) for s in SEAS]
            else:
                v = [EX[(EX.sect == sect) & (EX.year == yr) & (EX.season == s)][m].item() for s in SEAS]
            vals.append(v)
        bars(axs[i, j], vals, '%s: %s [m3/s]' % (sect, lab))
for j, (m, lab) in enumerate(DRV):
    bars(axs[3, j], [[TS[(TS.year == yr) & (TS.season == s)][m].item() for s in SEAS] for yr in YEARS], lab)
axs[0, 0].legend(fontsize=8, title='solid / faded', title_fontsize=7)
fig.suptitle('Saratoga Passage head by %s season: TEF (daily bulk, all hours) and %s layered / lateral exchange; 2024 solid, 2025 faded'
             % ('hydrologic' if SEASON == 'hydro' else 'calendar', PHASE), fontsize=11)
fig.savefig(out_dir / ('seasons_%s_%s.png' % (SEASON, PHASE)), dpi=200, transparent=True)
plt.close(fig)


# ------------------------------------------------------------------ FIGURE D: the top layer (0 - ZTOP m)
# left: section U(z) zoomed to the top layer; right: across-channel mean velocity of the top layer per face
# (sum_t Q_top / sum_t A_top), with the season's top-layer net / northward-face / southward-face transports.
fig, axs = plt.subplots(3, 4, figsize=(15, 11), layout='constrained')
for i, sect in enumerate(SECTS):
    g = R[sect]
    ulim = 100 * max(np.nanmax(np.abs(np.where(g['dmid'] <= ZTOP, g[(yr, s)]['U'], np.nan))) for yr in YEARS for s in SEAS) * 1.05
    tlim = 100 * max(np.nanmax(np.abs(g[(yr, s)]['Ut'])) for yr in YEARS for s in SEAS) * 1.05
    for j, yr in enumerate(YEARS):
        ax, axl = axs[i, j], axs[i, j + 2]
        for s in SEAS:
            r = g[(yr, s)]
            ax.plot(100 * r['U'], g['dmid'], '-o', c=SCOL[s], lw=2, ms=3, label=s)
            axl.plot(g['yc'], 100 * r['Ut'], '-o', c=SCOL[s], ms=3, lw=1.8,
                     label='%s  net %+.0f (+%.0f / %.0f)' % (s, r['Qtop'], r['Qtop_pos'], r['Qtop_neg']))
        ax.axvline(0, c='k', lw=0.6)
        ax.set_ylim(ZTOP, 0)
        ax.set_xlim(-ulim, ulim)
        ax.grid(alpha=0.3)
        ax.set_xlabel('U [cm/s]  (%s)' % PLUS[sect])
        ax.set_ylabel('depth below surface [m]')
        ax.set_title('%s %d: %s U(z), top %g m' % (sect, yr, PHASE, ZTOP), fontsize=10)
        if i == 0:
            ax.legend(fontsize=8, loc='lower left')
        axl.axhline(0, c='k', lw=0.6)
        axl.set_ylim(-tlim, tlim)
        axl.grid(alpha=0.3)
        axl.set_xlabel('km along section: %s -> %s' % ENDS[sect])
        axl.set_ylabel('top-%g m mean U [cm/s]  (%s)' % (ZTOP, PLUS[sect]))
        axl.set_title('%s %d: top-%g m across-channel' % (sect, yr, ZTOP), fontsize=10)
        axl.legend(fontsize=7, title='top-layer Q [m3/s]: net (+faces / -faces)', title_fontsize=7)
fig.suptitle('Saratoga Passage head: %s flow in the top %g m by %s season (transport-weighted)'
             % (PHASE, ZTOP, 'hydrologic' if SEASON == 'hydro' else 'calendar'), fontsize=12)
fig.savefig(out_dir / ('top%g_%s_%s.png' % (ZTOP, SEASON, PHASE)), dpi=200, transparent=True)
plt.close(fig)
print('saved to', out_dir)
