"""
The DAILY (24 h) cycle of the surface forcing over Penn Cove, wb1_t0_xn11abbur00,
2024-2025: how big the day-night swing in wind stress and surface heat flux is,
when in the day it peaks, and how both change through the year. First step of the
S1 ('daily wind') investigation.

FORCING, hourly cove means (box rho columns <= 30, as tau_cove / sml_drivers):
  tau_al  along-cove stress ROMS applied [Pa], + = up-cove (toward the head, westward)
  tau_cr  cross-cove stress [Pa], + = toward the north shore
  shflux  surface net heat flux [W/m2], + into the ocean

CURRENT at pc_lj, from the 20261228_pc_utide_baseline caches: the leftover
  u - mean - A (A = the 11-tide utide prediction, S1 NOT in it), so the daily wind
  current is kept and the stationary tide is out. Width-mean u in 1 m bins of depth
  below the moving surface, + = into the cove. Two layers, split where the 2-yr S1
  current turns over (~9 m): upper 0-8 m, lower 10-23 m (the fitted bins), each the
  area-weighted (Ab) mean of its bins. A one-day fit can't separate S1 from what is
  left of the diurnal tide (K1/O1 changing with stratification), so that sits in the
  current's daily amplitude and peak hour too.

DAYS are fixed UTC-8 (PST all year, no DST) so the clock does not jump in March/Nov.
The 00 UTC hour (16 PST) is dropped everywhere: it is the atm00 f00 seam spike
([[wb1-wind-data-inventory]]); ROMS computes shflux from the same forcing.

PER DAY (23 hours, >= 20 valid for the current): least-squares fit of mean + 24 h cosine/sine. The 24 h harmonic is
the day's S1: amplitude A and the PST hour of its maximum (up-cove for tau_al,
toward north for tau_cr, into the ocean for shflux, into the cove for the current).

FIGURES  LO_output/DM_outs/20261229_pc_daily_forcing_ts/
  daily_forcing_ts.png    per forcing: hourly + Godin, daily-cycle amplitude
                          (+ 30-day running median), peak hour (dot shade = amplitude);
                          per current layer: amplitude and peak hour
  daily_forcing_hod.png   day x hour-of-day (PST) of each hourly value minus its
                          day mean: the daily cycle across the two years
  daily_forcing.csv       per-day mean, A, peak hour, range

run 20261229_pc_daily_forcing_ts.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import pickle

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
SEAM_UTC = 0                       # atm00 f00 hour, dropped
OFF = pd.Timedelta(hours=8)        # UTC -> PST (fixed)

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
mix_fn = Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_mix_%s_%s.nc' % (DS0, DS1))
out_dir = DM / '20261229_pc_daily_forcing_ts'
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ hourly forcing ---
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
T = pd.DatetimeIndex(zt['t'])
m = xr.open_dataset(mix_fn)
assert np.array_equal(m.ocean_time.values, zt['t'])
cove = m.mask_rho.values == 1
cove[:, 31:] = False
shf = np.nanmean(m.shflux.values[:, cove], axis=1)
m.close()

UB_dir = DM / '20261228_pc_utide_baseline'
C0 = np.load(UB_dir / 'pc_lj_hourly.npz')
assert np.array_equal(C0['T'], zt['t'])
R = pickle.load(open(UB_dir / 'fits.p', 'rb'))['R']
Ab = C0['Ab']
Ub = np.where(Ab >= 0.5 * C0['dy'].mean(), C0['Qb'] / np.maximum(Ab, 1e-12), np.nan)
LEFT = Ub - R['mean_b'] - R['UA_b']                  # NaN in the unfitted bins


def layer(b0, b1):
    """Ab-weighted mean leftover over bins b0..b1-1 [cm/s]"""
    x, w = LEFT[:, b0:b1], np.where(np.isfinite(LEFT[:, b0:b1]), Ab[:, b0:b1], 0)
    return 100 * np.nansum(x * w, axis=1) / np.where(w.sum(axis=1) > 0, w.sum(axis=1), np.nan)


VARS = {'tau_al': zt['tau'].astype(float), 'tau_cr': zt['tau_cr'].astype(float), 'shflux': shf,
        'u_up': layer(0, 8), 'u_lo': layer(10, 23)}
FORC = ['tau_al', 'tau_cr', 'shflux']
CUR = ['u_up', 'u_lo']
LAB = {'tau_al': r'$\tau_{al}$ [Pa]' + '\n(+ up-cove)', 'tau_cr': r'$\tau_{cr}$ [Pa]' + '\n(+ north)',
       'shflux': 'shflux [W m$^{-2}$]\n(+ into ocean)',
       'u_up': 'pc_lj u 0-8 m [cm/s]\n(+ in)', 'u_lo': 'pc_lj u 10-23 m [cm/s]\n(+ in)'}
PEAKLAB = {'tau_al': 'up-cove', 'tau_cr': 'northward', 'shflux': 'heating', 'u_up': 'inflow', 'u_lo': 'inflow'}
COL = {'tau_al': '#0072B2', 'tau_cr': '#009E73', 'shflux': '#D55E00', 'u_up': '#CC79A7', 'u_lo': '#7B3294'}

# ------------------------------------------------------------ per-day 24 h fit ---
Tp = T - OFF                                        # PST clock
keep = T.hour != SEAM_UTC
H = pd.DataFrame({k: v for k, v in VARS.items()}, index=Tp)
H['day'], H['hod'] = Tp.normalize(), Tp.hour
H = H[keep]
counts = H.groupby('day').size()
days = counts.index[counts == 23]                   # full PST days only

w = 2 * np.pi / 24.0
rows = []
for d in days:
    g = H[H['day'] == d]
    X = np.column_stack([np.ones(len(g)), np.cos(w * g['hod']), np.sin(w * g['hod'])])
    r = {'day': d}
    for k in VARS:
        ok = np.isfinite(g[k].values)
        if ok.sum() < 20:
            for q in ['_mean', '_A', '_peak', '_range']:
                r[k + q] = np.nan
            continue
        c = np.linalg.lstsq(X[ok], g[k].values[ok], rcond=None)[0]
        r[k + '_mean'] = c[0]
        r[k + '_A'] = np.hypot(c[1], c[2])
        r[k + '_peak'] = (np.degrees(np.arctan2(c[2], c[1])) % 360) / 15.0   # PST hour of max
        r[k + '_range'] = g[k].max() - g[k].min()
    rows.append(r)
D = pd.DataFrame(rows).set_index('day')
D.to_csv(out_dir / 'daily_forcing.csv')

# ------------------------------------------------------------ numbers ---
season = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
          6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}
D['season'] = [season[x] for x in D.index.month]


def circ_med_hour(h, a):
    """amplitude-weighted circular mean hour"""
    ok = np.isfinite(h) & np.isfinite(a)
    z = np.sum(a[ok] * np.exp(1j * 2 * np.pi * h[ok] / 24))
    return (np.angle(z) * 24 / (2 * np.pi)) % 24


print('per-day 24 h harmonic (PST days, %d days); median A, IQR; amplitude-weighted mean peak hour [PST]' % len(D))
for k in VARS:
    print(k)
    for s in ['DJF', 'MAM', 'JJA', 'SON', 'all']:
        g = D if s == 'all' else D[D['season'] == s]
        q = g[k + '_A'].quantile([.25, .5, .75]).values
        print('  %-4s A %.4g (%.4g-%.4g)  range med %.4g  peak %.1f h  | mean %.4g'
              % (s, q[1], q[0], q[2], g[k + '_range'].median(),
                 circ_med_hour(g[k + '_peak'].values, g[k + '_A'].values), g[k + '_mean'].median()))
print('daily amplitude correlations: r(A tau_al, A shflux) %+.2f, r(A tau_cr, A shflux) %+.2f, r(A tau_al, A tau_cr) %+.2f'
      % (D['tau_al_A'].corr(D['shflux_A']), D['tau_cr_A'].corr(D['shflux_A']), D['tau_al_A'].corr(D['tau_cr_A'])))
for c in CUR:
    print('r(A %s, A forcing): %s;  r(A %s, A u_lo) %+.2f' % (c, ', '.join('%s %+.2f' % (k, D[c + '_A'].corr(D[k + '_A']))
          for k in FORC), c, D[c + '_A'].corr(D['u_lo_A'])))

# ------------------------------------------------------------ figure 1: time series ---
fig, axs = plt.subplots(13, 1, figsize=(13, 24), sharex=True,
                        gridspec_kw=dict(height_ratios=[1.3, 1, .8] * 3 + [1, .8] * 2))
for i, k in enumerate(FORC):
    a0, a1, a2 = axs[3 * i], axs[3 * i + 1], axs[3 * i + 2]
    v = VARS[k].copy()
    v[T.hour == SEAM_UTC] = np.nan
    a0.plot(Tp, v, color='0.7', lw=0.4, label='hourly')
    a0.plot(Tp, zfun.lowpass(VARS[k].astype(float), f='godin'), color='k', lw=1.1, label='Godin')
    a0.axhline(0, color='k', lw=0.5)
    a0.set_ylabel(LAB[k])
    lim = np.nanpercentile(np.abs(v), 99.5)
    a0.set_ylim(-lim, lim)
    a1.plot(D.index, D[k + '_A'], color=COL[k], lw=0.7, alpha=0.6, label='daily')
    a1.plot(D.index, D[k + '_A'].rolling(30, center=True, min_periods=15).median(),
            color=COL[k], lw=2, label='30-d running median')
    a1.set_ylabel('24 h amplitude')
    a1.set_ylim(bottom=0)
    al = np.clip(D[k + '_A'] / D[k + '_A'].quantile(0.9), 0.05, 1)
    a2.scatter(D.index, D[k + '_peak'], s=6, c=COL[k], alpha=al.values, lw=0)
    a2.set_ylim(0, 24)
    a2.set_yticks([0, 6, 12, 18, 24])
    a2.set_ylabel('peak %s\n[h PST]' % PEAKLAB[k])
    for a in (a0, a1, a2):
        a.grid(**GRID)
    a0.legend(loc='upper left', fontsize=8, ncol=2, frameon=False)
    a1.legend(loc='upper left', fontsize=8, ncol=2, frameon=False)
for i, k in enumerate(CUR):
    a1, a2 = axs[9 + 2 * i], axs[10 + 2 * i]
    a1.plot(D.index, D[k + '_A'], color=COL[k], lw=0.7, alpha=0.6, label='daily')
    a1.plot(D.index, D[k + '_A'].rolling(30, center=True, min_periods=15).median(),
            color=COL[k], lw=2, label='30-d running median')
    a1.set_ylabel(LAB[k].split('\n')[0].replace(' [cm/s]', '') + '\n24 h amp. [cm/s]')
    a1.set_ylim(bottom=0)
    a1.legend(loc='upper left', fontsize=8, ncol=2, frameon=False)
    al = np.clip(D[k + '_A'] / D[k + '_A'].quantile(0.9), 0.05, 1).fillna(0)
    a2.scatter(D.index, D[k + '_peak'], s=6, c=COL[k], alpha=al.values, lw=0)
    a2.set_ylim(0, 24)
    a2.set_yticks([0, 6, 12, 18, 24])
    a2.set_ylabel('peak inflow\n[h PST]')
    for a in (a1, a2):
        a.grid(**GRID)
axs[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
axs[-1].set_xlim(D.index[0], D.index[-1])
axs[0].set_title('Penn Cove cove-mean surface forcing and pc_lj tide-removed current: daily (24 h) cycle, %s (PST days, 00 UTC dropped)' % GTAGEX)
fig.tight_layout()
fig.savefig(out_dir / 'daily_forcing_ts.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------ figure 2: day x hour ---
fig, axs = plt.subplots(5, 1, figsize=(13, 16), sharex=True)
for ax, k in zip(axs, VARS):
    P = H.pivot_table(index='hod', columns='day', values=k).reindex(index=range(24), columns=days)
    A = P - P.mean(axis=0)
    lim = np.nanpercentile(np.abs(A.values), 98)
    pc = ax.pcolormesh(mdates.date2num(days), np.arange(24), A.values, shading='nearest',
                       cmap='RdBu_r', vmin=-lim, vmax=lim)
    ax.set_ylim(-0.5, 23.5)
    ax.set_yticks([0, 6, 12, 18])
    ax.set_ylabel('hour [PST]')
    ax.set_title(LAB[k].replace('\n', ' ') + ' minus day mean', fontsize=10, loc='left')
    fig.colorbar(pc, ax=ax, pad=0.01)
axs[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
fig.suptitle('Penn Cove daily cycle by hour of day (16 PST = 00 UTC seam, blank)')
fig.tight_layout()
fig.savefig(out_dir / 'daily_forcing_hod.png', dpi=200, transparent=True)
plt.close(fig)
print('saved', out_dir)
