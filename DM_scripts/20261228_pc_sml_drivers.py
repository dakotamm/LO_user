"""
Surface-mixed-layer depth at the Penn Cove sections (pc_cp | pc_lj | pc_lp) of
wb1_t0_xn11abbur00, 2024-2025, against the wind stress and the surface heat flux:
are the deep surface-mixing events in AKs_mid_hovmoller.png wind, cooling, or both?

SML DEPTH, hourly, at each of the two central faces (mid-channel profiles cached by
20261228_pc_mix_sections_ts.py, interior w-levels): walk down from the top interior
w-level while AKs > AKS_ACT; the depth below the surface of the last level that passes.
0 if the top level already fails; the full interior column if every level passes.
Mean of the two faces, then Godin -> daily 12:00.

FORCING, cove means, hourly then Godin -> daily 12:00:
  |tau|   magnitude of the stress ROMS applied (tau_cove.npz, along + cross) [Pa];
          the magnitude is taken hourly, before the filter
  shflux  surface net heat flux [W/m2], + into the ocean (- = cooling), over the
          same cove cells as tau (box rho columns <= 30)

FIGURES  LO_output/DM_outs/20261228_pc_sml_drivers/
  sml_drivers_ts.png      |tau|, shflux, SML depth at the 3 sections; days with SML
                          depth > DEEP at any section shaded in every panel
  sml_drivers_scatter.png daily SML depth vs |tau|, coloured by shflux, per section

run 20261228_pc_sml_drivers.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
AKS_ACT = 1.0e-4                    # same threshold as the active-mixing share
DEEP = 5.0                          # [m] a 'deep' surface-mixing day (daily SML depth peaks ~10 m)

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
mix_fn = Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_mix_%s_%s.nc' % (DS0, DS1))
out_dir = DM / '20261228_pc_sml_drivers'
out_dir.mkdir(parents=True, exist_ok=True)


def godin_noon(a, t):
    """Godin along axis 0 (hourly snapshots stamped hh:00), sampled at 12:00."""
    f = zfun.lowpass(np.asarray(a, dtype=float), f='godin')
    i12 = np.where(t.hour.values == 12)[0]
    return f[i12], t[i12]


# ------------------------------------------------------------ SML depth, hourly ---
zc = np.load(DM / '20261228_pc_mix_sections_ts' / 'mix_hourly.npz')
T = pd.DatetimeIndex(zc['t'])
SML = {}
for sn in SECTS:
    A, D = zc[sn + '|prof_AKs'], zc[sn + '|prof_dep']        # (t, w, 2), w = 0 deepest interior
    act = (A > AKS_ACT)[:, ::-1, :]                           # top first
    nact = np.cumprod(act, axis=1).sum(axis=1)               # levels connected to the top (t, 2)
    Dt = D[:, ::-1, :]
    sml = np.where(nact > 0, np.take_along_axis(Dt, np.maximum(nact - 1, 0)[:, None, :], axis=1)[:, 0, :], 0.0)
    SML[sn] = sml.mean(axis=1)

# ------------------------------------------------------------ forcing, hourly ---
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
assert np.array_equal(zt['t'], zc['t'])
tmag = np.hypot(zt['tau'].astype(float), zt['tau_cr'].astype(float))
m = xr.open_dataset(mix_fn)
assert np.array_equal(m.ocean_time.values, zc['t'])
cove = m.mask_rho.values == 1
cove[:, 31:] = False                                         # rho columns <= 30, as tau_cove
shf = np.nanmean(m.shflux.values[:, cove], axis=1)
m.close()

# ------------------------------------------------------------ daily (Godin) ---
td = godin_noon(tmag, T)[1]
DAY = pd.DataFrame({'tau': godin_noon(tmag, T)[0], 'shflux': godin_noon(shf, T)[0]}, index=td)
for sn in SECTS:
    DAY['sml_' + sn] = godin_noon(SML[sn], T)[0]
DAY = DAY.dropna()
DAY.to_csv(out_dir / 'sml_drivers_daily.csv', float_format='%.4e')
deep = (DAY[['sml_' + sn for sn in SECTS]] > DEEP).any(axis=1)

print('daily (Godin) SML depth: mean, 90th pct [m]; r with |tau|, with shflux; (partial r each, other held)')
for sn in SECTS:
    s = DAY['sml_' + sn]
    r_t, r_q = s.corr(DAY['tau']), s.corr(DAY['shflux'])
    r_tq = DAY['tau'].corr(DAY['shflux'])
    pr_t = (r_t - r_q * r_tq) / np.sqrt((1 - r_q**2) * (1 - r_tq**2))
    pr_q = (r_q - r_t * r_tq) / np.sqrt((1 - r_t**2) * (1 - r_tq**2))
    print('  %-6s %4.1f %4.1f   r_tau %+.2f  r_shflux %+.2f   (partial %+.2f / %+.2f)'
          % (sn, s.mean(), s.quantile(0.9), r_t, r_q, pr_t, pr_q))
pct = lambda x, v: 100 * (DAY[x] < v).mean()
print('\n%d days with SML depth > %.0f m at any section (r |tau| vs shflux all days %+.2f)'
      % (deep.sum(), DEEP, DAY['tau'].corr(DAY['shflux'])))
print('  |tau| on deep days: median %.3f Pa (all days %.3f); median percentile %.0f'
      % (DAY['tau'][deep].median(), DAY['tau'].median(), np.median([pct('tau', v) for v in DAY['tau'][deep]])))
print('  shflux on deep days: median %+.0f W/m2 (all days %+.0f); share cooling %.0f%% (all days %.0f%%)'
      % (DAY['shflux'][deep].median(), DAY['shflux'].median(),
         100 * (DAY['shflux'][deep] < 0).mean(), 100 * (DAY['shflux'] < 0).mean()))

# ---------------------------------------------------------------- figures ---
plt.close('all')
NAME = {'pc_cp': 'pc_cp (Coupeville)', 'pc_lj': 'pc_lj (middle)', 'pc_lp': 'pc_lp (mouth)'}
CS = {'pc_cp': '#0072B2', 'pc_lj': '#009E73', 'pc_lp': '#D55E00'}
fmt = mdates.DateFormatter('%Y-%m')
dd = DAY.index[deep]

# 1. time series, deep days shaded
fig, axs = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
for ax in axs:
    for d in dd:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color='#F7DFB0', lw=0, zorder=0)
    ax.grid(True, color='0.85', lw=0.6)
    ax.xaxis.set_major_formatter(fmt)
axs[0].plot(T, tmag, color='0.75', lw=0.3, rasterized=True)
axs[0].plot(DAY.index, DAY['tau'], color='k', lw=1.4)
axs[0].set_ylabel('|$\\tau$| [Pa]')
axs[0].set_title('a  cove-mean wind stress magnitude ROMS applied (light hourly, dark Godin)', loc='left', fontsize=10)
axs[1].plot(T, shf, color='0.75', lw=0.3, rasterized=True)
axs[1].plot(DAY.index, DAY['shflux'], color='k', lw=1.4)
axs[1].axhline(0, color='k', lw=0.6)
axs[1].set_ylabel('shflux [W m$^{-2}$]')
axs[1].set_title('b  cove-mean surface net heat flux, + into the ocean (light hourly, dark Godin)', loc='left', fontsize=10)
for sn in SECTS:
    axs[2].plot(DAY.index, DAY['sml_' + sn], color=CS[sn], lw=1.4, label=NAME[sn])
axs[2].axhline(DEEP, color='k', lw=0.8, ls='--')
axs[2].invert_yaxis()
axs[2].set_ylabel('SML depth [m]')
axs[2].set_title('c  mid-channel surface mixed layer (AKs > %.0e connected to the top), Godin; '
                 'shaded: > %.0f m at any section (%d days)' % (AKS_ACT, DEEP, deep.sum()), loc='left', fontsize=10)
axs[2].legend(ncol=3, fontsize=9, loc='lower left')
axs[2].set_xlim(T[0], T[-1])
fig.suptitle('%s: surface mixed layer at the Penn Cove sections vs wind stress and surface heat flux' % GTAGEX,
             fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'sml_drivers_ts.png', dpi=150, transparent=True)
plt.close(fig)

# 2. scatter, SML depth vs |tau| coloured by shflux
lim = np.nanpercentile(np.abs(DAY['shflux']), 98)
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True, layout='constrained')
for ax, sn in zip(axs, SECTS):
    sc = ax.scatter(DAY['tau'], DAY['sml_' + sn], c=DAY['shflux'], s=12, cmap='RdBu_r',
                    norm=mcolors.TwoSlopeNorm(0, -lim, lim), edgecolor='none')
    ax.axhline(DEEP, color='k', lw=0.8, ls='--')
    ax.set_title('%s   r = %+.2f' % (NAME[sn], DAY['sml_' + sn].corr(DAY['tau'])), loc='left', fontsize=10)
    ax.set_xlabel('|$\\tau$| [Pa], Godin')
    ax.grid(True, color='0.85', lw=0.6)
axs[0].set_ylabel('SML depth [m], Godin')
axs[0].invert_yaxis()
fig.colorbar(sc, ax=axs, pad=0.01, label='shflux [W m$^{-2}$] (blue = cooling)')
fig.suptitle('%s: daily surface-mixed-layer depth vs wind stress, coloured by surface heat flux' % GTAGEX, fontsize=12)
fig.savefig(out_dir / 'sml_drivers_scatter.png', dpi=150, transparent=True)
plt.close(fig)
print('\nsaved to %s' % out_dir)
