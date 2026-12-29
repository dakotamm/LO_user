"""
Time series of the squared buoyancy frequency N^2 at the Penn Cove sections
(pc_cp | pc_lj | pc_lp, west to east) of wb1_t0_xn11abbur00, 2024-2025, from
the hourly tef2 extractions_avg (wb1_pc1).

N^2, hourly, per face, between the centres of cells k and k+1 (as in
20261103_pc_section_strat.py):
    N^2 = -(g / rho0) * (sigma0[k+1] - sigma0[k]) / (z[k+1] - z[k])
sigma0 from TEOS-10 (SA from SP, CT from potential temp), rho0 = 1025.
Cell-centre depths come from DZ (zeta included).

TWO SECTION NUMBERS, each hourly and Godin-filtered:
  xsec   cross-sectional average: every interface of every face, weighted by
         its area (layer thickness x face width dd). Equals g/rho0 times the
         area-weighted mean vertical density gradient.
  mid    mid-channel: the two central faces (p = n/2-1, n/2), thickness-
         weighted column mean of each, then averaged. A column mean of N^2 is
         g/rho0 x (sigma_bot - sigma_top) / (z_top - z_bot) over the cell centres.
  plus the column MAX N^2 at mid-channel (the peak of the profile).

FIGURES  LO_output/DM_outs/20261228_pc_N2_sections_ts/
  N2_sections_ts.png      rows = sections: hourly (faint) + Godin, xsec and mid
  N2_mid_hovmoller.png    rows = sections: Godin mid-channel N^2(depth, t), 1 m bins
  N2_sections_daily.csv   Godin values at 12:00 UTC, every section and metric

run 20261228_pc_N2_sections_ts.py
"""
import argparse
import warnings

import gsw
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

warnings.simplefilter('ignore')
p = argparse.ArgumentParser()
p.add_argument('-gtx', '--gtagex', default='wb1_t0_xn11abbur00', type=str)
p.add_argument('-0', '--ds0', default='2024.01.01', type=str)
p.add_argument('-1', '--ds1', default='2025.12.31', type=str)
p.add_argument('-sects', default='pc_cp,pc_lj,pc_lp', type=str)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
SECTS = args.sects.split(',')
G, RHO0 = 9.81, 1025.0
LON, LAT = -122.69, 48.23
DBIN = 1.0                                  # Hovmoller bin [m]

in_dir = (Ldir['LOo'] / 'extract' / args.gtagex / 'tef2'
          / ('extractions_avg_%s_%s' % (args.ds0, args.ds1)))
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_N2_sections_ts'
Lfun.make_dir(out_dir)


# ------------------------------------------------------- hourly N2 per face ---
def godin_noon(a, t):
    """Godin along axis 0 (hourly, stamped hh:30), then the 11:30/12:30 mean."""
    f = zfun.lowpass(a.astype(float), f='godin')
    hr = t.hour.values
    i11 = np.where(hr == 11)[0]
    i11 = i11[(i11 + 1 < len(t))]
    return 0.5 * (f[i11] + f[i11 + 1]), t[i11] + pd.Timedelta(minutes=30)


HR, DAY, HOV = {}, {}, {}
for sn in SECTS:
    ds = xr.open_dataset(in_dir / (sn + '.nc'))
    t = pd.DatetimeIndex(ds.time.values)
    salt, temp, DZ = ds.salt.values, ds.temp.values, ds.DZ.values   # (t, z, p), k=0 bottom
    dd = ds.dd.values
    ds.close()
    dry = temp == 0                                  # avg files: dry hours written as 0
    salt[dry], temp[dry] = np.nan, np.nan
    # cell-centre depth below the surface, and the interface (between centres) depth
    dtop = np.cumsum(DZ[:, ::-1], axis=1)[:, ::-1] - DZ          # depth of each cell's top
    dc = dtop + 0.5 * DZ                                          # centre depth (+ down)
    di = 0.5 * (dc[:, 1:] + dc[:, :-1])                           # (t, z-1, p)
    dzr = dc[:, :-1] - dc[:, 1:]                                  # centre-to-centre [m] > 0
    SA = gsw.SA_from_SP(salt, dc, LON, LAT)
    sig = gsw.sigma0(SA, gsw.CT_from_pt(SA, temp))
    del salt, temp, SA
    # k+1 is above k: N2 = -(g/rho0) dsig/dz, z up  ->  (g/rho0)(sig_k - sig_k+1)/dzr
    N2 = (G / RHO0) * (sig[:, :-1] - sig[:, 1:]) / dzr           # (t, z-1, p) [1/s2]

    # cross-sectional (area-weighted) mean
    w = np.where(np.isfinite(N2), dzr * dd[None, None, :], 0)
    xsec = np.nansum(N2 * w, axis=(1, 2)) / np.where(w.sum(axis=(1, 2)) > 0, w.sum(axis=(1, 2)), np.nan)

    # mid-channel: the two central faces
    npf = len(dd)
    pm = [npf // 2 - 1, npf // 2]
    wc = np.where(np.isfinite(N2[:, :, pm]), dzr[:, :, pm], 0)
    colmean = np.nansum(N2[:, :, pm] * wc, axis=1) / np.where(wc.sum(axis=1) > 0, wc.sum(axis=1), np.nan)
    mid = np.nanmean(colmean, axis=1)
    midmax = np.nanmean(np.nanmax(N2[:, :, pm], axis=1), axis=1)

    HR[sn] = pd.DataFrame(dict(xsec=xsec, mid=mid, midmax=midmax), index=t)
    df = pd.DataFrame(index=godin_noon(xsec, t)[1])
    for k in HR[sn].columns:
        df[k] = godin_noon(HR[sn][k].values, t)[0]
    DAY[sn] = df

    # Hovmoller: Godin per sigma level (N2 and its depth) at the two central faces,
    # daily noon, then each face interpolated onto 1 m bins and the two averaged
    N2f, td = godin_noon(N2[:, :, pm], t)
    dif, _ = godin_noon(di[:, :, pm], t)
    hmax = np.nanmax(dif)
    zb = np.arange(0.5 * DBIN, hmax + DBIN, DBIN)
    H = np.full((len(td), len(zb), 2), np.nan)
    for i in range(len(td)):
        for j in range(2):
            x, y = dif[i, ::-1, j], N2f[i, ::-1, j]               # shallow -> deep
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 1:
                H[i, :, j] = np.interp(zb, x[ok], y[ok], left=np.nan, right=np.nan)
    HOV[sn] = dict(t=td, z=zb, N2=np.nanmean(H, axis=2))
    print('%-6s %2d faces, mid = p%d,p%d (h %.1f, %.1f m)' % (
        sn, npf, pm[0], pm[1], *xr.open_dataset(in_dir / (sn + '.nc')).h.values[pm]), flush=True)
    del N2, sig, DZ, dtop, dc, di, dzr, w, wc

pd.concat({sn: DAY[sn] for sn in SECTS}, axis=1).to_csv(
    out_dir / 'N2_sections_daily.csv', float_format='%.4e')
print('\nmean N2 [1e-3 s-2]: Godin daily   (monthly min / max of the mean)')
for sn in SECTS:
    mo = DAY[sn].groupby(DAY[sn].index.month).mean() * 1e3
    print('%-6s ' % sn + '  '.join('%s %5.2f (%4.2f m%d / %4.2f m%d)' % (
        k, 1e3 * DAY[sn][k].mean(), mo[k].min(), mo[k].idxmin(), mo[k].max(), mo[k].idxmax())
        for k in ['xsec', 'mid', 'midmax']))

# ---------------------------------------------------------------- figures ---
plt.close('all')
NAME = {'pc_cp': 'pc_cp (Coupeville)', 'pc_lj': 'pc_lj (middle)', 'pc_lp': 'pc_lp (mouth)',
        'skagit_sp': 'skagit_sp', 'sp_mid': 'sp_mid'}
CM = {'xsec': 'k', 'mid': '#D55E00', 'midmax': '#08519C'}          # Godin
CH = {'xsec': '0.72', 'mid': '#F5C29B', 'midmax': '#A9CDEB'}         # hourly, light tints
LAB = {'xsec': 'cross-section mean', 'mid': 'mid-channel column mean',
       'midmax': 'mid-channel column max'}
fmt = mdates.DateFormatter('%Y-%m')

# 1. line time series, hourly faint + Godin
fig, axs = plt.subplots(len(SECTS), 1, figsize=(15, 3.2 * len(SECTS)), sharex=True, sharey=True)
for ax, sn in zip(np.atleast_1d(axs), SECTS):
    for k in ['midmax', 'mid', 'xsec']:
        ax.plot(HR[sn].index, HR[sn][k], color=CH[k], lw=0.3, zorder=1, rasterized=True)
    for k in ['midmax', 'mid', 'xsec']:
        ax.plot(DAY[sn].index, DAY[sn][k], color=CM[k], lw=1.6, zorder=3,
                label=LAB[k] + ' (Godin)')
    ax.set_yscale('log')
    ax.set_title(NAME[sn], loc='left', fontsize=11)
    ax.set_ylabel('$N^2$ [s$^{-2}$]')
    ax.grid(True, which='major', color='0.85', lw=0.6)
    ax.xaxis.set_major_formatter(fmt)
lo = 0.7 * min(np.nanmin(DAY[sn][k]) for sn in SECTS for k in ['xsec', 'mid'])
hi = max(np.nanpercentile(HR[sn]['midmax'], 99.9) for sn in SECTS)
np.atleast_1d(axs)[0].set_ylim(max(lo, 1e-6), hi)
np.atleast_1d(axs)[0].legend(ncol=3, fontsize=9, loc='lower left', bbox_to_anchor=(0, 1.08),
                             frameon=False)
fig.suptitle('%s: buoyancy frequency $N^2$ at the Penn Cove sections '
             '(light = hourly)' % args.gtagex, fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'N2_sections_ts.png', dpi=150, transparent=True)
plt.close(fig)

# 2. Hovmoller of the Godin mid-channel profile
vmin = 1e-5
vmax = 10 ** np.ceil(np.log10(max(np.nanpercentile(HOV[sn]['N2'], 99.5) for sn in SECTS)))
fig, axs = plt.subplots(len(SECTS), 1, figsize=(15, 3.2 * len(SECTS)), sharex=True)
for ax, sn in zip(np.atleast_1d(axs), SECTS):
    hv = HOV[sn]
    cs = ax.pcolormesh(hv['t'], hv['z'], np.clip(hv['N2'], vmin, None).T, shading='nearest',
                       cmap='viridis', norm=mcolors.LogNorm(vmin, vmax))
    full = np.isfinite(hv['N2']).mean(axis=0) >= 0.98        # filled on ~every day (Godin ends are NaN)
    ax.set_ylim(hv['z'][full].max() + 0.5 * DBIN, 0)
    ax.set_title(NAME[sn] + ', mid-channel', loc='left', fontsize=11)
    ax.set_ylabel('depth [m]')
    ax.xaxis.set_major_formatter(fmt)
    fig.colorbar(cs, ax=ax, pad=0.01, label='$N^2$ [s$^{-2}$]')
fig.suptitle('%s: Godin-filtered mid-channel $N^2$ (daily 12:00, 1 m bins, '
             'values < %.0e shown at the floor)' % (args.gtagex, vmin), fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'N2_mid_hovmoller.png', dpi=150, transparent=True)
plt.close(fig)
print('\nsaved to %s' % out_dir)
