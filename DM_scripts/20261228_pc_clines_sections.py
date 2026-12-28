"""
Pycnocline, halocline, thermocline and oxycline depth at the Penn Cove /
Saratoga TEF sections (wb1_pc1): pc_lj, pc_cp, pc_lp (cove) and skagit_sp,
sp_mid (the two ends of the Saratoga-head segment pc_lp_p). Mac, from the
hourly tef2 extractions_avg. Segment/map version: 20261228_pc_clines_reduce.py
(apogee) + 20261228_pc_clines_plot.py (Mac).

DEFINITION (one rule for all four, extending 20260811_pc_pycnocline_cp_mid.py)
Per face, on the Godin-filtered profile (filtered per sigma level, sampled
daily 12:00 UTC -- the same thing lowpassed.nc gives the segment version):
each interface between sigma levels k and k+1 carries a weight equal to the
property JUMP across it,
    sigma0, salt   w = max(X_below - X_above, 0)   only stable jumps vote
    DO             w = max(DO_above - DO_below, 0) only DO falling with depth
                                                   votes (= the 20261218 oxycline
                                                   sign convention)
    temp           w = |T_below - T_above|         either sign: the winter
                                                   column is inverted
and the cline depth is
    z_50   depth below the surface that splits sum(w) in half (primary)
    z_max  depth of the interface with the largest GRADIENT w/dz (classic,
           quantized to the 30 levels)
    W      sum(w) = total contrast the cline carries (kg m-3, g kg-1, degC,
           mg L-1)
Days with W below WEAK (per property) are flagged: a depth found in a
near-uniform column is noise, and the section mean uses only strong faces.

SECTION VALUE  width-weighted (dd) mean of z_50 over the faces that are
strong that day; frac_strong carries the width fraction that voted.

OUTPUT  LO_output/DM_outs/20261228_pc_clines_sections/
  clines_daily_<sect>.csv (per section), clines_sections_ts.png,
  clines_sections_monthly.png

run 20261228_pc_clines_sections.py
"""
import argparse
import warnings

import gsw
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
p.add_argument('-sects', default='pc_lj,pc_cp,pc_lp,skagit_sp,sp_mid', type=str)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
SECTS = args.sects.split(',')
LON0, LAT0 = -122.68, 48.22                 # for SP->SA only; negligible
DO_MMOL_TO_MGL = 32.0 / 1000.0
PROPS = ['sigma0', 'salt', 'temp', 'DO']
NAME = {'sigma0': 'pycnocline', 'salt': 'halocline', 'temp': 'thermocline',
        'DO': 'oxycline'}
MODE = {'sigma0': 'down', 'salt': 'down', 'temp': 'abs', 'DO': 'up'}
WEAK = {'sigma0': 0.5, 'salt': 0.5, 'temp': 0.5, 'DO': 1.0}
UNIT = {'sigma0': 'kg m$^{-3}$', 'salt': 'g kg$^{-1}$', 'temp': '$^\\circ$C',
        'DO': 'mg L$^{-1}$'}

in_dir = (Ldir['LOo'] / 'extract' / args.gtagex / 'tef2'
          / ('extractions_avg_%s_%s' % (args.ds0, args.ds1)))
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_clines_sections'
Lfun.make_dir(out_dir)


# ------------------------------------------------------------ the clines ---
def clines(X, DZ, mode):
    """X, DZ (N, M): N sigma levels (k=0 bottom), M columns.
    Returns z_50, z_max, W (each (M,)); depths positive down from the surface.
    NaN where the column has NaN or no weight."""
    Dtop = np.cumsum(DZ[::-1], axis=0)[::-1]        # depth of each cell's bottom face
    d = Dtop[1:]                                     # interface k|k+1, (N-1, M)
    jump = X[:-1] - X[1:]                            # below minus above
    if mode == 'down':
        w = np.clip(jump, 0, None)
    elif mode == 'up':
        w = np.clip(-jump, 0, None)
    else:
        w = np.abs(jump)
    W = w.sum(axis=0)
    # z_max: largest gradient, not largest jump (levels are unevenly spaced)
    g = w / (0.5 * (DZ[:-1] + DZ[1:]))
    kmax = np.argmax(np.where(np.isfinite(g), g, -1), axis=0)
    col = np.arange(X.shape[1])
    z_max = d[kmax, col]
    # z_50: weighted median, surface first; linear between interfaces
    dr, wr = d[::-1], w[::-1]
    cdf = np.cumsum(wr, axis=0) / np.where(W > 0, W, 1)
    i1 = np.argmax(cdf >= 0.5, axis=0)
    i0 = np.maximum(i1 - 1, 0)
    c1, c0 = cdf[i1, col], np.where(i1 > 0, cdf[i0, col], 0.0)
    d1 = dr[i1, col]
    d0 = np.where(i1 > 0, dr[i0, col], d1)          # first interface: z_50 = its depth
    z_50 = d0 + (0.5 - c0) / np.where(c1 > c0, c1 - c0, 1) * (d1 - d0)
    bad = ~np.isfinite(W) | (W <= 0)
    for a in (z_50, z_max):
        a[bad] = np.nan
    return z_50, z_max, W


# ------------------------------------------------- per section, per face ---
def godin_noon(a, t):
    """Godin along axis 0 (hourly, stamped hh:30), then the 11:30/12:30 mean."""
    f = zfun.lowpass(a.astype(float), f='godin')
    hr = t.hour.values
    i11 = np.where(hr == 11)[0]
    i11 = i11[(i11 + 1 < len(t))]
    return 0.5 * (f[i11] + f[i11 + 1]), t[i11] + pd.Timedelta(minutes=30)


RES = {}
for sn in SECTS:
    ds = xr.open_dataset(in_dir / (sn + '.nc'))
    t = pd.DatetimeIndex(ds.time.values)
    salt, temp = ds.salt.values, ds.temp.values
    oxy = ds.oxygen.values * DO_MMOL_TO_MGL
    DZ = ds.DZ.values
    h, dd = ds.h.values, ds.dd.values
    ds.close()
    dry = temp == 0                                  # avg files: dry hours written as 0
    for a in (salt, temp, oxy):
        a[dry] = np.nan
    F = {}
    for k, a in [('salt', salt), ('temp', temp), ('DO', oxy), ('DZ', DZ)]:
        F[k], td = godin_noon(a, t)
    del salt, temp, oxy, DZ
    SA = gsw.SA_from_SP(F['salt'], 0, LON0, LAT0)
    CT = gsw.CT_from_pt(SA, F['temp'])
    F['sigma0'] = gsw.sigma0(SA, CT)
    nd, N, npf = F['DZ'].shape
    out = dict(t=td, h=h, dd=dd, H=F['DZ'].sum(axis=1))      # H (nd, p)
    for pr in PROPS:
        X = np.moveaxis(F[pr], 1, 0).reshape(N, nd * npf)
        D = np.moveaxis(F['DZ'], 1, 0).reshape(N, nd * npf)
        z50, zmx, W = (v.reshape(nd, npf) for v in clines(X, D, MODE[pr]))
        out[pr] = dict(z50=z50, zmax=zmx, W=W, strong=W >= WEAK[pr])
    RES[sn] = out
    print('%-9s %2d faces, %d days' % (sn, npf, nd), flush=True)

np.savez(out_dir / 'clines_faces.npz',
         **{'%s__%s__%s' % (sn, pr, k): RES[sn][pr][k]
            for sn in SECTS for pr in PROPS for k in ['z50', 'zmax', 'W']},
         **{'%s__%s' % (sn, k): RES[sn][k] for sn in SECTS for k in ['h', 'dd', 'H']},
         t=np.array(RES[SECTS[0]]['t'], dtype='datetime64[s]'))


# ------------------------------------------- section = width-weighted mean ---
def wmean(a, w):
    w = np.where(np.isfinite(a), w, 0)
    return np.where(w.sum(1) > 0, np.nansum(a * w, 1) / np.maximum(w.sum(1), 1e-12), np.nan)


SEC = {}
for sn in SECTS:
    r = RES[sn]
    df = pd.DataFrame(index=r['t'])
    df['H'] = wmean(r['H'], np.broadcast_to(r['dd'], r['H'].shape))
    for pr in PROPS:
        q = r[pr]
        wd = np.broadcast_to(r['dd'], q['W'].shape) * q['strong']
        df[pr + '_z50'] = wmean(q['z50'], wd)
        df[pr + '_zmax'] = wmean(q['zmax'], wd)
        df[pr + '_W'] = wmean(q['W'], np.broadcast_to(r['dd'], q['W'].shape))
        df[pr + '_frac_strong'] = (wd.sum(1) / r['dd'].sum())
    SEC[sn] = df
    df.to_csv(out_dir / ('clines_daily_%s.csv' % sn), float_format='%.4f')


# ---------------------------------------------------------------- summary ---
print('\nmean z_50 [m] (sd) | %% days with any strong face | mean contrast W')
print('%-9s %6s ' % ('section', 'H') + ' '.join('%22s' % NAME[pr] for pr in PROPS))
for sn in SECTS:
    df = SEC[sn]
    s = '%-9s %6.1f ' % (sn, df.H.mean())
    for pr in PROPS:
        s += ' %5.1f (%3.1f) %3.0f%% %5.2f' % (
            df[pr + '_z50'].mean(), df[pr + '_z50'].std(),
            100 * (df[pr + '_frac_strong'] > 0).mean(), df[pr + '_W'].mean())
    print(s)
print('\nmonthly mean z_50 [m], shallowest / deepest month')
for sn in SECTS:
    mo = SEC[sn].groupby(SEC[sn].index.month).mean()
    print('%-9s ' % sn + '  '.join('%s %4.1f(m%d)/%4.1f(m%d)' % (
        NAME[pr][:5], mo[pr + '_z50'].min(), mo[pr + '_z50'].idxmin(),
        mo[pr + '_z50'].max(), mo[pr + '_z50'].idxmax()) for pr in PROPS))

# ---------------------------------------------------------------- figures ---
plt.close('all')
CS = {'pc_lj': '#D55E00', 'pc_cp': '#E69F00', 'pc_lp': '#0072B2',
      'skagit_sp': '#009E73', 'sp_mid': '#555555'}
LS = {'pc_lj': '-', 'pc_cp': '-', 'pc_lp': '-', 'skagit_sp': '--', 'sp_mid': '--'}
CP = {'sigma0': 'k', 'salt': '#0072B2', 'temp': '#D55E00', 'DO': '#009E73'}
yl = max(np.nanpercentile(SEC[sn][pr + '_z50'], 99.5) for sn in SECTS for pr in PROPS)
yl = 5 * np.ceil(yl / 5)

# 1. time series + monthly cycle, one row per cline
fig, axs = plt.subplots(4, 2, figsize=(15, 12), gridspec_kw=dict(width_ratios=[4, 1]),
                        sharey=True)
for r, pr in enumerate(PROPS):
    ax, axm = axs[r]
    for sn in SECTS:
        df = SEC[sn]
        ax.plot(df.index, df[pr + '_z50'], color=CS[sn], ls=LS[sn], lw=1.1, label=sn)
        mo = df.groupby(df.index.month)[pr + '_z50']
        axm.plot(mo.mean().index, mo.mean().values, color=CS[sn], ls=LS[sn],
                 marker='o', ms=3, lw=1.3)
    ax.set_title('%s. %s depth $z_{50}$ (daily, Godin)' % ('abcd'[r], NAME[pr]),
                 loc='left', fontsize=11)
    axm.set_title('monthly mean', loc='left', fontsize=10)
    ax.set_ylabel('depth below surface [m]')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axm.set_xticks([1, 4, 7, 10])
    for a in (ax, axm):
        a.grid(True, color='0.85', lw=0.6)
axs[0, 0].set_ylim(yl, 0)
axs[0, 0].legend(ncol=5, fontsize=9, loc='lower left')
axs[-1, 1].set_xlabel('month')
fig.suptitle('%s: cline depths at the Penn Cove / Saratoga-head sections '
             '(faces with weak contrast excluded)' % args.gtagex, fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'clines_sections_ts.png', dpi=150, transparent=True)
plt.close(fig)

# 2. per section: the four clines' monthly cycles together, with the bed
fig, axs = plt.subplots(1, len(SECTS), figsize=(3.2 * len(SECTS), 4.6), sharey=False)
for ax, sn in zip(np.atleast_1d(axs), SECTS):
    df = SEC[sn]
    mo = df.groupby(df.index.month)
    for pr in PROPS:
        m, q25, q75 = (mo[pr + '_z50'].mean(), mo[pr + '_z50'].quantile(0.25),
                       mo[pr + '_z50'].quantile(0.75))
        ax.fill_between(m.index, q25, q75, color=CP[pr], alpha=0.12, lw=0)
        ax.plot(m.index, m.values, color=CP[pr], marker='o', ms=3, lw=1.5, label=NAME[pr])
    ax.axhline(df.H.mean(), color='0.4', ls=':', lw=1.2)
    ax.text(12, df.H.mean(), 'mean width-avg depth', ha='right', va='bottom',
            fontsize=7, color='0.4')
    ax.set_ylim(df.H.mean() * 1.05, 0)
    ax.set_title(sn, loc='left', fontsize=11)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel('month')
    ax.grid(True, color='0.85', lw=0.6)
np.atleast_1d(axs)[0].set_ylabel('depth below surface [m]')
np.atleast_1d(axs)[0].legend(fontsize=8, loc='lower left')
fig.suptitle('%s: monthly mean $z_{50}$ (band = 25th-75th pctl of days)' % args.gtagex,
             fontsize=11)
fig.tight_layout()
fig.savefig(out_dir / 'clines_sections_monthly.png', dpi=150, transparent=True)
plt.close(fig)
print('\nsaved to %s' % out_dir)
