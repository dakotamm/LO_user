"""
Map of the vertical velocity w across a fixed depth (default z = -10 m) in Penn Cove,
to see where the net upward transport implied by the layer budget happens
(below 10 m west of Long Point: net lateral inflow ~105 m3/s Jul-Sep, dV/dt = 0,
so ~105 m3/s must cross z = -10 m upward).

  source    pc_cove box (hourly ocean_his snapshots, true w on s_w levels, z_w stored)
            cove water only: box columns xi_rho <= 30 (the 13 Saratoga cells east of
            pc_lp dropped)
  w(-Z)     linear interpolation of w in z between the two s_w levels that bracket
            z = -Z, every hour, every column; columns shallower than Z are left out
  means     time mean over 2024-25 and over the window (default Jul 15 - Sep 15 of
            both years); m/d, + = upward
  check     area integral sum(w * dA) [m3/s] vs the budget's W across z = -Z
            (20261228_do_zbudget_segments.py, pc_cp_m + pc_cp_p + pc_lp_m)

OUTPUT  LO_output/DM_outs/20261228_pc_w_map/
    w_map_Z<Z>.png, w_map_Z<Z>.npz (mean fields, cached; delete to recompute)

RUN on the Mac:
    python 20261228_pc_w_map.py
"""

import argparse
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

parser = argparse.ArgumentParser()
parser.add_argument('-Z', type=float, default=10.0)
parser.add_argument('-w0', type=str, default='07-15')
parser.add_argument('-w1', type=str, default='09-15')
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
NCHUNK = 500                                   # hours per read
Ldir = Lfun.Lstart(gridname='wb1')
box_fn = Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_' + DSTR + '.nc')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_w_map'
out_dir.mkdir(parents=True, exist_ok=True)
cache = out_dir / ('w_map_Z%g_%s_%s.npz' % (args.Z, args.w0, args.w1))

ds = xr.open_dataset(box_fn)
XI = slice(0, 31)                              # xi_rho <= 30: cove water only
lon = ds.lon_rho.values[:, XI]
lat = ds.lat_rho.values[:, XI]
h = ds.h.values[:, XI]
mask = ds.mask_rho.values[:, XI] == 1
area = 1 / (ds.pm.values[:, XI] * ds.pn.values[:, XI])
t = pd.to_datetime(ds.ocean_time.values)
keep = t.year.isin([2024, 2025])               # drop the 2026-01-01 00:00 snapshot
mdv = np.array(t.strftime('%m-%d'))
inwin = keep & (mdv >= args.w0) & (mdv <= args.w1)

# ------------------------------------------------------------------ w at z = -Z, time means
if cache.exists():
    C = dict(np.load(cache))
    print('read cache ' + cache.name)
else:
    zc = -args.Z
    S = {k: np.zeros(h.shape) for k in ('all', 'win')}
    N = {k: np.zeros(h.shape) for k in ('all', 'win')}
    for n0 in range(0, len(t), NCHUNK):
        sl = slice(n0, min(n0 + NCHUNK, len(t)))
        w = ds.w[sl, :, :, XI].values.astype(float)          # (t, s_w, eta, xi)
        zw = ds.z_w[sl, :, :, XI].values
        k = (zw <= zc).sum(axis=1) - 1                       # level just below -Z
        ok = (k >= 0) & (k < zw.shape[1] - 1)                # -Z inside the column
        kk = np.clip(k, 0, zw.shape[1] - 2)[:, None]
        z0, z1 = np.take_along_axis(zw, kk, 1)[:, 0], np.take_along_axis(zw, kk + 1, 1)[:, 0]
        w0, w1 = np.take_along_axis(w, kk, 1)[:, 0], np.take_along_axis(w, kk + 1, 1)[:, 0]
        wz = np.where(ok, w0 + (w1 - w0) * (zc - z0) / (z1 - z0), np.nan)   # (t, eta, xi) m/s
        for key, sel in (('all', keep[sl]), ('win', inwin[sl])):
            x = wz[sel]
            S[key] += np.nansum(x, axis=0)
            N[key] += np.isfinite(x).sum(axis=0)
        print('  hours %d-%d of %d' % (sl.start, sl.stop, len(t)), flush=True)
    C = {}
    for key in ('all', 'win'):
        C[key] = np.where(N[key] > 0.5 * N[key].max(), S[key] / np.maximum(N[key], 1), np.nan)
        C['n_' + key] = N[key]
    np.savez(cache, **C)
ds.close()

# ------------------------------------------------------------------ check vs the budget
bud = Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments'
b = sum(pickle.load(open(bud / ('daily_%s.p' % s), 'rb'))[args.Z][['W']] for s in ['pc_cp_m', 'pc_cp_p', 'pc_lp_m'])
bw = b[(b.index.strftime('%m-%d') >= args.w0) & (b.index.strftime('%m-%d') <= args.w1)]
for key, lab, Wb in (('all', '2024-25', b.W.mean()), ('win', '%s to %s' % (args.w0, args.w1), bw.W.mean())):
    x = C[key]
    up = np.nansum(np.where(x > 0, x, 0) * area)
    dn = np.nansum(np.where(x < 0, x, 0) * area)
    print('%s: area integral of w at -%g m %+.1f m3/s (up %.1f, down %.1f); budget: %+.1f m3/s upward; '
          '%d columns deeper than %g m'
          % (lab, args.Z, up + dn, up, dn, -Wb, np.isfinite(x).sum(), args.Z))

# ------------------------------------------------------------------ by segment
J0, I0 = 209, 37                               # box origin in the wb1 grid (pc_cove job)
g = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
assert np.allclose(g.lon_rho.values[J0, I0], lon[0, 0]) and np.allclose(g.lat_rho.values[J0, I0], lat[0, 0])
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))
SEGL = {'pc_cp_m': 'inner', 'pc_cp_p': 'mid', 'pc_lp_m': 'outer'}
segm = {}
for sk in SEGL:
    m = np.zeros(h.shape, bool)
    for j, i in sid[sk]['ji_list']:
        m[j - J0, i - I0] = True
    segm[sk] = m
for key in ('all', 'win'):
    x = C[key] * area
    print('  %s by segment, m3/s (net / up / down): ' % key + '; '.join(
        '%s %+.0f / %.0f / %.0f' % (SEGL[sk], np.nansum(x[m]), np.nansum(np.where(x > 0, x, 0)[m]),
                                    -np.nansum(np.where(x < 0, x, 0)[m])) for sk, m in segm.items()))

# ------------------------------------------------------------------ map
secs = {}
for sn in ['pc_cp', 'pc_lj', 'pc_lp']:
    fn = Ldir['LOo'] / 'section_lines' / (sn + '.p')
    if fn.is_file():
        secs[sn] = pd.read_pickle(fn)
wm = {k: C[k] * 86400 for k in ('all', 'win')}               # m/d
vmax = np.nanpercentile(np.abs(np.concatenate([wm['all'].ravel(), wm['win'].ravel()])), 98)
land = np.where(mask, np.nan, 1.0)
shallow = np.where(mask & ~np.isfinite(wm['all']), 1.0, np.nan)
fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), layout='constrained', sharex=True)
for ax, key, lab in zip(axs, ('all', 'win'), ('2024-25 mean', '%s to %s mean (2024, 2025)' % (args.w0, args.w1))):
    ax.pcolormesh(lon, lat, land, cmap='Greys', vmin=0, vmax=8, shading='nearest')
    ax.pcolormesh(lon, lat, shallow, cmap=plt.matplotlib.colors.ListedColormap(['#dee2e6']), shading='nearest')
    pm = ax.pcolormesh(lon, lat, wm[key], cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='nearest')
    cs = ax.contour(lon, lat, np.where(mask, h, np.nan), levels=[10, 20, 30], colors='k',
                    linewidths=0.5, alpha=0.5)
    ax.clabel(cs, fontsize=7, fmt='%g m')
    for sn, d in secs.items():
        ax.plot(d.x, d.y, color='k', lw=1.0)
        ax.text(d.x.iloc[-1], d.y.iloc[-1], sn, fontsize=7, va='bottom', ha='center')
    x = C[key]
    seg_txt = ', '.join('%s %+.0f' % (SEGL[sk], np.nansum((x * area)[m])) for sk, m in segm.items())
    ax.text(0.01, 0.98, '(%s) %s\nnet %+.0f m$^3$ s$^{-1}$ (up %.0f, down %.0f)\n%s'
            % ('ab'[list(wm).index(key)], lab, np.nansum(x * area),
               np.nansum(np.where(x > 0, x, 0) * area), -np.nansum(np.where(x < 0, x, 0) * area), seg_txt),
            transform=ax.transAxes, va='top', fontsize=8.5, bbox=dict(fc='w', ec='none', alpha=0.8))
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_aspect(1 / np.cos(np.deg2rad(48.23)))
    ax.set_xlim(lon[:, 0].min() - 0.002, lon[:, -1].max() + 0.002)
    ax.set_ylim(lat.min(), lat.max())
fig.colorbar(pm, ax=axs, shrink=0.7, label='w [m d$^{-1}$], + = upward', extend='both')
fig.suptitle('Penn Cove vertical velocity across z = -%g m (%s); grey = shallower than %g m'
             % (args.Z, GTAGEX, args.Z), fontsize=10)
fig.savefig(out_dir / ('w_map_Z%g.png' % args.Z), dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved to ' + str(out_dir))
