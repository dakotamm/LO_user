"""
Retention of water released inside Lovejoy (pc_lj): tracks of the cove-cohort
particles that START landward of pc_lj, coloured along the path by how long
they have been inside pc_lj so far. 2x2 like 20261202_pc_lj_start_maps.py:
rows = surface third (cs0 >= -1/3) / bottom third (cs0 <= -2/3) at release,
columns = winter / low DO, first flood release of each fortnight
(F_2024.01.21, F_2024.08.30).

STEP 0  settings: releases (-rel), tracking length (-days)
STEP 1  INSIDE = cove cells (pcsrc_regions cove) with i <= 60, the same
        definition as 20261201_pc_lj_layer_source.py
STEP 2  per release, from the pcsrc reduced file (20261013_pcsrc_reduce.py;
        the cove cohort is the pcmap twin): cove-cohort particles whose start
        cell is inside pc_lj, split by cs at release. Time inside at frame k =
        hours spent inside pc_lj over frames 0..k-1 (cumulative, so it keeps
        counting after a re-entry and stays fixed while the particle is out).
        Tracks stop at the first frame outside the model domain.
        Cached to retention_tracks.p (small: copy it to the Mac to replot).
STEP 3  figure: smoothed tracks as in start_maps (-smooth h running mean of
        the jittered hourly cell centres, start + end kept), each segment
        coloured by time inside [d] (scale 0 to -cmax). Only the parts of each
        track inside pc_lj are drawn (each hourly step with either end inside, so
        exits and re-entries reach the line); time outside is hidden. -full: the
        whole 14 d path (start_maps window; -wide for that window without -full);
        default window = inner cove; -nmax tracks per panel (random draw).

Output: LO_output/DM_outs/20261202_pc_lj_retention_tracks/<gtx>/
        retention_tracks.p   cache (per particle J, I, T_in paths + start info)
        retention_stats.csv  per release x layer: n, volume fraction still
                             inside at 1/3/7/14 d, mean time inside
        retention_tracks.png

On apogee (reduced files are there):
  nohup python 20261202_pc_lj_retention_tracks.py > pc_lj_retention_tracks.log 2>&1 &
On the Mac (after copying retention_tracks.p into the output folder):
  run 20261202_pc_lj_retention_tracks.py
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, ListedColormap
from scipy.ndimage import uniform_filter1d

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-rel', default='winter=F_2024.01.21,low DO=F_2024.08.30', help='season=sub_tag pairs')
p.add_argument('-days', type=float, default=14.0, help='tracking length shown [d]')
p.add_argument('-cmax', type=float, default=7.0, help='top of the colour scale [d]')
p.add_argument('-nmax', type=int, default=150, help='tracks drawn per panel (random draw); 0 = all')
p.add_argument('-smooth', type=int, default=5, help='display running mean [hours]; 1 = none')
p.add_argument('-full', action='store_true', help='draw the whole track, not just until the first exit')
p.add_argument('-wide', action='store_true', help='start_maps window even without -full')
p.add_argument('-redo', action='store_true', help='rebuild the cache from the reduced files')
p.add_argument('-out_tag', default='', help='suffix on the output names (for tests)')
args = p.parse_args()

# ============================================================ STEP 0 ===
REL = dict(kv.split('=') for kv in args.rel.split(','))
SEASONS = list(REL)
LAYERS = [('surf', 'surface third'), ('bot', 'bottom third')]
I_LJ = 60
NFMAX = int(round(args.days * 24)) + 1

Ldir = Lfun.Lstart(gridname='wb1')
red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_retention_tracks' / args.gtx
Lfun.make_dir(out_dir)
fn_cache = out_dir / ('retention_tracks%s.p' % args.out_tag)

# ============================================================ STEP 1 ===
g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
print('STEP 1: inside pc_lj %d of %d cove cells' % (inside.sum(), R['cove'].sum()))

# ============================================================ STEP 2 ===
if fn_cache.exists() and not args.redo:
    C = pickle.load(open(fn_cache, 'rb'))
    print('STEP 2: read cache', fn_cache)
else:
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()
    C = {}
    for season, tag in REL.items():
        D = pickle.load(open(red_dir / (tag + '.p'), 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = min(meta['nf'], NFMAX)
        J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        ins = ok & inside[Jc, Ic]
        CS0 = H['CS'][0] / 1e4
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        start_in = (P.cohort.values == 'cove') & ins[0]
        T_in = np.vstack([np.zeros((1, ins.shape[1])), np.cumsum(ins[:-1], axis=0)]).astype(np.float32)
        nvalid = np.where(ok.all(axis=0), nf, np.argmin(ok, axis=0))   # frames before leaving the domain
        for lay in ['surf', 'bot']:
            sel = start_in & ((CS0 >= -1 / 3) if lay == 'surf' else (CS0 <= -2 / 3))
            n = np.where(sel)[0]
            C[(season, lay)] = dict(sub_tag=tag, t0=t0, nf=nf, J=J[:, n].astype(np.int16),
                                    I=I[:, n].astype(np.int16), T_in=T_in[:, n], ins=ins[:, n],
                                    nvalid=nvalid[n], w=w[n], z0=-P.z0.values[n], cs0=CS0[n])
            print('  %-7s %s %-4s t0 %s: %d particles start inside pc_lj'
                  % (season, tag, lay, t0.strftime('%Y-%m-%d %H:%M'), len(n)))
    pickle.dump(C, open(fn_cache, 'wb'))
    print('STEP 2: saved', fn_cache)

stats = []
for (season, lay), c in C.items():
    wf = c['w'] / c['w'].sum()
    d = dict(season=season, layer=lay, sub_tag=c['sub_tag'], n=len(c['w']))
    for dd in [1, 3, 7, 14]:
        k = int(dd * 24)
        if k < c['nf']:
            d['inside_%dd' % dd] = float((wf * c['ins'][k]).sum())
    d['mean_T_in_d'] = float((wf * c['T_in'][-1]).sum() / 24)
    stats.append(d)
ST = pd.DataFrame(stats)
ST.to_csv(out_dir / ('retention_stats%s.csv' % args.out_tag), index=False)
print(ST.round(3).to_string(index=False))

# ============================================================ STEP 3 ===
ms, mc = R['spu'], R['cove']
if args.full or args.wide:          # start_maps window (cove + upper Saratoga)
    aa = [min(lon[ms].min(), lon[mc].min()) - 4 * dlon, lon[ms].max() + 4 * dlon,
          min(lat[ms].min(), lat[mc].min()) - 4 * dlat, max(lat[ms].max(), lat[mc].max()) + 4 * dlat]
    FIGSIZE = (13, 8.6)
else:                               # inner cove (inside pc_lj) + a few cells
    aa = [lon[inside].min() - 3 * dlon, lon[inside].max() + 8 * dlon,
          lat[inside].min() - 3 * dlat, lat[inside].max() + 3 * dlat]
    FIGSIZE = (13, 7.4)
sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
SECT = {sn: pickle.load(open(sect_dir / (sn + '.p'), 'rb')) for sn in ['pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']}
LAND_COLOR = '#e8e4dc'
CMAP, NORM = plt.cm.viridis, Normalize(0, args.cmax)

fig, axs = plt.subplots(2, 2, figsize=FIGSIZE, layout='constrained', squeeze=False)
for r_, (lay, lname) in enumerate(LAYERS):
    for c_, season in enumerate(SEASONS):
        ax = axs[r_, c_]
        ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 1, mask), cmap=ListedColormap([LAND_COLOR]),
                      shading='nearest', zorder=0, rasterized=True)
        ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 0, h), cmap='Greys', vmin=0, vmax=400,
                      shading='nearest', zorder=1)
        pfun.add_coast(ax, color='k', linewidth=0.5)
        for sn, s in SECT.items():
            ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-',
                    color='#e8000d' if sn == 'pc_lj' else 'k', lw=3 if sn == 'pc_lj' else 1, zorder=10)
        c = C[(season, lay)]
        npart = len(c['w'])
        o = np.random.default_rng(0).permutation(npart)
        if args.nmax and npart > args.nmax:
            o = o[:args.nmax]
        jit = np.random.default_rng(1).uniform(-0.5, 0.5, (npart, 2)) * [dlon, dlat]   # display only
        segs, cols = [], []
        for q in o:
            kv = int(c['nvalid'][q])
            if kv < 2:
                continue
            jj, ii = c['J'][:kv, q].astype(int), c['I'][:kv, q].astype(int)
            xy = np.column_stack([lon[jj, ii] + jit[q, 0], lat[jj, ii] + jit[q, 1]])
            if args.smooth > 1 and len(xy) > 2:
                sm = uniform_filter1d(xy, args.smooth, axis=0, mode='nearest')
                sm[0], sm[-1] = xy[0], xy[-1]          # keep the true start and end
                xy = sm
            sg, cl = np.stack([xy[:-1], xy[1:]], axis=1), c['T_in'][:kv - 1, q] / 24
            if not args.full:                          # only hourly steps with an end inside pc_lj
                iq = c['ins'][:kv, q]
                keep = iq[:-1] | iq[1:]
                sg, cl = sg[keep], cl[keep]
            segs.append(sg)
            cols.append(cl)
        lc = LineCollection(np.concatenate(segs), cmap=CMAP, norm=NORM, linewidths=0.6, alpha=0.7, zorder=8)
        lc.set_array(np.concatenate(cols))
        ax.add_collection(lc)
        ax.text(0.98, 0.03, 'n = %d' % len(o), transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
                bbox=dict(fc='w', ec='none', alpha=0.8), zorder=11)
        pfun.dar(ax)
        ax.axis(aa)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        if r_ == 0:
            ax.set_xticklabels([])
        if c_ > 0:
            ax.set_yticklabels([])
        if r_ == 0:
            ax.set_title('%s (%s)' % (season, c['sub_tag']), fontsize=12)
        if c_ == 0:
            ax.set_ylabel(lname, fontsize=12)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.6, pad=0.01,
                  extend='max' if args.cmax < args.days else 'neither')
cb.set_label('time inside Lovejoy (pc_lj) [d]')
fn_out = out_dir / ('retention_tracks%s%s.png' % ('_full' if args.full else '', args.out_tag))
fig.savefig(fn_out, dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('STEP 3: saved', fn_out)
