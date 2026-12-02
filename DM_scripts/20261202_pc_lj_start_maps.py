"""
Compact 2x2 map of where the water crossing Lovejoy (pc_lj) within 7 d
started: rows = surface third (cs >= -1/3) / bottom third (cs <= -2/3),
columns = winter / low DO. First flood release of each fortnight only
(F_2024.01.21, F_2024.08.30). Every crosser's track from its start to the
crossing, lines only (no start markers), coloured by starting z (m, negative
down). Particles that start in the outer cove (cove cells seaward of pc_lj)
are left out: upper-Saratoga starters only. Tracks are smoothed for DISPLAY
only (-smooth h-hour running mean of the hourly cell positions, start and end
points kept), to take the grid staircase out.
Reads crossings[_surf].p + summary[_surf].csv from 20261201_pc_lj_layer_source.py,
so it runs on the Mac.

Output: LO_output/DM_outs/20261202_pc_lj_start_maps/<gtx>/start_maps.png

run 20261202_pc_lj_start_maps.py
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
import cmocean
from scipy.ndimage import uniform_filter1d

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-zmax', type=float, default=60.0, help='deepest starting depth on the colour scale [m]')
p.add_argument('-smooth', type=int, default=5, help='display running mean [hours]; 1 = none')
args = p.parse_args()

LAYERS = [('_surf', 'surface third'), ('', 'bottom third')]
SEASONS = ['winter', 'low DO']

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_layer_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_start_maps' / args.gtx
Lfun.make_dir(out_dir)

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
ms, mc = R['spu'], R['cove']
aa = [min(lon[ms].min(), lon[mc].min()) - 4 * dlon, lon[ms].max() + 4 * dlon,
      min(lat[ms].min(), lat[mc].min()) - 4 * dlat, max(lat[ms].max(), lat[mc].max()) + 4 * dlat]
sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
SECT = {sn: pickle.load(open(sect_dir / (sn + '.p'), 'rb')) for sn in ['pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']}
LAND_COLOR = '#e8e4dc'                       # same land fill as 20261201_pc_release_ic_map.py
CMAP, NORM = cmocean.cm.deep_r, Normalize(-args.zmax, 0)          # z negative down; deep = dark

# first flood release of each fortnight (same rule as the other pc_lj scripts)
REL = pd.read_csv(in_dir / 'summary.csv', parse_dates=['t0'])
F = REL[REL.sub_tag.str.startswith('F')].sort_values('t0')
FIRST = F.groupby('season').sub_tag.first().to_dict()
print('first flood releases:', FIRST)

fig, axs = plt.subplots(2, 2, figsize=(13, 8.6), layout='constrained')
for r_, (sfx, lname) in enumerate(LAYERS):
    X = pd.read_pickle(in_dir / ('crossings%s.p' % sfx))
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
        x = X[(X.sub_tag == FIRST[season]) & (X.cohort != 'cove')].reset_index(drop=True)   # no outer-cove starters
        o = np.random.default_rng(0).permutation(len(x))          # random draw order
        jit = np.random.default_rng(1).uniform(-0.5, 0.5, (len(x), 2)) * [dlon, dlat]   # display only
        segs = []
        for q in o:
            xy = np.column_stack([lon[x.J[q], x.I[q]] + jit[q, 0], lat[x.J[q], x.I[q]] + jit[q, 1]])
            if args.smooth > 1 and len(xy) > 2:
                sm = uniform_filter1d(xy, args.smooth, axis=0, mode='nearest')
                sm[0], sm[-1] = xy[0], xy[-1]          # keep the true start and crossing end
                xy = sm
            segs.append(xy)
        ax.add_collection(LineCollection(segs, colors=CMAP(NORM(-x.z0.values[o])), linewidths=0.6,
                                         alpha=0.6, zorder=8))
        ax.text(0.98, 0.03, 'n = %d' % len(x), transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
                bbox=dict(fc='w', ec='none', alpha=0.8), zorder=11)
        pfun.dar(ax)
        ax.axis(aa)
        ax.tick_params(labelsize=8)
        if r_ == 0:
            ax.set_xticklabels([])
        if c_ == 1:
            ax.set_yticklabels([])
        if r_ == 0:
            ax.set_title('%s (%s)' % (season, FIRST[season]), fontsize=12)
        if c_ == 0:
            ax.set_ylabel(lname, fontsize=12)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.6, pad=0.01, extend='min')
cb.set_label('starting z [m]')
fig.savefig(out_dir / 'start_maps.png', dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('saved', out_dir / 'start_maps.png')
