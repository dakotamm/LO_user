"""
Compact 2x2 map (same layout and style as 20261202_pc_lj_start_maps.py) of the
water crossing Lovejoy (pc_lj) within 7 d, tracks coloured by each particle's
DO ANOMALY at its start relative to the seasonal expectation:
rows = surface third (cs >= -1/3) / bottom third (cs <= -2/3),
columns = winter / low DO; first flood release of each fortnight only;
upper-Saratoga starters only (outer cove left out, as in the -exclude
'outer cove' run of 20261201_pc_lj_origin_do.py).

Expected DO (from 20261201_pc_lj_origin_do.py, fortnight box at the release
hour, available water = upper Saratoga, outer cove excluded):
  -anom tot  DO0 - mean DO of all the available water (all depths, volume-
             weighted): the random-draw expectation for that release
  -anom loc  DO0 - mean DO of the available water at the particle's own
             starting depth (2 m bins): the location part
  -anom dep  mean DO of the available water at the particle's starting depth
             - mean DO of all the available water: the depth part
             (tot = dep + loc for every particle)
Red = lower DO than expected, blue = higher. Tracks smoothed for display only.
Reads crossings[_surf].p (20261201_pc_lj_layer_source.py) and
crossers_ex_outercove.p (20261201_pc_lj_origin_do.py), joined on row.

Output: LO_output/DM_outs/20261202_pc_lj_anom_maps/<gtx>/anom_maps_<tot|loc|dep>.png

run 20261202_pc_lj_anom_maps.py [-anom tot|loc|dep|all]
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
p.add_argument('-anom', default='all', choices=['tot', 'loc', 'dep', 'all'])
p.add_argument('-vmax', type=float, default=3.0, help='colour limit +- [mg/L]')
p.add_argument('-smooth', type=int, default=5, help='display running mean [hours]; 1 = none')
args = p.parse_args()

LAYERS = [('_surf', 'surface third', 'surf'), ('', 'bottom third', 'bot')]
SEASONS = ['winter', 'low DO']

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_layer_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_anom_maps' / args.gtx
C = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_origin_do' / args.gtx / 'crossers_ex_outercove.p')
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
CMAP, NORM = plt.cm.RdBu, Normalize(-args.vmax, args.vmax)        # red = lower DO than expected

# first flood release of each fortnight (same rule as the other pc_lj scripts)
REL = pd.read_csv(in_dir / 'summary.csv', parse_dates=['t0'])
F = REL[REL.sub_tag.str.startswith('F')].sort_values('t0')
FIRST = F.groupby('season').sub_tag.first().to_dict()
print('first flood releases:', FIRST)

for anom in (['tot', 'loc', 'dep'] if args.anom == 'all' else [args.anom]):
  ALAB = {'tot': 'DO anomaly at start [mg/L]\n(vs mean of the available water)',
          'loc': 'DO anomaly at start [mg/L]\n(vs available water at the same depth)',
          'dep': 'depth anomaly [mg/L]: mean DO at the starting depth\n- mean of all the available water'}[anom]
  fig, axs = plt.subplots(2, 2, figsize=(13, 8.6), layout='constrained')
  for r_, (sfx, lname, lay) in enumerate(LAYERS):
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
          c = C[(C.layer == lay) & (C.sub_tag == FIRST[season])].set_index('row')
          x = X.loc[c.index].reset_index(drop=True)                 # upper-SP starters (outer cove excluded in C)
          A = {'tot': c.DO0 - c.av_mean, 'loc': c.DO0 - c.DOexp_z, 'dep': c.DOexp_z - c.av_mean}[anom].values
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
          ax.add_collection(LineCollection(segs, colors=CMAP(NORM(A[o])), linewidths=0.6, alpha=0.6, zorder=8))
          ax.text(0.98, 0.03, 'n = %d, mean %+.2f mg/L' % (len(x), np.average(A, weights=c.w.values)), transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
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
  cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.6, pad=0.01, extend='both')
  cb.set_label(ALAB)
  fig.savefig(out_dir / ('anom_maps_%s.png' % anom), dpi=200, transparent=True, bbox_inches='tight')
  plt.close(fig)
  print('saved', out_dir / ('anom_maps_%s.png' % anom))
