"""
Map of the named upper-Saratoga zones (pcsrc_regions.ZNAMES / spu_zones) for
entry-by-origin work through Lovejoy (pc_lj), with per-zone cells, seeded
particles (spu seeding: stride 2, DZ 4) and volume. Grid only, so it runs on
the Mac or apogee.

Output: LO_output/DM_outs/20261201_spu_zone_map/spu_zone_map.png, spu_zones.csv

run 20261201_spu_zone_map.py
"""
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_spu_zone_map'
Lfun.make_dir(out_dir)

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
Z = pr.spu_zones(lon, lat, h, R)
seed = pr.seed_mask(R, 'spu')
nlev = pr.n_levels(h, 'spu')

rows = []
for k, zn in enumerate(pr.ZNAMES):
    m = Z == k
    rows.append(dict(zone=zn, cells=int(m.sum()), particles=int(nlev[m & seed].sum()),
                     V_km3=(h[m] * A[m]).sum() / 1e9, h_median=float(np.median(h[m]))))
T = pd.DataFrame(rows)
T.to_csv(out_dir / 'spu_zones.csv', index=False, float_format='%.4g')
print(T.to_string(index=False, float_format=lambda x: '%.3g' % x))

ZCOL = ['#b5651d', '#e8a33d', '#1baf7a', '#2a78d6', '#c2453b', '#8e6cc9']
fig, ax = plt.subplots(figsize=(11, 8))
Zm = np.ma.masked_where(Z < 0, Z)
ax.pcolormesh(lon, lat, Zm, cmap=ListedColormap(ZCOL), vmin=-0.5, vmax=len(ZCOL) - 0.5,
              shading='nearest', alpha=0.75, zorder=1)
ax.contour(lon, lat, np.where(mask == 1, h, np.nan), [20, 40, 60, 80], colors='k',
           linewidths=0.4, alpha=0.6, zorder=2)
ax.contour(lon, lat, R['cove'].astype(float), [0.5], colors='k', linewidths=1.0, zorder=3)
pfun.add_coast(ax, color='k', linewidth=0.6)
sd = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
for sn in ['pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']:
    s = pickle.load(open(sd / (sn + '.p'), 'rb'))
    ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-',
            color='#e8000d' if sn == 'pc_lj' else 'k', lw=3 if sn == 'pc_lj' else 1.5, zorder=5)
for k, zn in enumerate(pr.ZNAMES):
    m = Z == k
    r = T.iloc[k]
    ax.text(np.median(lon[m]), np.median(lat[m]), '%s\n%d particles\n%.2f km3' % (zn, r.particles, r.V_km3),
            ha='center', va='center', fontsize=9, weight='bold', zorder=6,
            bbox=dict(fc='w', ec=ZCOL[k], alpha=0.85, boxstyle='round,pad=0.3'))
pfun.dar(ax)
ax.axis([-122.72, -122.45, 48.175, 48.31])
ax.set_title('Upper Saratoga zones (pcsrc_regions.spu_zones), depth contours 20/40/60/80 m; pc_lj red')
fig.savefig(out_dir / 'spu_zone_map.png', dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('saved', out_dir / 'spu_zone_map.png')
