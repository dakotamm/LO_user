"""
Initial conditions of the two Penn Cove particle releases on one map, in the
style of 20260811_pcbot_release_map.py:

  cove   (-exp pcmap)     tef2 segs pc_cp_m + pc_cp_p + pc_lp_m, every cell,
                          levels ~2 m apart (DZ=2)          -> 2616 particles
  source (-exp pcsrc_spu) upper Saratoga (pc_lp_p), every 2nd cell in i and j,
                          levels ~4 m apart (DZ=4, stride 2) -> 5153 particles

Positions come from experiments.get_ic(), the call tracker.py makes, run on
grid.nc (wb1_t0 bathymetry = grid.nc). Every release time of each experiment
seeds the same positions.

Dots = seeded water columns, coloured by particles in the column (one shared
discrete scale). Cove dots are smaller because the cove is seeded in every
cell, the source region in every 2nd. Sections drawn: pc_lp (between the two
releases), sp_mid and skagit_sp (outer edges of the source release).

run 20261201_pc_release_ic_map.py
"""
import argparse
import pickle
import sys

import cmocean
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from cmcrameri import cm as cmc
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

p = argparse.ArgumentParser()
p.add_argument('-gctag', default='wb1_pc1')
p.add_argument('-exp_cove', default='pcmap')
p.add_argument('-exp_src', default='pcsrc_spu')
args = p.parse_args()

Ldir = Lfun.Lstart(gridname=args.gctag.split('_')[0])
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_release_ic_map'
Lfun.make_dir(out_dir)
fn00 = str(Ldir['grid'] / 'grid.nc')

# ---- styling, as on 20260811_pcbot_release_map.py ------------------------
TEXT_COLOR = 'k'
CMAP = cmocean.cm.deep
LAND_COLOR = '#e8e4dc'
mpl.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'axes.linewidth': 1.5,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'text.color': TEXT_COLOR,
    'axes.labelcolor': TEXT_COLOR,
    'axes.edgecolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR,
    'savefig.transparent': True,
    'figure.facecolor': 'none',
    'axes.facecolor': 'none',
})
SAVE_KW = dict(dpi=300, bbox_inches='tight', transparent=True, facecolor='none')
SECTS = ['pc_lp', 'sp_mid', 'skagit_sp']

# --------------------------------------------------------------- release ---
sys.path.append(str(Ldir['LOu'] / 'tracker2'))
import experiments


def columns(exp):
    x, y, _ = experiments.get_ic(dict(exp_name=exp, gridname='wb1', fn00=fn00))
    cnt = pd.DataFrame(dict(x=x, y=y)).groupby(['x', 'y']).size()
    return (cnt.index.get_level_values(0).values,
            cnt.index.get_level_values(1).values, cnt.values, len(x))


cvx, cvy, cvn, NPc = columns(args.exp_cove)
srx, sry, srn, NPs = columns(args.exp_src)
for nm, n, NP in [(args.exp_cove, cvn, NPc), (args.exp_src, srn, NPs)]:
    print('%-10s %5d particles in %4d columns (%d to %d per column, median %d)'
          % (nm, NP, len(n), n.min(), n.max(), np.median(n)))

# ------------------------------------------------------------------ grid ---
g = xr.open_dataset(fn00)
lon, lat = g.lon_rho.values, g.lat_rho.values
h, mask = g.h.values, g.mask_rho.values
g.close()
plon_g, plat_g = pfun.get_plon_plat(lon, lat)
hw = np.ma.masked_where(mask != 1, h)
land = np.ma.masked_where(mask == 1, mask)
dlon = float(np.diff(lon[0, :]).mean())
dlat = float(np.diff(lat[:, 0]).mean())

sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / ('sections_%s' % args.gctag)


def face_xy(sn):
    s = pickle.load(open(sect_dir / (sn + '.p'), 'rb'))
    return s.x.values.astype(float), s.y.values.astype(float)


# ---------------------------------------------------------------- extent ---
xs = [cvx.min(), cvx.max(), srx.min(), srx.max()]
ys = [cvy.min(), cvy.max(), sry.min(), sry.max()]
for sn in SECTS:
    fx, fy = face_xy(sn)
    xs += [fx.min(), fx.max()]
    ys += [fy.min(), fy.max()]
PAD = 4
XL = (min(xs) - PAD * dlon, max(xs) + PAD * dlon)
YL = (min(ys) - PAD * dlat, max(ys) + PAD * dlat)

# ---------------------------------------------------------------- figure ---
fig, ax = plt.subplots(figsize=(15, 11))
ax.pcolormesh(plon_g, plat_g, land, shading='flat', zorder=0, rasterized=True,
              cmap=ListedColormap([LAND_COLOR]))
inview = ((lon >= XL[0]) & (lon <= XL[1]) & (lat >= YL[0]) & (lat <= YL[1])
          & (mask == 1))
vmax = np.ceil(np.nanmax(h[inview]) / 10) * 10
print('depth range in view: 0 to %.0f m' % vmax)
cd = ax.pcolormesh(plon_g, plat_g, hw, cmap=CMAP, shading='flat', zorder=1,
                   vmin=0, vmax=vmax, rasterized=True)

for sn in SECTS:
    fx, fy = face_xy(sn)
    ax.plot(fx, fy, '-', color='w', lw=7.0, zorder=3, solid_capstyle='round')
    ax.plot(fx, fy, '-', color=TEXT_COLOR, lw=4.0, zorder=4, solid_capstyle='round')

# one shared discrete count scale for both releases
nmin = min(cvn.min(), srn.min())
nmax = max(cvn.max(), srn.max())
step = max(1, int(np.ceil((nmax - nmin + 1) / 12)))
lev = np.arange(nmin, nmax + step + 1, step) - 0.5
cmap = ListedColormap(cmc.lajolla(np.linspace(0.20, 0.90, len(lev) - 1)))
norm = BoundaryNorm(lev, cmap.N)

S_SRC, S_COVE = 46, 16
sc = ax.scatter(srx, sry, c=srn, s=S_SRC, cmap=cmap, norm=norm,
                edgecolor='w', linewidth=0.8, zorder=5)
ax.scatter(srx, sry, s=S_SRC, facecolors='none', edgecolor=TEXT_COLOR,
           linewidth=0.35, zorder=6)
ax.scatter(cvx, cvy, c=cvn, s=S_COVE, cmap=cmap, norm=norm,
           edgecolor='w', linewidth=0.5, zorder=5)
ax.scatter(cvx, cvy, s=S_COVE, facecolors='none', edgecolor=TEXT_COLOR,
           linewidth=0.25, zorder=6)
pfun.add_coast(ax, color=TEXT_COLOR, linewidth=0.8)

ax.legend(handles=[
    Line2D([], [], marker='o', ls='none', ms=5.5, mfc=cmap(0.6), mec=TEXT_COLOR, mew=0.5,
           label='Cove release\n%d particles\n~2 m vertical spacing' % NPc),
    Line2D([], [], marker='o', ls='none', ms=9, mfc=cmap(0.6), mec=TEXT_COLOR, mew=0.5,
           label='Source release\n%d particles\n~4 m vertical spacing' % NPs)],
    loc='lower left', fontsize=14, labelspacing=0.9,
    facecolor='w', framealpha=1)  # explicit: legend fill inherits axes.facecolor='none'

AA = [XL[0], XL[1], YL[0], YL[1]]
ax.set_xticks(np.arange(np.ceil(AA[0] / 0.05) * 0.05, AA[1], 0.05).round(2))
ax.set_yticks(np.arange(np.ceil(AA[2] / 0.02) * 0.02, AA[3], 0.02).round(2))
ax.axis(AA)
ax.set_autoscale_on(False)
pfun.dar(ax)
ax.tick_params(length=6, labelrotation=0)
ax.set_xlabel('Longitude [$^{\\circ}$E]')
ax.set_ylabel('Latitude [$^{\\circ}$N]')
for s in ax.spines.values():
    s.set_visible(True)
fig.tight_layout()

pos = ax.get_position()
CW = 0.016
CX = pos.x1 + 0.015
CGAP = 0.10 * pos.height
CH = (pos.height - CGAP) / 2
cax_p = fig.add_axes([CX, pos.y0 + CH + CGAP, CW, CH])
cbp = fig.colorbar(sc, cax=cax_p, ticks=np.arange(nmin, nmax + 1, step))
cbp.set_label('Particles in column', color=TEXT_COLOR)
cax_d = fig.add_axes([CX, pos.y0, CW, CH])
cbd = fig.colorbar(cd, cax=cax_d, extend='max')
cbd.ax.invert_yaxis()
cbd.set_label('Depth [m]', color=TEXT_COLOR)
for cb in (cbp, cbd):
    cb.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelcolor=TEXT_COLOR)
    cb.outline.set_edgecolor(TEXT_COLOR)

fn_out = out_dir / 'pc_release_ic_map.png'
fig.savefig(fn_out, **SAVE_KW)
plt.close(fig)
print('saved %s' % fn_out)
