"""
Paper figure: the LiveOcean (cas7) domain, the nested wb1 (Whidbey Basin) grid,
and Penn Cove.

Layout   a | b
         a | c
Panel a  cas7 full domain, log-scaled bathymetry, wb1 extent drawn as a red box;
         a Puget Sound inset (over the Oregon corner) makes the box legible.
Panel b  wb1 domain, linear bathymetry, framed in the same red; Penn Cove window
         drawn as a blue box.
Panel c  Penn Cove, framed in the same blue, its own 0-30 m depth scale (on the
         0-280 m wb1 scale the cove, < 30 m, is nearly blank). Window = bbox of
         section_lines/pc.p + PAD cells, showing only cells inside wb.p (the wb1
         region-plot rule).
No connector lines -- matching frame/box colors tie the panels together.

Built from the PECS slides (20260807_grid_bathy_ppt.py) restyled to the
Mascarenas et al. 2026 R2 figure conventions (figure_01.py): 9 in wide (fills a
Word page width), default 10 pt text, bold 14 pt panel letters bottom-left,
plain tick labels with no axis titles, 0.5 pt black coast, light-gray land,
dpi 500, transparent (axes placed in inches, not constrained layout).

No place labels yet -- those get added later.

wb1 bathymetry/mask come from LO_data/grids/wb1/grid.nc, which matches the t0
runs (wb1_t0_xn11abbur00) exactly. Do not pair it with r0 runs (different h).

Runs on the mac, only needs the two grid.nc files and section_lines pc.p, wb.p.
Output: LO_output/DM_outs/20261216_fig_model_domains/fig_model_domains.png

run 20261216_fig_model_domains.py
"""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

import cmocean
from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

Ldir = Lfun.Lstart()
out_dir = Ldir['LOo'] / 'DM_outs' / '20261216_fig_model_domains'
Lfun.make_dir(out_dir)

CMAP = cmocean.cm.deep
WB_COLOR = '#e04256'       # paper red: wb1 box <-> panel b frame
PC_COLOR = '#4565e8'       # paper blue: Penn Cove box <-> panel c frame
LAND_COLOR = '#f2f2f2'     # paper Figure 1 land gray
PAD = 10                   # cells of margin around the pc polygon


def load_grid(gridname):
    """psi-corner lon/lat, rho lon/lat, h with land masked, land-only mask."""
    fn = Lfun.Lstart(gridname=gridname)['grid'] / 'grid.nc'
    ds = xr.open_dataset(fn)
    lon, lat = ds.lon_rho.values, ds.lat_rho.values
    h, mask = ds.h.values, ds.mask_rho.values
    ds.close()
    plon, plat = pfun.get_plon_plat(lon, lat)
    return (plon, plat, lon, lat, np.ma.masked_where(mask != 1, h),
            np.ma.masked_where(mask == 1, mask))


def draw_map(ax, plon, plat, h, land, **pkw):
    ax.pcolormesh(plon, plat, land, shading='flat', zorder=0, rasterized=True,
                  cmap=mpl.colors.ListedColormap([LAND_COLOR]))
    cs = ax.pcolormesh(plon, plat, h, cmap=CMAP, shading='flat', zorder=1,
                       rasterized=True, **pkw)
    pfun.add_coast(ax, color='k', linewidth=0.5)
    return cs


def set_extent(ax, aa, xt=None, yt=None, xfmt='%d', yfmt='%d'):
    if xt is None:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_xticks(xt, [xfmt % x for x in xt])
        ax.set_yticks(yt, [yfmt % y for y in yt])
    ax.axis(aa)
    ax.set_autoscale_on(False)
    pfun.dar(ax)


def add_box(ax, aa, color, lw):
    ax.add_patch(Rectangle((aa[0], aa[2]), aa[1] - aa[0], aa[3] - aa[2],
                           fill=False, edgecolor=color, lw=lw, zorder=30))


def frame(ax, color, lw=1.5):
    for s in ax.spines.values():
        s.set_edgecolor(color)
        s.set_linewidth(lw)


def panel_letter(ax, s):
    # white halo: the bottom-left of (a) is deep (dark) ocean
    ax.text(0.05, 0.025, s, transform=ax.transAxes, fontsize=14,
            fontweight='bold', color='k', zorder=40,
            path_effects=[pe.withStroke(linewidth=3, foreground='w')])


def plot_hw(aa):
    """height/width of a dar-scaled map."""
    yav = (aa[2] + aa[3]) / 2
    return (aa[3] - aa[2]) / np.cos(np.pi * yav / 180) / (aa[1] - aa[0])


# ------------------------------------------------------------------- grids ---
plon7, plat7, _, _, h7, land7 = load_grid('cas7')
plonw, platw, lonw, latw, hw, landw = load_grid('wb1')

aa7 = [plon7.min(), plon7.max(), plat7.min(), plat7.max()]
aaw = [plonw.min(), plonw.max(), platw.min(), platw.max()]

sl = Ldir['LOo'] / 'section_lines'
pc = pd.read_pickle(sl / 'pc.p')
wbp = pd.read_pickle(sl / 'wb.p')
dlon = np.diff(plonw[0]).mean()
dlat = np.diff(platw[:, 0]).mean()
aa_pc = [pc.x.min() - PAD * dlon, pc.x.max() + PAD * dlon,
         pc.y.min() - PAD * dlat, pc.y.max() + PAD * dlat]
in_wb = MplPath(np.c_[wbp.x, wbp.y]).contains_points(
    np.c_[lonw.ravel(), latw.ravel()]).reshape(lonw.shape)
h_pc = np.ma.masked_where(~in_wb, hw)
land_pc = np.ma.masked_where(~(hw.mask | ~in_wb), np.ones(hw.shape))

# ------------------------------------------------------------------ layout ---
# Axes placed explicitly in inches: constrained layout cannot pack fixed-aspect
# maps into an L-shape (it left gaps and stretched the colorbars). (a) is made
# exactly as tall as b + gap + c; b and c share a width.
hw7, hww, hwp = plot_hw(aa7), plot_hw(aaw), plot_hw(aa_pc)
FIG_W = 9.0
L_MARG = 0.45        # (a) latitude labels
MID = 0.60           # gap a -> b, holds b/c latitude labels
R_MARG = 0.75        # b/c colorbars + their labels
CB_W = 0.12          # vertical colorbar thickness
GAP_BC = 0.40        # holds b's longitude labels
B_MARG = 0.85        # (a) longitude labels + horizontal colorbar
T_MARG = 0.05
wr = (FIG_W - L_MARG - MID - R_MARG - GAP_BC / hw7) / (1 + (hww + hwp) / hw7)
wa = (wr * (hww + hwp) + GAP_BC) / hw7
ha = wa * hw7
FIG_H = B_MARG + ha + T_MARG


def add_ax(x, y, w, h):
    """x, y, w, h in inches from the bottom-left corner."""
    return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])


plt.close('all')
fig = plt.figure(figsize=(FIG_W, FIG_H))
xr_ = L_MARG + wa + MID
axd = {'lo': add_ax(L_MARG, B_MARG, wa, ha),
       'pc': add_ax(xr_, B_MARG, wr, wr * hwp),
       'wb': add_ax(xr_, B_MARG + wr * hwp + GAP_BC, wr, wr * hww)}
cax = {'lo': add_ax(L_MARG + 0.1 * wa, 0.36, 0.8 * wa, CB_W),
       'pc': add_ax(xr_ + wr + 0.08, B_MARG, CB_W, wr * hwp),
       'wb': add_ax(xr_ + wr + 0.08, B_MARG + wr * hwp + GAP_BC, CB_W, wr * hww)}

# ---- a: cas7 ----
ax = axd['lo']
norm7 = LogNorm(vmin=10, vmax=4000)
cs7 = draw_map(ax, plon7, plat7, h7, land7, norm=norm7)
set_extent(ax, aa7, [-128, -126, -124], [43, 45, 47, 49, 51])
add_box(ax, aaw, WB_COLOR, 1.0)
cb7 = fig.colorbar(cs7, cax=cax['lo'], orientation='horizontal', extend='both')
cb7.set_ticks([10, 100, 1000], labels=['10', '100', '1000'])
cb7.ax.minorticks_off()
cb7.set_label('Depth [m]')
panel_letter(ax, 'a')

# Puget Sound inset, parked over the Oregon corner so it covers nothing it zooms
axi = ax.inset_axes([0.50, 0.09, 0.48, 0.34])
draw_map(axi, plon7, plat7, h7, land7, norm=norm7)
set_extent(axi, [-123.4, -122.0, 47.0, 48.7])
frame(axi, 'k', 0.8)
add_box(axi, aaw, WB_COLOR, 1.5)
mark_inset(ax, axi, loc1=2, loc2=1, fc='none', ec='k', lw=0.6, alpha=0.5)

# ---- b: wb1 ----
ax = axd['wb']
csw = draw_map(ax, plonw, platw, hw, landw,
               vmin=0, vmax=np.ceil(hw.max() / 10) * 10)
set_extent(ax, aaw, [-122.8, -122.6, -122.4, -122.2], [48.0, 48.2, 48.4],
           '%.1f', '%.1f')
frame(ax, WB_COLOR)
add_box(ax, aa_pc, PC_COLOR, 1.0)
cbw = fig.colorbar(csw, cax=cax['wb'])
cbw.ax.invert_yaxis()      # depth increases downward
cbw.set_label('Depth [m]')
panel_letter(ax, 'b')

# ---- c: Penn Cove ----
ax = axd['pc']
csp = draw_map(ax, plonw, platw, h_pc, land_pc, vmin=0, vmax=30)
set_extent(ax, aa_pc, [-122.75, -122.70, -122.65], [48.20, 48.22, 48.24, 48.26],
           '%.2f', '%.2f')
frame(ax, PC_COLOR)
cbp = fig.colorbar(csp, cax=cax['pc'], ticks=[0, 10, 20, 30])
cbp.ax.invert_yaxis()
cbp.set_label('Depth [m]')
panel_letter(ax, 'c')

fn = out_dir / 'fig_model_domains.png'
plt.savefig(fn, bbox_inches='tight', dpi=500, transparent=True)
plt.close('all')
print('saved ' + str(fn))
