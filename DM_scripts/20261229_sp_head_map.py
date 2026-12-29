"""
Map of what the 20261229 scripts call the SARATOGA PASSAGE HEAD: tef2 segment pc_lp_p of collection wb1_pc1
(bounded by sp_mid to the south, skagit_sp to the NE and pc_lp at the Penn Cove mouth), with
  - the sections, labelled with the + direction the 20261229 scripts use (the flood direction),
  - sp_mid split into the WEST and EAST halves used as the Saratoga-flow stand-in,
  - the along-channel path (through water cells, sp_head_path.py) used for ds/dx,
  - the Penn Cove segments (lobe measured at pc_lp and pc_lj) for context, over model bathymetry.

OUTPUT LO_output/DM_outs/20261229_sp_head_map/sp_head_map.png
run 20261229_sp_head_map.py
"""
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

Ldir = Lfun.Lstart(gridname='wb1')
tef2_dir = Ldir['LOo'] / 'extract' / 'tef2'
sect_df = pd.read_pickle(tef2_dir / 'sect_df_wb1_pc1.p')
seg = pickle.load(open(tef2_dir / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))
vol_df = pd.read_pickle(tef2_dir / 'vol_df_wb1_pc1.p')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_sp_head_map'
out_dir.mkdir(parents=True, exist_ok=True)

G = xr.open_dataset(Ldir['grid'] / 'grid.nc')        # t0 bathymetry = grid.nc ([[wb1-grid-vs-run-mask]])
lon, lat, mask, h = G.lon_rho.values, G.lat_rho.values, G.mask_rho.values, G.h.values
lon_u, lat_u, lon_v, lat_v = G.lon_u.values, G.lat_u.values, G.lon_v.values, G.lat_v.values


def faces(sn):
    d = sect_df[sect_df.sn == sn]
    du, dv = d[d.uv == 'u'], d[d.uv == 'v']
    return (np.concatenate([lon_u[du.j.values, du.i.values], lon_v[dv.j.values, dv.i.values]]),
            np.concatenate([lat_u[du.j.values, du.i.values], lat_v[dv.j.values, dv.i.values]]))


def seg_mask(name):
    m = np.zeros(mask.shape, bool)
    ji = np.array(seg[name]['ji_list'])
    m[ji[:, 0], ji[:, 1]] = True
    return m


AA = [-122.76, -122.40, 48.145, 48.33]
fig, ax = plt.subplots(figsize=(9, 8.5), layout='constrained')
hw = np.where(mask == 1, h, np.nan)
cs = ax.pcolormesh(lon, lat, hw, cmap='Blues', vmin=0, vmax=120, shading='nearest', zorder=1)
ax.pcolormesh(lon, lat, np.where(mask == 0, 1.0, np.nan), cmap='Greys', vmin=0, vmax=8, shading='nearest', zorder=1)
fig.colorbar(cs, ax=ax, shrink=0.6, label='model depth h [m]')

# segments: the head (pc_lp_p) outlined + tinted, the cove segments tinted
SEGC = {'pc_lp_p': '#E69F00', 'pc_lp_m': '#009E73', 'pc_cp_p': '#56B4E9', 'pc_cp_m': '#CC79A7'}
for name, col in SEGC.items():
    m = seg_mask(name)
    ax.pcolormesh(lon, lat, np.where(m, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap([col]),
                  alpha=0.35 if name == 'pc_lp_p' else 0.55, shading='nearest', zorder=2)
    ax.contour(lon, lat, m.astype(float), [0.5], colors=[col], linewidths=2.2 if name == 'pc_lp_p' else 1.0, zorder=3)
mh = seg_mask('pc_lp_p')
V, A = vol_df.loc['pc_lp_p', 'volume m3'], vol_df.loc['pc_lp_p', 'area m2']
ax.text(-122.455, 48.215, 'SARATOGA PASSAGE HEAD\nsegment pc_lp_p\n%d cells, %.0f km$^2$\n%.2f km$^3$, mean depth %.0f m'
        % (mh.sum(), A / 1e6, V / 1e9, V / A), ha='center', va='center', fontsize=10, fontweight='bold', color='#8a5a00',
        bbox=dict(fc='w', ec='#E69F00', alpha=0.85), zorder=12)
ax.text(-122.715, 48.207, 'Penn Cove\n(pc_lp_m, pc_cp_p, pc_cp_m)', ha='center', va='top', fontsize=8, zorder=12,
        bbox=dict(fc='w', ec='none', alpha=0.7, pad=1))

# sections with the + (flood) direction used in the 20261229 scripts
PLUS = {'sp_mid': ('+ north', (0, 1)), 'skagit_sp': ('+ into Skagit Bay', (0.7, 0.7)), 'pc_lp': ('+ into cove', (-1, 0)),
        'pc_lj': ('+ into cove', (-1, 0)), 'pc_cp': ('+ into cove', (-1, 0))}
for sn, (lab, (dx, dy)) in PLUS.items():
    x, y = faces(sn)
    if sn == 'sp_mid':                                   # west / east halves (the Saratoga-flow stand-in)
        o = np.argsort(x)
        x, y = x[o], y[o]
        yc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x) * 74.3, np.diff(y) * 111.2))])
        W = yc < 0.5 * yc[-1]
        ax.plot(x[W], y[W], 's', c='#D55E00', ms=5, zorder=10, label='sp_mid WEST half (%d faces)' % W.sum())
        ax.plot(x[~W], y[~W], 's', c='#0072B2', ms=5, zorder=10, label='sp_mid EAST half (%d faces)' % (~W).sum())
    else:
        ax.plot(x, y, 's', c='magenta' if sn in ('skagit_sp', 'pc_lp') else '0.3', ms=4, zorder=10)
    xm, ym = x.mean(), y.mean()
    ax.annotate('', xy=(xm + 0.012 * dx / 0.67, ym + 0.012 * dy), xytext=(xm, ym), zorder=11,
                arrowprops=dict(color='k', width=1.2, headwidth=7))
    off = {'sp_mid': (0.0, -0.007), 'skagit_sp': (0.03, -0.004), 'pc_lp': (0.012, -0.012), 'pc_lj': (-0.004, 0.012),
           'pc_cp': (-0.008, -0.013)}[sn]
    ax.text(xm + off[0], ym + off[1], '%s\n%s' % (sn, lab), fontsize=8.5, fontweight='bold', ha='center', va='center',
            zorder=12, bbox=dict(fc='w', ec='none', alpha=0.75, pad=1))

# ds/dx: the along-channel path through the head's water cells (sp_head_path.py)
from sp_head_path import along_path
px, py, Lkm, _ = along_path('mid')
tx, ty, Lt, _ = along_path('thalweg')
ax.plot(tx, ty, ':', c='0.35', lw=1.3, zorder=9, label='thalweg path (alternative), %.1f km' % Lt)
ax.plot(px, py, '--', c='k', lw=2, zorder=9,
        label='ds/dx: S(sp_mid) - S(skagit_sp), 0-20 m mean,\nover the mid-channel path, %.1f km' % Lkm)
ax.plot([px[0], px[-1]], [py[0], py[-1]], 'o', mfc='w', mec='k', ms=8, mew=1.5, zorder=11, label='path ends (middle face of each section)')

pfun.add_coast(ax, color='k', linewidth=0.5)
ax.set_xlim(AA[:2])
ax.set_ylim(AA[2:])
pfun.dar(ax)
ax.legend(loc='lower left', fontsize=8, framealpha=0.9)
ax.set_title('What "Saratoga Passage head" means in the 20261229 scripts (wb1_pc1 tef2 segment pc_lp_p)\n'
             'wind stress over the head = mean over these same pc_lp_p cells', fontsize=10)
fig.savefig(out_dir / 'sp_head_map.png', dpi=200, transparent=True)
plt.close(fig)
print('saved', out_dir / 'sp_head_map.png', '| L = %.1f km' % Lkm)
