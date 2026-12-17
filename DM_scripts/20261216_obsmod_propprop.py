"""
Obs vs model property-property plots for wb1_t0_xn11abbur00, 2024 + 2025
pooled, every KC + Ecology station in the wb1 domain (after Xiong et al.).

Panels: SA, CT, DO, NO3, NH4, all from BOTTLE samples (she chose bottles
only, 2026-12-16; CTD profiles are used for the Penn Cove time series
instead); map of the bottle stations. Points split at DIVIDING_DEPTH into shallow (red) and deep
(blue); bias = mean(model - obs) and rmse printed per class. DIC/TA have no
2024-2025 obs, so they are left out.

Model values are the cast extractions already in the combined obsmod pickles
(LO_output/obsmod/combined_<otype>_<year>_<gtx>.p, built with -lt average, i.e.
ocean_avg_0001 = the 00-01 UTC hour of the cast day).

Mascarenas et al. 2026 R2 style: 9 in wide, 10 pt text, bold 14 pt panel
letters, dpi 500, transparent.

Runs on the mac.
Output: LO_output/DM_outs/20261216_obsmod_propprop/

run 20261216_obsmod_propprop.py
"""
import pickle
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

GTX = 'wb1_t0_xn11abbur00'
YEARS = [2024, 2025]
DIVIDING_DEPTH = 10          # [m] shallow = z above -DIVIDING_DEPTH
DEEP_C = '#4565e8'
SHALLOW_C = '#e04256'
LAND_COLOR = '#f2f2f2'

Ldir = Lfun.Lstart()
out_dir = Ldir['LOo'] / 'DM_outs' / '20261216_obsmod_propprop'
Lfun.make_dir(out_dir)

# variable: (obs type, column, label, unit factor, axis limits)
VARS = {
    'SA':  ('bottle', 'SA', r'SA [g kg$^{-1}$]', 1, None),
    'CT':  ('bottle', 'CT', r'CT [$^{\circ}$C]', 1, None),
    'DO':  ('bottle', 'DO (uM)', r'DO [mg L$^{-1}$]', 32 / 1000, None),
    'NO3': ('bottle', 'NO3 (uM)', r'NO$_3$ [$\mu$M]', 1, None),
    'NH4': ('bottle', 'NH4 (uM)', r'NH$_4$ [$\mu$M]', 1, None),
}


def load(otype):
    O, M = [], []
    for yr in YEARS:
        d = pickle.load(open(Ldir['LOo'] / 'obsmod' /
                             f'combined_{otype}_{yr}_{GTX}.p', 'rb'))
        O.append(d['obs'])
        M.append(d[GTX])
    return pd.concat(O, ignore_index=True), pd.concat(M, ignore_index=True)


data = {'bottle': load('bottle')}


def nice_lims(a, b):
    lo = np.nanmin([np.nanmin(a), np.nanmin(b)])
    hi = np.nanmax([np.nanmax(a), np.nanmax(b)])
    step = 10 ** np.floor(np.log10(hi - lo)) / 2
    return np.floor(lo / step) * step, np.ceil(hi / step) * step


plt.close('all')
fig, axd = plt.subplot_mosaic([['SA', 'CT', 'DO'], ['NO3', 'NH4', 'map']],
                              figsize=(9, 6.2), layout='constrained')
stats_rows = []
for i, (vn, (ot, col, label, fac, lims)) in enumerate(VARS.items()):
    ax = axd[vn]
    o, m = data[ot]
    ok = o[col].notna() & m[col].notna()
    xo, xm, z = o.loc[ok, col] * fac, m.loc[ok, col] * fac, o.loc[ok, 'z']
    lims = lims or nice_lims(xo, xm)
    kw = dict(s=12, alpha=0.6, lw=0, rasterized=True)
    shallow = z >= -DIVIDING_DEPTH
    ax.scatter(xo[~shallow], xm[~shallow], c=DEEP_C, zorder=2, **kw)
    ax.scatter(xo[shallow], xm[shallow], c=SHALLOW_C, zorder=3, **kw)
    ax.plot(lims, lims, '-k', lw=0.8, zorder=4)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.text(0.04, 0.96, 'abcde'[i], transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='top')
    ax.text(0.14, 0.955, label, transform=ax.transAxes, fontweight='bold',
            va='top')
    for k, (sel, c, nm) in enumerate([(~shallow, DEEP_C, 'deep'),
                                      (shallow, SHALLOW_C, 'shallow')]):
        d = xm[sel] - xo[sel]
        bias, rmse = d.mean(), np.sqrt((d ** 2).mean())
        stats_rows.append(dict(var=vn, otype=ot, depth=nm, n=int(sel.sum()),
                               bias=bias, rmse=rmse))
        ax.text(0.96, 0.13 - 0.085 * k, f'bias={bias:.1f}, rmse={rmse:.1f}',
                transform=ax.transAxes, ha='right', color=c,
                fontstyle='italic', fontweight='bold', fontsize=8.5)
    if vn in ['SA', 'NO3']:
        ax.set_ylabel('Modeled')
    if vn in ['NO3', 'NH4', 'DO']:
        ax.set_xlabel('Observed')

axd['SA'].legend(handles=[
    Line2D([], [], marker='o', ls='', color=DEEP_C, label=f'> {DIVIDING_DEPTH} m'),
    Line2D([], [], marker='o', ls='', color=SHALLOW_C, label=f'< {DIVIDING_DEPTH} m')],
    loc='center left', bbox_to_anchor=(0.0, 0.70), frameon=False, fontsize=8.5,
    handletextpad=0.1)

# ---- station map ----
ax = axd['map']
ds = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
plon, plat = pfun.get_plon_plat(ds.lon_rho.values, ds.lat_rho.values)
mask = ds.mask_rho.values
ds.close()
ax.pcolormesh(plon, plat, np.ma.masked_where(mask == 1, mask), shading='flat',
              cmap=mpl.colors.ListedColormap([LAND_COLOR]), rasterized=True)
pfun.add_coast(ax, color='k', linewidth=0.5)
st = data['bottle'][0]
st = st.groupby(['source', 'name'])[['lon', 'lat']].mean().reset_index()
for src, mk, lab in [('kc_whidbeyBasin', 'o', 'King County'),
                     ('ecology_nc', '^', 'Ecology')]:
    s = st[st.source == src]
    ax.scatter(s.lon, s.lat, marker=mk, s=22, c='k', ec='w', lw=0.5,
               zorder=5, label=lab)
ax.axis([plon.min(), plon.max(), plat.min(), plat.max()])
pfun.dar(ax)
ax.set_xticks([-122.8, -122.5, -122.2], ['-122.8', '-122.5', '-122.2'])
ax.set_yticks([47.9, 48.1, 48.3, 48.5], ['47.9', '48.1', '48.3', '48.5'])
ax.legend(loc='upper right', fontsize=8, framealpha=0.9, handletextpad=0.1)
ax.text(0.04, 0.96, 'f', transform=ax.transAxes, fontsize=14,
        fontweight='bold', va='top',
        path_effects=[pe.withStroke(linewidth=3, foreground='w')])

fn = out_dir / 'obsmod_propprop.png'
plt.savefig(fn, bbox_inches='tight', dpi=500, transparent=True)
plt.close('all')
stats = pd.DataFrame(stats_rows)
stats.to_csv(out_dir / 'obsmod_propprop_stats.csv', index=False)
print(stats.to_string(index=False, float_format='%.2f'))
print('stations:', len(st))
print('saved ' + str(fn))
