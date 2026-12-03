"""
Heat map of WHERE the water crossing Lovejoy (pc_lj) within 7 d started.
Same 2x2 as 20261202_pc_lj_start_maps.py: rows = surface third (cs >= -1/3) /
bottom third (cs <= -2/3), columns = winter / low DO. Outer-cove starters
(cove cells seaward of pc_lj) left out: upper-Saratoga starters only.

Value per seeding column (seeds are every 2nd j and i, so one column = a 2x2
block of cells, all starting depths summed), -metric:
  share  % of all the water that crossed in that panel (log scale)
  pct    % of the particles seeded in that column that crossed
         = crossers / (n_levels(h) x number of releases)
  count  number of crossers from that column, summed over the releases
  all    (default) all three
Default pools every release of the fortnight (E + F); -first_flood uses the
first flood release only (same release as start_maps). For share, blank water
= nothing from there crossed; for pct/count every seeded upper-Saratoga
column is coloured, zeros included.
Reads crossings[_surf].p + summary[_surf].csv from 20261201_pc_lj_layer_source.py,
so it runs on the Mac.

-bot_only True: bottom third only, 2x1 with winter on top of low DO (colour
range from the bottom panels); outputs get _bot.

Output: LO_output/DM_outs/20261202_pc_lj_start_heat/<gtx>/start_heat_<metric>[_bot][_ff].png

run 20261202_pc_lj_start_heat.py
run 20261202_pc_lj_start_heat.py -first_flood True
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, ListedColormap
import cmocean

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-first_flood', type=Lfun.boolean_string, default=False)
p.add_argument('-metric', default='all', choices=['share', 'pct', 'count', 'all'])
p.add_argument('-vmin', type=float, default=0.03, help='share: lowest value on the colour scale [%%]')
p.add_argument('-bot_only', type=Lfun.boolean_string, default=False,
               help='bottom third only, seasons stacked (winter over low DO)')
p.add_argument('-vmax', type=float, default=5.0, help='share: highest value on the colour scale [%%]')
args = p.parse_args()

LAYERS = [('_surf', 'surface third'), ('', 'bottom third')]
SEASONS = ['winter', 'low DO']
STRIDE = 2                                   # seeding stride (j0, i0 all even)

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_layer_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_start_heat' / args.gtx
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

REL = pd.read_csv(in_dir / 'summary.csv', parse_dates=['t0'])
F = REL[REL.sub_tag.str.startswith('F')].sort_values('t0')
FIRST = F.groupby('season').sub_tag.first().to_dict()
NREL = REL.groupby('season').sub_tag.nunique().to_dict()
XL = {sfx: pd.read_pickle(in_dir / ('crossings%s.p' % sfx)) for sfx, _ in LAYERS}
SEEDC = R['spu'] & pr.seed_mask(R, 'spu')                      # seeded upper-SP columns
NLEV = pr.n_levels(h, 'spu')
LABEL = {'share': '% of the water crossing pc_lj', 'pct': '% of the column\'s particles that crossed',
         'count': 'particles that crossed'}


def column_value(x, season, metric):
    if metric == 'share':
        col = x.groupby(['j0', 'i0']).w.sum()
        return 100 * col / col.sum()
    cnt = x.groupby(['j0', 'i0']).size()
    jj, ii = np.where(SEEDC)
    out = pd.Series(0.0, index=pd.MultiIndex.from_arrays([jj, ii], names=['j0', 'i0']))
    out.loc[cnt.index.intersection(out.index)] = cnt.reindex(out.index).dropna()
    if metric == 'pct':
        nrel = 1 if args.first_flood else NREL[season]
        out = 100 * out / (NLEV[jj, ii] * nrel)
    return out


def subset(sfx, season):
    x = XL[sfx]
    x = x[(x.season == season) & (x.cohort != 'cove')]          # no outer-cove starters
    return x[x.sub_tag == FIRST[season]] if args.first_flood else x


def make_fig(metric):
    if metric == 'share':
        CMAP, NORM, ext = cmocean.cm.matter, LogNorm(args.vmin, args.vmax), 'both'
    else:
        vmx = max(np.nanpercentile(column_value(subset(sfx, sn), sn, metric).values, 99)
                  for sfx, _ in (LAYERS[1:] if args.bot_only else LAYERS) for sn in SEASONS)
        CMAP, NORM, ext = cmocean.cm.matter, Normalize(0, vmx), 'max'


    if args.bot_only:
        fig, axs = plt.subplots(2, 1, figsize=(7.4, 8.6), layout='constrained', squeeze=False)
        PANELS = [(r_, 0, LAYERS[1], season) for r_, season in enumerate(SEASONS)]
    else:
        fig, axs = plt.subplots(2, 2, figsize=(13, 8.6), layout='constrained')
        PANELS = [(r_, c_, lyr, season) for r_, lyr in enumerate(LAYERS) for c_, season in enumerate(SEASONS)]
    for r_, c_, (sfx, lname), season in PANELS:
            ax = axs[r_, c_]
            x = subset(sfx, season)
            share = column_value(x, season, metric)
            S = np.full(lon.shape, np.nan)
            for (j0, i0), v in share.items():
                S[j0:j0 + STRIDE, i0:i0 + STRIDE] = v
            S = np.ma.masked_where((mask == 0) | ~np.isfinite(S), S)
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 1, mask), cmap=ListedColormap([LAND_COLOR]),
                          shading='nearest', zorder=0, rasterized=True)
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 0, h), cmap='Greys', vmin=0, vmax=400,
                          shading='nearest', zorder=1, rasterized=True)
            ax.pcolormesh(lon, lat, S, cmap=CMAP, norm=NORM, shading='nearest', zorder=2, rasterized=True)
            pfun.add_coast(ax, color='k', linewidth=0.5)
            for sn, s in SECT.items():
                ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-',
                        color='#1f77b4' if sn == 'pc_lj' else 'k', lw=3 if sn == 'pc_lj' else 1, zorder=10)
            ax.text(0.98, 0.03, 'n = %d' % len(x), transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
                    bbox=dict(fc='w', ec='none', alpha=0.8), zorder=11)
            pfun.dar(ax)
            ax.axis(aa)
            ax.tick_params(labelsize=8)
            stag = '%s (%s)' % (season, FIRST[season] if args.first_flood else '%d releases' % NREL[season])
            if r_ == 0:
                ax.set_xticklabels([])
            if args.bot_only:
                ax.set_ylabel(stag, fontsize=12)
                if r_ == 0:
                    ax.set_title(lname, fontsize=12)
            else:
                if r_ == 0:
                    ax.set_title(stag, fontsize=12)
                if c_ == 1:
                    ax.set_yticklabels([])
                if c_ == 0:
                    ax.set_ylabel(lname, fontsize=12)
            print('%-6s %-13s %-7s n=%4d  max=%.2f  mean=%.2f' % (metric, lname, season, len(x),
                                                               share.max(), share.mean()))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.5 if args.bot_only else 0.6,
                      pad=0.01, extend=ext)
    cb.set_label(LABEL[metric])
    fn = out_dir / ('start_heat_%s%s%s.png' % (metric, '_bot' if args.bot_only else '',
                                               '_ff' if args.first_flood else ''))
    fig.savefig(fn, dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)
    print('saved', fn)


for m in (['share', 'pct', 'count'] if args.metric == 'all' else [args.metric]):
    make_fig(m)
