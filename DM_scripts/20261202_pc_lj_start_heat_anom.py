"""
Heat map of the DO ANOMALY of the water crossing Lovejoy (pc_lj) within 7 d,
by starting column. Same 2x2 as 20261202_pc_lj_start_heat.py: rows = surface
third / bottom third, columns = winter / low DO; outer-cove starters left out.

Value per seeding column (2x2 cells, all starting depths together): the
w-weighted mean anomaly of the crossers that started there, DO at the release
hour (20261201_pc_lj_origin_do.py, available water = upper SP only):
  -anom tot  DO0 - mean DO of all the available water
  -anom loc  DO0 - mean DO of the available water at the crosser's own depth
  -anom dep  mean DO at the crosser's starting depth - mean of all the water
  -anom all  (default) all three; tot = loc + dep
Red = lower DO than expected. Grey water = nothing from there crossed.
Default pools every release of the fortnight; -first_flood = first flood
release only. Reads crossings[_surf].p (20261201_pc_lj_layer_source.py) +
crossers_ex_outercove.p (20261201_pc_lj_origin_do.py), joined on row.

-bot_only True: bottom third only, 2x1 with winter on top of low DO; outputs
get _bot.

Output: LO_output/DM_outs/20261202_pc_lj_start_heat/<gtx>/start_heat_anom_<tot|loc|dep>[_bot][_ff].png

run 20261202_pc_lj_start_heat_anom.py
run 20261202_pc_lj_start_heat_anom.py -first_flood True
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-first_flood', type=Lfun.boolean_string, default=False)
p.add_argument('-anom', default='all', choices=['tot', 'loc', 'dep', 'all'])
p.add_argument('-bot_only', type=Lfun.boolean_string, default=False,
               help='bottom third only, seasons stacked (winter over low DO)')
p.add_argument('-vmax', type=float, default=3.0, help='colour scale +/- [mg/L]')
args = p.parse_args()

LAYERS = [('_surf', 'surf', 'surface third'), ('', 'bot', 'bottom third')]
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
WATER_COLOR = '#b4b4b4'                      # water with no crossers
CMAP, NORM = plt.cm.RdBu, Normalize(-args.vmax, args.vmax)

REL = pd.read_csv(in_dir / 'summary.csv', parse_dates=['t0'])
F = REL[REL.sub_tag.str.startswith('F')].sort_values('t0')
FIRST = F.groupby('season').sub_tag.first().to_dict()
NREL = REL.groupby('season').sub_tag.nunique().to_dict()
C = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_origin_do' / args.gtx / 'crossers_ex_outercove.p')
XL = {lay: pd.read_pickle(in_dir / ('crossings%s.p' % sfx)) for sfx, lay, _ in LAYERS}
ALAB = {'tot': 'DO anomaly at start [mg/L]\n(vs mean of the available water)',
        'loc': 'DO anomaly at start [mg/L]\n(vs available water at the same depth)',
        'dep': 'depth anomaly [mg/L]: mean DO at the starting depth\n- mean of all the available water'}


def subset(lay, season):
    c = C[(C.layer == lay) & (C.season == season)]
    if args.first_flood:
        c = c[c.sub_tag == FIRST[season]]
    c = c.set_index('row')
    x = XL[lay].loc[c.index]
    assert (x.sub_tag.values == c.sub_tag.values).all() and (x.cohort != 'cove').all()
    return c.assign(j0=x.j0.values, i0=x.i0.values)


for anom in (['tot', 'loc', 'dep'] if args.anom == 'all' else [args.anom]):
    if args.bot_only:
        fig, axs = plt.subplots(2, 1, figsize=(7.4, 8.6), layout='constrained', squeeze=False)
        PANELS = [(r_, 0, LAYERS[1], season) for r_, season in enumerate(SEASONS)]
    else:
        fig, axs = plt.subplots(2, 2, figsize=(13, 8.6), layout='constrained')
        PANELS = [(r_, c_, lyr, season) for r_, lyr in enumerate(LAYERS) for c_, season in enumerate(SEASONS)]
    for r_, c_, (sfx, lay, lname), season in PANELS:
            ax = axs[r_, c_]
            c = subset(lay, season)
            c['A'] = {'tot': c.DO0 - c.av_mean, 'loc': c.DO0 - c.DOexp_z, 'dep': c.DOexp_z - c.av_mean}[anom]
            c['wA'] = c.w * c.A
            gcol = c.groupby(['j0', 'i0'])[['wA', 'w']].sum()
            col = gcol.wA / gcol.w
            S = np.full(lon.shape, np.nan)
            for (j0, i0), v in col.items():
                S[j0:j0 + STRIDE, i0:i0 + STRIDE] = v
            S = np.ma.masked_where((mask == 0) | ~np.isfinite(S), S)
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 1, mask), cmap=ListedColormap([LAND_COLOR]),
                          shading='nearest', zorder=0, rasterized=True)
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 0, mask), cmap=ListedColormap([WATER_COLOR]),
                          shading='nearest', zorder=1, rasterized=True)   # flat: white = 0, not no-data
            ax.pcolormesh(lon, lat, S, cmap=CMAP, norm=NORM, shading='nearest', zorder=2, rasterized=True)
            pfun.add_coast(ax, color='k', linewidth=0.5)
            for sn, s in SECT.items():
                ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-',
                        color='#2ca02c' if sn == 'pc_lj' else 'k', lw=3 if sn == 'pc_lj' else 1, zorder=10)
            mA = (c.w * c.A).sum() / c.w.sum()
            ax.text(0.98, 0.03, 'n = %d\nmean %+.2f mg/L' % (len(c), mA), transform=ax.transAxes, ha='right',
                    va='bottom', fontsize=10, bbox=dict(fc='w', ec='none', alpha=0.8), zorder=11)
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
            print('%-3s %-13s %-7s n=%4d columns=%3d  mean %+.2f' % (anom, lname, season, len(c), len(col), mA))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.6 if not args.bot_only else 0.5,
                      pad=0.01, extend='both')
    cb.set_label(ALAB[anom])
    fn = out_dir / ('start_heat_anom_%s%s%s.png' % (anom, '_bot' if args.bot_only else '',
                                                    '_ff' if args.first_flood else ''))
    fig.savefig(fn, dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)
    print('saved', fn)
