"""
Tracks of the particles that cross Lovejoy (pc_lj) into the inner cove in the
bottom third (-layer bot) or surface third (-layer surf), coloured by ORIGIN
ZONE (pcsrc_regions.spu_zones + outer cove), winter vs low-DO fortnight 2024.
Reads crossings[_surf].p from 20261201_pc_lj_layer_source.py (paths start ->
first frame inside pc_lj), so it runs on the Mac.

Figures: by default EVERY crossing particle's track is drawn (-nmax/-nzone 0;
a positive value draws a random sample). Tracks are drawn in random order so
no zone sits on top.
  zone_tracks[_surf].png      winter | low DO, all zones together (-nmax per
                              season), drawn in random order so no zone sits
                              on top; zone outlines and pc_lj drawn
  zone_tracks_by_zone[_surf].png
                              rows = season, columns = origin zone; up to
                              -nzone tracks per panel, sampled within the zone;
                              title gives the zone's share and the number of
                              crossers
Positions are cell centres plus a fixed display-only jitter of +-half a cell.

Output: LO_output/DM_outs/20261201_pc_lj_zone_tracks/<gtx>/

-first_flood: only the first flood release of each fortnight (one release per
season); outputs get _firstF.

-do_bg (with -first_flood): the map behind the tracks is the DO snapshot at the
release hour, mean over the figure's layer (pclj_do_bg.py); outputs get _DO.
-do_local: same, but each map's colour scale is stretched to its own DO range
(crimson < 2 kept), one colorbar per map; outputs get _DOlocal.

run 20261201_pc_lj_zone_tracks.py [-layer surf] [-first_flood [-do_bg]]
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr
import pclj_do_bg as dob

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-layer', default='bot', choices=['bot', 'surf'])
p.add_argument('-nmax', type=int, default=0, help='overview: tracks per season (0 = all crossers)')
p.add_argument('-nzone', type=int, default=0, help='by-zone: tracks per panel (0 = all crossers)')
p.add_argument('-first_flood', action='store_true', help='only the first F release of each fortnight')
p.add_argument('-do_bg', action='store_true', help='DO snapshot at release behind the tracks (needs -first_flood)')
p.add_argument('-do_local', action='store_true', help='with -do_bg: each map\'s colour scale stretched to its own DO range')
args = p.parse_args()
if args.do_local:
    args.do_bg = True
if args.do_bg and not args.first_flood:
    raise SystemExit('-do_bg needs -first_flood (one release per season)')

SFX = '' if args.layer == 'bot' else '_surf'
LNAME = {'bot': 'bottom-third (cs <= -2/3)', 'surf': 'surface-third (cs >= -1/3)'}[args.layer]
SEASONS = ['winter', 'low DO']
GROUPS = ['outer cove', 'mouth', 'Oak Harbor', 'north shore', 'central', 'Skagit arm', 'south trough']
GCOL = {'outer cove': '#8c8a85', 'Oak Harbor': '#b5651d', 'mouth': '#e8a33d', 'Skagit arm': '#1baf7a',
        'north shore': '#2a78d6', 'south trough': '#c2453b', 'central': '#8e6cc9'}
I_LJ = 60

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_layer_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_zone_tracks' / args.gtx
Lfun.make_dir(out_dir)

X = pd.read_pickle(in_dir / ('crossings%s.p' % SFX))
REL = pd.read_csv(in_dir / ('summary%s.csv' % SFX))

def first_flood(X, REL):
    """Keep only the first flood (F) release of each season's fortnight."""
    F = REL[REL.sub_tag.str.startswith('F')].copy()
    F['t0'] = pd.to_datetime(F.t0)
    keep = F.sort_values('t0').groupby('season').sub_tag.first()
    return (X[X.sub_tag.isin(keep.values)].reset_index(drop=True), REL[REL.sub_tag.isin(keep.values)],
            keep.to_dict())


TAG, RLAB = '', {}
if args.first_flood:
    X, REL, RLAB = first_flood(X, REL)
    TAG = '_firstF'
    print('first flood releases:', RLAB)
DOBG = {}
if args.do_bg:
    DO_CMAP, DO_NORM = dob.do_cmap()
    for season, st in RLAB.items():
        t0 = pd.Timestamp(REL[REL.sub_tag == st].t0.iloc[0])
        DOBG[season] = dob.layer_do(Ldir, args.gtx, t0, args.layer)
        print('DO background %s: %s at %s, %.2f-%.2f mg/L' % (season, DOBG[season][3], DOBG[season][4],
                                                             DOBG[season][2].min(), DOBG[season][2].max()))
    TAG += '_DOlocal' if args.do_local else '_DO'

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
Z = pr.spu_zones(lon, lat, h, R)
zi = Z[X.j0.values, X.i0.values]
X['zone'] = np.where(X.cohort == 'cove', 'outer cove',
                     np.array(pr.ZNAMES + ['?'])[np.where(zi >= 0, zi, len(pr.ZNAMES))])

# zone id map for outlines (outer cove = cove cells seaward of pc_lj)
ZID = np.full(lon.shape, np.nan)
for k, zn in enumerate(GROUPS):
    m = (R['cove'] & (np.indices(lon.shape)[1] > I_LJ)) if zn == 'outer cove' else (Z == pr.ZNAMES.index(zn))
    ZID[m] = k

# share of the layer's crossing volume per season x zone
SH = (X.groupby(['season', 'zone']).w.sum() / X.groupby('season').w.sum()).reindex(
    pd.MultiIndex.from_product([SEASONS, GROUPS]), fill_value=0)

dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
ms, mc = R['spu'], R['cove']
xs = [lon[ms].min(), lon[ms].max(), lon[mc].min()]
ys = [lat[ms].min(), lat[ms].max(), lat[mc].min(), lat[mc].max()]
aa = [min(xs) - 4 * dlon, max(xs) + 4 * dlon, min(ys) - 4 * dlat, max(ys) + 4 * dlat]
sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
SECT = {sn: pickle.load(open(sect_dir / (sn + '.p'), 'rb')) for sn in ['pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']}
rng = np.random.default_rng(0)
jit = rng.uniform(-0.5, 0.5, (len(X), 2)) * [dlon, dlat]        # display only, fixed per crosser


def norm_of(key):
    return dob.local_norm(*DOBG[key][:3], aa) if args.do_local else DO_NORM


def base_map(ax, lw_coast=0.6, labels=True, season=None):
    if DOBG:
        lo, la, DO = DOBG[season][:3]
        ax.pcolormesh(lo, la, DO, cmap=DO_CMAP, norm=norm_of(season), shading='nearest', zorder=1)
    else:
        ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 0, h), cmap='Greys', vmin=0, vmax=400,
                      shading='nearest', zorder=1)
    for k in range(len(GROUPS)):           # light zone outlines
        ax.contour(lon, lat, (ZID == k).astype(float), [0.5], colors=[GCOL[GROUPS[k]]],
                   linewidths=0.7, alpha=0.8, zorder=2)
    pfun.add_coast(ax, color='k', linewidth=lw_coast)
    for sn, s in SECT.items():
        if sn == 'pc_lj' and DOBG:             # crimson means hypoxic on the DO maps: draw pc_lj white
            ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-', color='w', lw=3.5, zorder=10,
                    path_effects=[pe.Stroke(linewidth=5.5, foreground='k'), pe.Normal()])
            continue
        ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-',
                color='#e8000d' if sn == 'pc_lj' else 'k', lw=3 if sn == 'pc_lj' else 1.2, zorder=10)
    pfun.dar(ax)
    ax.axis(aa)
    if not labels:
        ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.tick_params(labelsize=8)


def draw(ax, x, idx, lw=0.6, alpha=0.5, ms=3.5):
    segs, cols, x0, y0 = [], [], [], []
    for q in idx:
        r = x.iloc[q]
        jx, jy = jit[x.index[q]]
        xx, yy = lon[r.J, r.I] + jx, lat[r.J, r.I] + jy
        segs.append(np.column_stack([xx, yy])); cols.append(GCOL[r.zone])
        x0.append(xx[0]); y0.append(yy[0])
    if DOBG:                                   # dark edge so tracks read over the DO colours
        ax.add_collection(LineCollection(segs, colors='k', linewidths=lw + 0.9, alpha=0.5, zorder=7))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, alpha=0.9 if DOBG else alpha, zorder=8))
    ax.scatter(x0, y0, s=ms ** 2, c=cols, edgecolors='k' if DOBG else 'w', linewidths=0.4 if DOBG else 0.3, zorder=9)


def do_colorbar(fig, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=DO_NORM, cmap=DO_CMAP), cax=cax, extend='both')
    cb.set_label('DO at release [mg/L]\n(crimson < 2)', fontsize=9)
    cb.ax.axhline(dob.DO_MIN, color='k', lw=1)
    cb.ax.tick_params(labelsize=8)


def sample(x, n):
    if n <= 0 or len(x) <= n:
        return rng.permutation(len(x))
    return rng.choice(len(x), n, replace=False, p=(x.w / x.w.sum()).values)   # random order too


# ------------------------------------------------------------ overview ---
fig, axs = plt.subplots(1, 2, figsize=(16, 6.6))
for c, season in enumerate(SEASONS):
    ax = axs[c]
    base_map(ax, labels=True, season=season)
    x = X[X.season == season]
    idx = sample(x, args.nmax)
    draw(ax, x, idx, lw=0.7 if TAG else 0.35, alpha=0.55 if TAG else 0.3, ms=3 if TAG else 2.2)
    nrel = (REL.season == season).sum()
    ax.set_title('%s (%s): %d crossers, %s' % (season, RLAB[season] if TAG else '%d releases' % nrel, len(x), 'all drawn' if len(idx) == len(x) else '%d drawn' % len(idx)),
                 fontsize=11)
    if c:
        ax.set_yticklabels([])
hd = []
for zn in GROUPS:
    lab = '%s  (share %.2f / %.2f)' % (zn, SH[('winter', zn)], SH[('low DO', zn)])
    hd.append(Line2D([], [], color=GCOL[zn], lw=2.5, label=lab))
hd.append(Line2D([], [], color='w' if DOBG else '#e8000d', lw=3, label='pc_lj',
                 path_effects=[pe.Stroke(linewidth=5, foreground='k'), pe.Normal()] if DOBG else None))
axs[0].legend(handles=hd, loc='lower left', fontsize=8, framealpha=0.92,
              title='origin zone (share winter / low DO)', title_fontsize=8)
fig.suptitle('%s: tracks of %s inflow through Lovejoy (pc_lj) by origin zone, 2024%s'
             % (args.gtx, LNAME, '\nbackground: %s-third DO at the release hour' % ('surface' if args.layer == 'surf' else 'bottom') if DOBG else ''), fontsize=13)
fig.tight_layout()
if DOBG and args.do_local:
    fig.subplots_adjust(wspace=0.16)
    for c, season in enumerate(SEASONS):
        dob.inset_cbar(axs[c], norm_of(season), DO_CMAP)
elif DOBG:
    fig.subplots_adjust(right=0.91)
    do_colorbar(fig, [0.925, 0.15, 0.012, 0.65])
fig.savefig(out_dir / ('zone_tracks%s%s.png' % (SFX, TAG)), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------- by zone ---
fig, axs = plt.subplots(2, len(GROUPS), figsize=(3.3 * len(GROUPS), 5.6))
for r_, season in enumerate(SEASONS):
    for c_, zn in enumerate(GROUPS):
        ax = axs[r_, c_]
        base_map(ax, lw_coast=0.4, labels=False, season=season)
        x = X[(X.season == season) & (X.zone == zn)]
        idx = sample(x, args.nzone)
        draw(ax, x, idx, lw=0.7 if TAG else 0.4, alpha=0.6 if TAG else 0.35, ms=2.5 if TAG else 1.8)
        ttl = '%s\nshare %.2f (n %d)' % (zn, SH[(season, zn)], len(x))
        ax.set_title(ttl, fontsize=8.5, color=GCOL[zn] if zn != 'outer cove' else 'k')
        if c_ == 0:
            ax.set_ylabel(season + ('\n' + RLAB[season] if TAG else ''), fontsize=11)
fig.suptitle('%s inflow through pc_lj by origin zone, within 7 d: %s%s'
             % (LNAME, 'every crossing particle' if args.nzone <= 0 else 'up to %d tracks per panel' % args.nzone,
                '; background: layer DO at the release hour' if DOBG else ''), fontsize=11)
fig.tight_layout()
if DOBG and args.do_local:
    for r_, season in enumerate(SEASONS):
        dob.inset_cbar(axs[r_, -1], norm_of(season), DO_CMAP)
elif DOBG:
    fig.subplots_adjust(right=0.94)
    do_colorbar(fig, [0.95, 0.15, 0.007, 0.65])
fig.savefig(out_dir / ('zone_tracks_by_zone%s%s.png' % (SFX, TAG)), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('saved zone_tracks%s%s.png, zone_tracks_by_zone%s%s.png ->' % (SFX, TAG, SFX, TAG), out_dir)
