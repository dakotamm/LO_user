"""
Starting DEPTH of the water that crosses Lovejoy (pc_lj) into the inner cove,
surface third (cs >= -1/3) and bottom third (cs <= -2/3), winter vs low-DO
fortnight 2024. Reads crossings[_surf].p + summary[_surf].csv from
20261201_pc_lj_layer_source.py, so it runs on the Mac.

STEP 1  available water per starting-depth bin at each release, from the
        seeding rule: every seeded cell of upper Saratoga (stride 2, DZ 4) and
        of the outer cove (cove cells seaward of pc_lj, stride 1, DZ 2) has n
        levels at cs_k = -(k+0.5)/n; level depth = -(zeta0 + cs_k (h+zeta0)),
        zeta0 = segment-mean sea level at the release (tef2 volumes), same rule
        as the particle weights.
STEP 2  per layer x season x depth bin:
          frac   fraction of that bin's water that crosses pc_lj in the layer
                 within 7 d (summed over the season's releases)
          share  the bin's part of everything crossing in that layer
        plus the release-by-release median starting depth of the crossers.
STEP 3  figures
          depth_profiles.png  rows = layer (surface, bottom); columns = frac,
                              share; winter vs low DO, y = starting depth
          depth_tracks.png    rows = layer, columns = season: every crosser's
                              track coloured by starting depth
          depth_tracks_by_band[_surf].png
                              rows = season, columns = starting-depth band
                              (-track_bands): every crosser in that band

Output: LO_output/DM_outs/20261201_pc_lj_depth_origin/<gtx>/

-first_flood: only the first flood release of each fortnight (one release per
season); outputs get _firstF.

-do_bg (with -first_flood): tracks only; the map behind them is the DO snapshot
at the release hour, mean over each row's layer (pclj_do_bg.py); starting depth
is then shown as the -track_bands in a warm palette so it doesn't fight the DO
colours; outputs get _DO. -do_local: each map's DO colour scale stretched to its
own range (crimson < 2 kept), one colorbar per map; outputs get _DOlocal.

run 20261201_pc_lj_depth_origin.py [-first_flood [-do_bg]]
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
from matplotlib.colors import Normalize, BoundaryNorm
import cmocean

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr
import pclj_do_bg as dob

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-edges', default='0,5,10,15,20,25,30,40,50,60,100', help='depth bins for the profiles [m]')
p.add_argument('-track_bands', default='0,5,15,30,100', help='depth bands for the by-band track panels [m]')
p.add_argument('-zmax', type=float, default=60.0, help='top of the track colour scale [m]')
p.add_argument('-first_flood', action='store_true', help='only the first F release of each fortnight')
p.add_argument('-do_bg', action='store_true', help='DO snapshot at release behind the tracks (needs -first_flood)')
p.add_argument('-do_local', action='store_true', help='with -do_bg: each map\'s colour scale stretched to its own DO range')
args = p.parse_args()
if args.do_local:
    args.do_bg = True
if args.do_bg and not args.first_flood:
    raise SystemExit('-do_bg needs -first_flood (one release per season)')


def first_flood(X, REL):
    """Keep only the first flood (F) release of each season's fortnight."""
    F = REL[REL.sub_tag.str.startswith('F')].copy()
    F['t0'] = pd.to_datetime(F.t0)
    keep = F.sort_values('t0').groupby('season').sub_tag.first()
    return (X[X.sub_tag.isin(keep.values)].reset_index(drop=True), REL[REL.sub_tag.isin(keep.values)],
            keep.to_dict())


TAG = ('_firstF' if args.first_flood else '') + (('_DOlocal' if args.do_local else '_DO') if args.do_bg else '')
RLAB = {}

LAYERS = [('surf', '_surf', 'surface third'), ('bot', '', 'bottom third')]
SEASONS = ['winter', 'low DO']
SCOL = {'winter': '#2a78d6', 'low DO': '#e8000d'}
I_LJ = 60
EDGES = np.array([float(e) for e in args.edges.split(',')])
TB = np.array([float(e) for e in args.track_bands.split(',')])

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_layer_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_depth_origin' / args.gtx
Lfun.make_dir(out_dir)

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                        / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
Vseg = segds.volume.to_pandas()
segds.close()
SEGS = {'cove': pr.COVE_SEGS, 'spu': ['pc_lp_p']}
outer = R['cove'] & (np.indices(lon.shape)[1] > I_LJ)
SRC = {'spu': R['spu'] & pr.seed_mask(R, 'spu'), 'cove': outer & pr.seed_mask(R, 'cove')}

# ============================================================ STEP 1 ===
def zeta0(t0, rn):
    V0 = Vseg[SEGS[rn]].sum(axis=1).reindex([t0], method='nearest').values[0]
    return (V0 - (h[R[rn]] * A[R[rn]]).sum()) / A[R[rn]].sum()


def available(t0):
    """Volume per EDGES bin available at release t0 (upper SP + outer cove)."""
    V = np.zeros(len(EDGES) - 1)
    for rn, m in SRC.items():
        z0 = zeta0(t0, rn)
        hh, aa = h[m], A[m] * pr.SEED[rn]['stride'] ** 2
        n = pr.n_levels(hh, rn)
        H = np.maximum(hh + z0, 0)
        for k in range(n.max()):
            sel = k < n
            cs = -(k + 0.5) / n[sel]
            d = -(z0 + cs * H[sel])                         # m below the surface
            V += np.histogram(d, EDGES, weights=aa[sel] * H[sel] / n[sel])[0]
    return V


# ============================================================ STEP 2 ===
D, rel_rows, XX = [], [], {}
for lay, sfx, lname in LAYERS:
    X = pd.read_pickle(in_dir / ('crossings%s.p' % sfx))
    REL = pd.read_csv(in_dir / ('summary%s.csv' % sfx), parse_dates=['t0'])
    if args.first_flood:
        X, REL, RLAB = first_flood(X, REL)
    XX[lay] = X
    for season in SEASONS:
        Vav = sum(available(t0) for t0 in REL[REL.season == season].t0)
        x = X[X.season == season]
        Vin = np.histogram(x.z0, EDGES, weights=x.w)[0]
        for k in range(len(EDGES) - 1):
            D.append(dict(layer=lay, season=season, z_top=EDGES[k], z_bot=EDGES[k + 1],
                          V_avail=Vav[k], V_in=Vin[k], frac=Vin[k] / Vav[k] if Vav[k] > 0 else np.nan,
                          share=Vin[k] / Vin.sum()))
        for st, xr_ in x.groupby('sub_tag'):
            o = np.argsort(xr_.z0.values); c = np.cumsum(xr_.w.values[o]) / xr_.w.sum()
            rel_rows.append(dict(layer=lay, season=season, sub_tag=st,
                                 z0_med=xr_.z0.values[o][np.searchsorted(c, 0.5)]))
D = pd.DataFrame(D)
D.to_csv(out_dir / ('depth_profiles%s.csv' % TAG), index=False, float_format='%.4g')
RM = pd.DataFrame(rel_rows)
print('STEP 2: fraction entering / share, by starting depth')
for lay, _, lname in LAYERS:
    d = D[D.layer == lay].pivot_table(index=['z_top', 'z_bot'], columns='season', values=['frac', 'share'])
    print('\n%s\n%s' % (lname, d.round(3).to_string()))
    r = RM[RM.layer == lay].groupby('season').z0_med.agg(['mean', 'min', 'max'])
    print('median starting depth per release [m]:\n%s' % r.round(1).to_string())

# ============================================================ STEP 3 ===
fig, axs = plt.subplots(2, 2, figsize=(10, 9), sharey=True)
for r_, (lay, _, lname) in enumerate(LAYERS):
    for c_, (col, lab) in enumerate([('frac', 'fraction of the water at that depth that enters (7 d)'),
                                     ('share', 'share of everything that enters')]):
        ax = axs[r_, c_]
        for season in SEASONS:
            d = D[(D.layer == lay) & (D.season == season)]
            ax.stairs(d[col].values, np.r_[d.z_top.values, d.z_bot.values[-1]], orientation='horizontal',
                      color=SCOL[season], lw=2, label=season, baseline=None)
        ax.set_ylim(EDGES[-2] + 10, 0)
        ax.grid(alpha=0.3)
        ax.set_xlim(left=0)
        if r_ == 1:
            ax.set_xlabel(lab, fontsize=9)
        if c_ == 0:
            ax.set_ylabel('%s crossers\nstarting depth [m]' % lname, fontsize=10)
        if r_ == 0 and c_ == 0:
            ax.legend(fontsize=9)
fig.suptitle('%s: starting depth of water crossing Lovejoy (pc_lj), winter vs low-DO fortnight 2024'
             % args.gtx, fontsize=11)
fig.tight_layout()
if not args.do_bg:
    fig.savefig(out_dir / ('depth_profiles%s.png' % TAG), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)

# --- tracks
dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
ms, mc = R['spu'], R['cove']
xs = [lon[ms].min(), lon[ms].max(), lon[mc].min()]
ys = [lat[ms].min(), lat[ms].max(), lat[mc].min(), lat[mc].max()]
aa = [min(xs) - 4 * dlon, max(xs) + 4 * dlon, min(ys) - 4 * dlat, max(ys) + 4 * dlat]
sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
SECT = {sn: pickle.load(open(sect_dir / (sn + '.p'), 'rb')) for sn in ['pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']}
CMAP = cmocean.cm.deep
rng = np.random.default_rng(0)
DOBG = {}
if args.do_bg:
    from matplotlib.colors import ListedColormap
    DO_CMAP, DO_NORM = dob.do_cmap()
    REL0 = pd.read_csv(in_dir / 'summary.csv', parse_dates=['t0'])
    for season, st in RLAB.items():
        t0 = REL0[REL0.sub_tag == st].t0.iloc[0]
        for lay, _, _ in LAYERS:
            DOBG[(season, lay)] = dob.layer_do(Ldir, args.gtx, t0, lay)
            print('DO background %s %s: %s at %s' % (season, lay, DOBG[(season, lay)][3], DOBG[(season, lay)][4]))
    # starting depth as the track bands, warm palette (kept away from the hypoxia crimson)
    CMAP = ListedColormap([plt.cm.plasma(v) for v in [0.95, 0.75, 0.55, 0.3][:len(TB) - 1]])


def norm_of(key):
    return dob.local_norm(*DOBG[key][:3], aa) if args.do_local else DO_NORM


def base_map(ax, labels=True, key=None):
    if DOBG:
        lo, la, DO = DOBG[key][:3]
        ax.pcolormesh(lo, la, DO, cmap=DO_CMAP, norm=norm_of(key), shading='nearest', zorder=1)
    else:
        ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 0, h), cmap='Greys', vmin=0, vmax=400,
                      shading='nearest', zorder=1)
    pfun.add_coast(ax, color='k', linewidth=0.5)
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


def draw(ax, x, norm, lw, alpha, ms):
    idx = rng.permutation(len(x))
    jit = np.random.default_rng(1).uniform(-0.5, 0.5, (len(x), 2)) * [dlon, dlat]
    segs, cols, x0, y0 = [], [], [], []
    for q in idx:
        r = x.iloc[q]
        xx, yy = lon[r.J, r.I] + jit[q, 0], lat[r.J, r.I] + jit[q, 1]
        segs.append(np.column_stack([xx, yy])); cols.append(CMAP(norm(r.z0)))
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


norm = BoundaryNorm(TB, len(TB) - 1, clip=True) if DOBG else Normalize(0, args.zmax)
BLAB0 = ['%g-%g m' % (TB[k], TB[k + 1]) if k < len(TB) - 2 else '>%g m' % TB[k] for k in range(len(TB) - 1)]
fig, axs = plt.subplots(2, 2, figsize=(16, 12.5))
for r_, (lay, _, lname) in enumerate(LAYERS):
    for c_, season in enumerate(SEASONS):
        ax = axs[r_, c_]
        base_map(ax, labels=True, key=(season, lay))
        x = XX[lay][XX[lay].season == season]
        draw(ax, x, norm, lw=0.7 if TAG else 0.35, alpha=0.6 if TAG else 0.35, ms=3 if TAG else 2.2)
        ax.set_title('%s%s, %s: %d crossers, all drawn' % (season, ' ' + RLAB[season] if TAG else '', lname, len(x)), fontsize=11)
        if c_:
            ax.set_yticklabels([])
sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
if DOBG:
    fig.subplots_adjust(right=0.80 if args.do_local else 0.82)
    cb = fig.colorbar(sm, cax=fig.add_axes([0.905, 0.15, 0.012, 0.65] if args.do_local else [0.835, 0.15, 0.012, 0.65]))
    cb.set_ticks(TB[:-1] + np.diff(TB) / 2); cb.set_ticklabels(BLAB0)
    if args.do_local:
        fig.subplots_adjust(wspace=0.22)
        for r_, (lay, _, _) in enumerate(LAYERS):
            for c_, season in enumerate(SEASONS):
                dob.inset_cbar(axs[r_, c_], norm_of((season, lay)), DO_CMAP)
    else:
        do_colorbar(fig, [0.935, 0.15, 0.012, 0.65])
else:
    cb = fig.colorbar(sm, ax=axs, fraction=0.02, pad=0.01, extend='max')
cb.set_label('starting depth [m]')
fig.suptitle('%s: tracks of water crossing Lovejoy (pc_lj) within 7 d, coloured by starting depth, 2024%s'
             % (args.gtx, '\nbackground: DO at the release hour, mean over each row\'s layer' if DOBG else ''), fontsize=13)
fig.savefig(out_dir / ('depth_tracks%s.png' % TAG), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)

nb = len(TB) - 1
BLAB = ['%g-%g m' % (TB[k], TB[k + 1]) if k < nb - 1 else '>%g m' % TB[k] for k in range(nb)]
for lay, sfx, lname in LAYERS:
    X = XX[lay]
    fig, axs = plt.subplots(2, nb, figsize=(3.6 * nb, 5.8))
    for r_, season in enumerate(SEASONS):
        d = D[(D.layer == lay) & (D.season == season)]
        for k in range(nb):
            ax = axs[r_, k]
            base_map(ax, labels=False, key=(season, lay))
            x = X[(X.season == season) & (X.z0 >= TB[k]) & (X.z0 < TB[k + 1])]
            draw(ax, x, norm, lw=0.7 if TAG else 0.4, alpha=0.6 if TAG else 0.4, ms=2.5 if TAG else 1.8)
            sh = x.w.sum() / X[X.season == season].w.sum()
            ax.set_title('start %s\nshare %.2f (n %d)' % (BLAB[k], sh, len(x)), fontsize=9)
            if k == 0:
                ax.set_ylabel(season + ('\n' + RLAB[season] if TAG else ''), fontsize=11)
    fig.suptitle('%s crossers of pc_lj by starting depth, within 7 d: every crossing particle%s'
                 % (lname, '; background: %s DO at the release hour' % lname if DOBG else ''), fontsize=11)
    fig.tight_layout()
    if DOBG and args.do_local:
        for r_, season in enumerate(SEASONS):
            dob.inset_cbar(axs[r_, -1], norm_of((season, lay)), DO_CMAP)
    elif DOBG:
        fig.subplots_adjust(right=0.93)
        do_colorbar(fig, [0.945, 0.15, 0.008, 0.65])
    fig.savefig(out_dir / ('depth_tracks_by_band%s%s.png' % (sfx, TAG)), dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)
print('\nSTEP 3: saved {1}depth_tracks{0}.png, depth_tracks_by_band[_surf]{0}.png ->'.format(TAG, '' if args.do_bg else 'depth_profiles%s.png, ' % TAG), out_dir)
