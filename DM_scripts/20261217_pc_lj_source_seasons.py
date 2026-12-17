"""
Seasonal source maps of the water crossing Lovejoy (pc_lj) into the inner cove
within 7 d: every pcsrc release of the year, grouped into four seasons by
release time. Extends 20261202_pc_lj_start_heat.py (two fortnights only) to the
whole year.

Figure (4 x 4): rows = seasons DJF / MAM / JJA / SON (release t0 month; DJF =
Jan, Feb and Dec of the same year). Columns:
  1  surface third (cs at the line >= -1/3): DENSITY, the % of that season's
     surface-third crossing volume that started in each seeding column (log)
  2  bottom third (cs at the line <= -2/3): DENSITY, as 1
  3  surface third: MEAN STARTING DEPTH of the crossers from each column
     (volume-weighted mean of z0, m below the surface)
  4  bottom third: MEAN STARTING DEPTH, as 3
A seeding column = a 2 x 2 block of cells (spu stride 2), all starting depths
pooled. Upper-Saratoga starters only, as in start_heat: outer-cove starters
(cove cells seaward of pc_lj, seeded at a different density) are left out.
Starting-depth columns are blank where fewer than -nmin particles crossed.

STEP 1 (-step reduce; apogee, next to the reduced files): per release, the
  first outside -> inside hourly step across pc_lj within -days, cs at the line
  interpolated by longitude, volume = release-tide volume. Logic copied from
  20261201_pc_lj_layer_source.py, both layers in one pass, no paths kept.
  Checkpoints to crossings_<year>_partial.p after every release and resumes
  from it. Output: crossings_<year>.p (one row per crosser in either layer) +
  summary_<year>.csv (per release).
STEP 2 (-step plot; Mac or apogee): the figure, from crossings_<year>.p.
  Output: source_seasons_<year>.png

Output folder: LO_output/DM_outs/20261217_pc_lj_source_seasons/<gtx>/

apogee:
  nohup python 20261217_pc_lj_source_seasons.py > pc_lj_source_seasons.log 2>&1 &
mac (after copying crossings_2024.p + summary_2024.csv):
  python 20261217_pc_lj_source_seasons.py -step plot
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
p.add_argument('-year', default='2024')
p.add_argument('-step', default='both', choices=['reduce', 'plot', 'both'])
p.add_argument('-days', type=float, default=7.0, help='only crossings within this lag')
p.add_argument('-nmin', type=int, default=3, help='min crossers for a column\'s mean start depth')
p.add_argument('-vmin', type=float, default=0.03, help='density: lowest value on the colour scale [%%]')
p.add_argument('-vmax', type=float, default=5.0, help='density: highest value on the colour scale [%%]')
args = p.parse_args()

I_LJ = 60                                      # rho column on the cove side of the pc_lj u-faces
STRIDE = 2                                     # spu seeding stride
SEASONS = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}
LAYERS = [('surf', 'surface third'), ('bot', 'bottom third')]
LAND_COLOR = '#e8e4dc'

Ldir = Lfun.Lstart(gridname='wb1')
red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_source_seasons' / args.gtx
Lfun.make_dir(out_dir)
x_fn = out_dir / ('crossings_%s.p' % args.year)
s_fn = out_dir / ('summary_%s.csv' % args.year)
part_fn = out_dir / ('crossings_%s_partial.p' % args.year)

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
SECT = {sn: pickle.load(open(sect_dir / (sn + '.p'), 'rb')) for sn in ['pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']}

# ============================================================ STEP 1 ===
if args.step in ['reduce', 'both']:
    inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
    lon_lj = float(np.mean(SECT['pc_lj'].x.values.astype(float)))
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()
    fns = sorted(red_dir.glob('[EF]_%s.*.p' % args.year))
    print('STEP 1: %d reduced files for %s' % (len(fns), args.year), flush=True)
    rows, summ = [], []
    if part_fn.exists():
        rows, summ = pickle.load(open(part_fn, 'rb'))
        print('  resuming: %d releases already done' % len(summ), flush=True)
    done = {s['sub_tag'] for s in summ}
    for fn in fns:
        if fn.stem in done:
            continue
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = min(meta['nf'], int(round(args.days * 24)) + 1)
        J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        ins = ok & inside[Jc, Ic]
        out = ok & ~inside[Jc, Ic]
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        elig = out[0]                                    # starts outside pc_lj
        step_in = out[:-1] & ins[1:]                     # outside at k, inside at k+1
        has = elig & step_in.any(axis=0)
        k = np.argmax(step_in, axis=0)                   # first crossing (k -> k+1)
        n = np.where(has)[0]
        kk = k[n]
        x0 = lon[Jc[kk, n], Ic[kk, n]]; x1 = lon[Jc[kk + 1, n], Ic[kk + 1, n]]
        with np.errstate(invalid='ignore', divide='ignore'):
            f = np.clip((x0 - lon_lj) / np.where(x0 != x1, x0 - x1, np.nan), 0, 1)
        f = np.where(np.isfinite(f), f, 0.5)             # same column both frames: midpoint
        cs_x = CS[kk, n] + f * (CS[kk + 1, n] - CS[kk, n])
        lay = np.where(cs_x >= -1 / 3, 'surf', np.where(cs_x <= -2 / 3, 'bot', 'mid'))
        coh = P.cohort.values
        keep = lay != 'mid'
        m = n[keep]
        rows.append(pd.DataFrame(dict(sub_tag=meta['sub_tag'], t0=t0, layer=lay[keep], cohort=coh[m],
                                      j0=P.j0.values[m].astype(int), i0=P.i0.values[m].astype(int),
                                      z0=-P.z0.values[m], w=w[m], lag_h=kk[keep] + 0.5, cs_x=cs_x[keep])))
        summ.append(dict(sub_tag=meta['sub_tag'], t0=t0, n_elig=int(elig.sum()), n_cross=len(n),
                         n_surf=int((lay == 'surf').sum()), n_bot=int((lay == 'bot').sum()),
                         V_cross=w[n].sum(), V_surf=w[n[lay == 'surf']].sum(), V_bot=w[n[lay == 'bot']].sum()))
        pickle.dump((rows, summ), open(part_fn, 'wb'))
        print('  %-13s t0 %s  eligible %5d  cross %5d  surf %4d  bot %4d'
              % (meta['sub_tag'], t0.strftime('%Y-%m-%d %H:%M'), elig.sum(), len(n),
                 (lay == 'surf').sum(), (lay == 'bot').sum()), flush=True)
    X = pd.concat(rows, ignore_index=True)
    S = pd.DataFrame(summ).sort_values('t0')
    pickle.dump(X, open(x_fn, 'wb'))
    S.to_csv(s_fn, index=False)
    part_fn.unlink(missing_ok=True)
    print('STEP 1: saved %s (%d crossers) + %s (%d releases)' % (x_fn.name, len(X), s_fn.name, len(S)), flush=True)

# ============================================================ STEP 2 ===
if args.step in ['plot', 'both']:
    X = pickle.load(open(x_fn, 'rb'))
    S = pd.read_csv(s_fn, parse_dates=['t0'])
    month_to_season = {mo: sn for sn, mos in SEASONS.items() for mo in mos}
    X['season'] = X.t0.dt.month.map(month_to_season)
    S['season'] = S.t0.dt.month.map(month_to_season)
    NREL = S.groupby('season').size().to_dict()
    X = X[X.cohort == 'spu']                                       # upper-Saratoga starters only

    dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
    ms, mc = R['spu'], R['cove']
    aa = [min(lon[ms].min(), lon[mc].min()) - 4 * dlon, lon[ms].max() + 4 * dlon,
          min(lat[ms].min(), lat[mc].min()) - 4 * dlat, max(lat[ms].max(), lat[mc].max()) + 4 * dlat]

    def to_grid(ser):
        G = np.full(lon.shape, np.nan)
        for (j0, i0), v in ser.items():
            G[j0:j0 + STRIDE, i0:i0 + STRIDE] = v
        return np.ma.masked_where((mask == 0) | ~np.isfinite(G), G)

    def density(x):
        col = x.groupby(['j0', 'i0']).w.sum()
        return 100 * col / col.sum()

    def mean_depth(x):
        gb = x.assign(zw=x.z0 * x.w).groupby(['j0', 'i0'])
        zbar = gb.zw.sum() / gb.w.sum()                            # volume-weighted mean z0
        return zbar[gb.size() >= args.nmin]

    ZMAX = 10 * np.ceil(np.nanpercentile([v for sn in SEASONS for lk, _ in LAYERS
                                          for v in mean_depth(X[(X.season == sn) & (X.layer == lk)]).values],
                                         99) / 10)
    COLS = [('dens', 'surf'), ('dens', 'bot'), ('depth', 'surf'), ('depth', 'bot')]
    STY = {'dens': (cmocean.cm.matter, LogNorm(args.vmin, args.vmax), 'both',
                    '% of the season\'s crossing volume (per 2x2-cell column)'),
           'depth': (cmocean.cm.deep, Normalize(0, ZMAX), 'max', 'mean starting depth of crossers [m]')}
    LNAME = dict(LAYERS)

    fig, axs = plt.subplots(4, 4, figsize=(18, 14.5), layout='constrained')
    for r_, sn in enumerate(SEASONS):
        for c_, (kind, lk) in enumerate(COLS):
            ax = axs[r_, c_]
            x = X[(X.season == sn) & (X.layer == lk)]
            val = density(x) if kind == 'dens' else mean_depth(x)
            cmap, norm, _, _ = STY[kind]
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 1, mask), cmap=ListedColormap([LAND_COLOR]),
                          shading='nearest', zorder=0, rasterized=True)
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 0, h), cmap='Greys', vmin=0, vmax=400,
                          shading='nearest', zorder=1, rasterized=True)
            if len(val):
                ax.pcolormesh(lon, lat, to_grid(val), cmap=cmap, norm=norm, shading='nearest', zorder=2,
                              rasterized=True)
            pfun.add_coast(ax, color='k', linewidth=0.5)
            for s_name, s in SECT.items():
                ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-',
                        color='#e04256' if s_name == 'pc_lj' else 'k', lw=2.5 if s_name == 'pc_lj' else 1, zorder=10)
            ax.text(0.98, 0.03, 'n = %d' % len(x), transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
                    bbox=dict(fc='w', ec='none', alpha=0.8), zorder=11)
            pfun.dar(ax)
            ax.axis(aa)
            ax.tick_params(labelsize=8)
            if r_ < 3:
                ax.set_xticklabels([])
            if c_ > 0:
                ax.set_yticklabels([])
            if r_ == 0:
                ax.set_title('%s\n%s' % (LNAME[lk], 'source density' if kind == 'dens' else 'mean starting depth'),
                             fontsize=12)
            if c_ == 0:
                ax.set_ylabel('%s (%d releases)' % (sn, NREL.get(sn, 0)), fontsize=12)
            print('%-3s %-5s %-4s n=%5d  columns %4d  max %.2f'
                  % (sn, kind, lk, len(x), len(val), val.max() if len(val) else np.nan))
    for kind, cols in [('dens', [0, 1]), ('depth', [2, 3])]:
        cmap, norm, ext, lab = STY[kind]
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs[:, cols], location='bottom',
                          shrink=0.7, pad=0.01, aspect=40, extend=ext)
        cb.set_label(lab, fontsize=11)
    fig.suptitle('%s %s: where the water crossing Lovejoy (pc_lj) within %.0f d started (upper Saratoga only)'
                 % (args.gtx, args.year, args.days), fontsize=14)
    fn = out_dir / ('source_seasons_%s.png' % args.year)
    fig.savefig(fn, dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)
    print('STEP 2: saved', fn)
