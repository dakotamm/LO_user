"""
Where does the water that crosses Lovejoy (pc_lj) into the inner cove in the
BOTTOM THIRD of the water column come from?  Winter vs low-DO fortnight, 2024.
Track maps from the pcsrc reduced files (20261013_pcsrc_reduce.py). Runs on
apogee next to the reduced files.

STEP 0  settings: the two picked fortnights (20261125_pc_seasonal_fortnights.py
        PICK), every pcsrc release STARTING inside each window
STEP 1  the Lovejoy line: pc_lj is 8 u-faces between rho columns i=60|61, a
        straight N-S line. INSIDE = cove cells (pcsrc_regions cove) with i <= 60.
STEP 2  crossings, per release: eligible particles start OUTSIDE pc_lj (all
        upper-Saratoga particles + cove-cohort particles starting in the outer
        cove). Crossing = the first hour k -> k+1 the particle goes outside ->
        inside within -days. The fractional depth AT THE LINE is cs linearly
        interpolated between the two hourly frames by longitude (cell centres,
        never the display jitter). -layer bot: bottom third, cs_x <= -2/3;
        -layer surf: surface third, cs_x >= -1/3.
        Volume each particle stands for = release-tide volume
        (pcsrc_regions.release_tide_vol, same as 20261013_pcsrc_source.py).
STEP 3  figure: winter | low-DO maps of the bottom-third crossers' tracks from
        start (dot: upper SP, square: outer cove) to the crossing, coloured by
        STARTING depth band (same bands/colours as 20261013_pcsrc_movement.py);
        tracks drawn = a volume-weighted random sample of -nmax per season.
        Under each map: crossing volume by starting-depth band and origin group.

Output: LO_output/DM_outs/20261201_pc_lj_bottom_source/<gtx>/   (-layer surf: every name gets _surf)
        crossings.p    per bottom-third crosser: release, season, cohort, group,
                       j0, i0, z0, band, w (m3), k_x (hour index of first frame
                       inside), lag_h (hours to the crossing), cs_x, plus the
                       hourly cell path start -> first frame inside (J, I lists)
        summary.csv    per release: eligible / crossing at any depth / bottom
                       third (counts and volume)
        tracks.png

On apogee:
  nohup python 20261201_pc_lj_bottom_source.py > pc_lj_bottom_source.log 2>&1 &
  nohup python 20261201_pc_lj_bottom_source.py -layer surf > pc_lj_surf_source.log 2>&1 &
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import cmocean

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-days', type=float, default=7.0, help='only crossings within this lag')
p.add_argument('-layer', default='bot', choices=['bot', 'surf'],
               help='bot: cs at the line <= -2/3; surf: cs at the line >= -1/3')
p.add_argument('-bands', default='0,5,15,30', help='starting-depth band edges [m]')
p.add_argument('-nmax', type=int, default=400, help='tracks drawn per season (volume-weighted sample)')
args = p.parse_args()

# ============================================================ STEP 0 ===
# Fortnight windows copied from 20261125_pc_seasonal_fortnights.py (PICK; t1 from picks.csv)
WINDOWS = {'winter': ('2024-01-21 01:00', '2024-02-04 06:00'),
           'low DO': ('2024-08-28 17:00', '2024-09-12 06:00')}
SEASONS = list(WINDOWS)
I_LJ = 60                   # rho column on the cove side of the pc_lj u-faces

Ldir = Lfun.Lstart(gridname='wb1')
red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_bottom_source' / args.gtx
SFX = '' if args.layer == 'bot' else '_surf'
LNAME = {'bot': 'bottom-third', 'surf': 'surface-third'}[args.layer]
LCOND = {'bot': 'cs <= -2/3', 'surf': 'cs >= -1/3'}[args.layer]
Lfun.make_dir(out_dir)

# pre-filter on the date in the file name (no loading); exact t0 check in STEP 2
sel = {s: [] for s in SEASONS}
for fn in sorted(red_dir.glob('*_2024.*.p')):
    d = pd.Timestamp(fn.stem.split('_')[1].replace('.', '-'))
    for s, (a, b) in WINDOWS.items():
        if pd.Timestamp(a).normalize() <= d <= pd.Timestamp(b).normalize():
            sel[s].append(fn)
print('STEP 0: candidate files', {s: len(v) for s, v in sel.items()})

# ============================================================ STEP 1 ===
g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
wet = mask == 1
R = pr.regions(Ldir, lon, lat, wet)
inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
sect_dir = Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1'
s_lj = pickle.load(open(sect_dir / 'pc_lj.p', 'rb'))
lon_lj = float(np.mean(s_lj.x.values.astype(float)))
dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
print('STEP 1: inside pc_lj %d of %d cove cells; line at lon %.5f' % (inside.sum(), R['cove'].sum(), lon_lj))

segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                        / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
Vseg = segds.volume.to_pandas()
segds.close()

edges = [float(e) for e in args.bands.split(',')] + [np.inf]
nb = len(edges) - 1
BLAB = ['%g-%g m' % (edges[k], edges[k + 1]) if np.isfinite(edges[k + 1]) else '>%g m' % edges[k]
        for k in range(nb)]
BCOL = [cmocean.cm.deep(x) for x in np.linspace(0.25, 0.9, nb)]

# ============================================================ STEP 2 ===
rows, summ = [], []
for season in SEASONS:
    a, b = (pd.Timestamp(x) for x in WINDOWS[season])
    for fn in sel[season]:
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        if not (a <= t0 <= b):
            continue
        nf = min(meta['nf'], int(round(args.days * 24)) + 1)
        J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        ins = ok & inside[Jc, Ic]
        out = ok & ~inside[Jc, Ic]
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)

        elig = out[0]                                    # starts outside pc_lj
        step_in = out[:-1] & ins[1:]                     # (nf-1, NP): outside at k, inside at k+1
        has = elig & step_in.any(axis=0)
        k = np.argmax(step_in, axis=0)                   # first crossing (k -> k+1)
        n = np.where(has)[0]
        kk = k[n]
        x0 = lon[Jc[kk, n], Ic[kk, n]]; x1 = lon[Jc[kk + 1, n], Ic[kk + 1, n]]
        f = np.clip((x0 - lon_lj) / np.where(x0 != x1, x0 - x1, np.nan), 0, 1)
        f = np.where(np.isfinite(f), f, 0.5)             # same column both frames: midpoint
        cs_x = CS[kk, n] + f * (CS[kk + 1, n] - CS[kk, n])
        bot = (cs_x <= -2 / 3) if args.layer == 'bot' else (cs_x >= -1 / 3)   # the chosen layer
        z0 = -P.z0.values
        band = np.digitize(z0, edges[1:-1])
        coh = P.cohort.values
        summ.append(dict(season=season, sub_tag=meta['sub_tag'], t0=t0,
                         n_elig=int(elig.sum()), n_cross=len(n), n_lay=int(bot.sum()),
                         V_elig=w[elig].sum(), V_cross=w[n].sum(), V_lay=w[n[bot]].sum(),
                         V_lay_spu=w[n[bot]][coh[n[bot]] == 'spu'].sum(),
                         V_lay_outercove=w[n[bot]][coh[n[bot]] == 'cove'].sum()))
        for m, kx, cx in zip(n[bot], kk[bot] + 1, cs_x[bot]):
            rows.append(dict(season=season, sub_tag=meta['sub_tag'], t0=t0, cohort=coh[m],
                             group='upper SP' if coh[m] == 'spu' else 'outer cove',
                             j0=int(P.j0.values[m]), i0=int(P.i0.values[m]), z0=z0[m], band=int(band[m]),
                             w=w[m], k_x=int(kx), lag_h=float(kx - 1 + 0.5), cs_x=float(cx),
                             J=J[:kx + 1, m].copy(), I=I[:kx + 1, m].copy()))
        print('  %-7s %-13s t0 %s  eligible %5d  cross %5d  %s %4d (%.0f%% of crossing volume)'
              % (season, meta['sub_tag'], t0.strftime('%m-%d %H:%M'), elig.sum(), len(n), LNAME, bot.sum(),
                 100 * w[n[bot]].sum() / max(w[n].sum(), 1)))

X = pd.DataFrame(rows)
S = pd.DataFrame(summ)
S.to_csv(out_dir / ('summary%s.csv' % SFX), index=False)
pickle.dump(X, open(out_dir / ('crossings%s.p' % SFX), 'wb'))
print('\nSTEP 2: releases per season', S.groupby('season').size().to_dict())
for season in SEASONS:
    x = X[X.season == season]
    if len(x) == 0:
        continue
    tab = x.pivot_table(index='band', columns='group', values='w', aggfunc='sum', fill_value=0)
    tab = (tab / x.w.sum()).rename(index=dict(enumerate(BLAB)))
    print('\n%s: %d %s crossers; volume share by start band x origin group' % (season, len(x), LNAME))
    print(tab.round(3).to_string())
    print('  median lag %.1f h (volume-weighted mean %.1f h); median cs at the line %.2f'
          % (x.lag_h.median(), np.average(x.lag_h, weights=x.w), x.cs_x.median()))

# ============================================================ STEP 3 ===
ms, mc = R['spu'], R['cove']
xs = [lon[ms].min(), lon[ms].max(), lon[mc].min()]
ys = [lat[ms].min(), lat[ms].max(), lat[mc].min(), lat[mc].max()]
aa = [min(xs) - 4 * dlon, max(xs) + 4 * dlon, min(ys) - 4 * dlat, max(ys) + 4 * dlat]
hm = np.ma.masked_where(mask == 0, h)
rng = np.random.default_rng(0)
jit = rng.uniform(-0.5, 0.5, (100000, 2)) * [dlon, dlat]   # display only

fig = plt.figure(figsize=(16, 8.4))
gs = fig.add_gridspec(2, 2, height_ratios=[5.2, 1.6], hspace=0.22, wspace=0.08)
for c, season in enumerate(SEASONS):
    ax = fig.add_subplot(gs[0, c])
    ax.pcolormesh(lon, lat, hm, cmap='Greys', vmin=0, vmax=400, shading='nearest', zorder=1)
    pfun.add_coast(ax, color='k', linewidth=0.6)
    for sn in ['pc_lp', 'sp_mid', 'skagit_sp']:
        s = pickle.load(open(sect_dir / (sn + '.p'), 'rb'))
        ax.plot(s.x.values.astype(float), s.y.values.astype(float), '-', color='k', lw=1.5, zorder=7)
    ax.plot(s_lj.x.values.astype(float), s_lj.y.values.astype(float), '-', color='#e8000d', lw=3.5, zorder=10)
    ax.contour(lon, lat, mc.astype(float), [0.5], colors='k', linewidths=1.0, zorder=7)
    x = X[X.season == season].reset_index(drop=True)
    idx = np.arange(len(x))
    if len(x) > args.nmax:
        idx = np.sort(rng.choice(len(x), args.nmax, replace=False, p=x.w / x.w.sum()))
    for q in idx:
        r = x.loc[q]
        jx, jy = jit[q % len(jit)]
        xx, yy = lon[r.J, r.I] + jx, lat[r.J, r.I] + jy
        ax.add_collection(LineCollection([np.column_stack([xx, yy])], colors=[BCOL[r.band]],
                                         linewidths=0.6, alpha=0.5, zorder=8))
        ax.plot(xx[0], yy[0], 'o' if r.group == 'upper SP' else 's', ms=4, mfc=BCOL[r.band],
                mec='w', mew=0.5, zorder=9)
    pfun.dar(ax)
    ax.axis(aa)
    ax.tick_params(labelsize=9)
    if c:
        ax.set_yticklabels([])
    a, b = WINDOWS[season]
    nrel = (S.season == season).sum()
    ax.set_title('%s: %s to %s (%d releases)\n%d %s crossers of pc_lj within %.0f d, %d drawn'
                 % (season, a[:10], b[:10], nrel, len(x), LNAME, args.days, len(idx)), fontsize=11)
    if c == 0:
        hd = [Line2D([], [], color=BCOL[k], lw=2, label='start ' + BLAB[k]) for k in range(nb)]
        hd += [Line2D([], [], marker='o', ls='none', ms=6, mfc='0.5', mec='w', label='start in upper SP'),
               Line2D([], [], marker='s', ls='none', ms=6, mfc='0.5', mec='w', label='start in outer cove'),
               Line2D([], [], color='#e8000d', lw=3, label='pc_lj')]
        ax.legend(handles=hd, loc='lower left', fontsize=8, framealpha=0.92)

    axb = fig.add_subplot(gs[1, c])
    tab = x.pivot_table(index='band', columns='group', values='w', aggfunc='sum', fill_value=0)
    tab = tab.reindex(range(nb), fill_value=0) / max(x.w.sum(), 1)
    left = np.zeros(nb)
    for grp, hatch in [('upper SP', None), ('outer cove', '///')]:
        v = tab[grp].values if grp in tab else np.zeros(nb)
        axb.barh(range(nb), v, left=left, color=BCOL, hatch=hatch, edgecolor='w', label=grp)
        left += v
    axb.set_yticks(range(nb)); axb.set_yticklabels(['start ' + l for l in BLAB], fontsize=9)
    axb.invert_yaxis()
    axb.set_xlim(0, 1)
    axb.set_xlabel('share of %s crossing volume' % LNAME, fontsize=9)
    axb.grid(axis='x', alpha=0.3)
    if c == 0:
        axb.legend(fontsize=8, loc='lower right')
    else:
        axb.set_yticklabels([])
fig.suptitle('%s: source of %s (%s) inflow through Lovejoy (pc_lj), %s'
             % (args.gtx, LNAME, LCOND, WINDOWS[SEASONS[0]][0][:4]), fontsize=13)
fn_out = out_dir / ('tracks%s.png' % SFX)
fig.savefig(fn_out, dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('\nSTEP 3: saved', fn_out)
