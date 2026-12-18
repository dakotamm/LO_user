"""
TIERS 2-3 of the particle vertical-mixing check: in full 3-D runs, does the
random walk change where water goes, and does it change the RESULTS?

Runs (20261218_vmix_launch.py -what twins): -exp vmix_twins_20261218 = cove + upper Saratoga,
seeded as pcmap + pcsrc_spu, at the winter and low-DO first-flood releases
(F_2024.01.21, F_2024.08.30), 14 d, in variants
  base   the tracker as run for pcmap / pcsrc (ndiv 12, turbulent)
  nd60   -ndiv 60 (1-min step)
  lam    -laminar True (advection only: no random walk at all)
  orig   the ORIGINAL pcmap + pcsrc_spu runs of the same release, if still on
         disk (base vs orig = run-to-run random-walk noise)

TIER 2 (where the water goes, vertically)
  census     inside the cove, volume-weighted fraction of particles in 10
             equal depth-fraction bins (each bin holds the same water volume
             in every column). Read it against lam (no random walk) and with
             the labelled coverage of the cove beside it.
  transfer   cove starters in the bottom third (cs0 <= -2/3) now in the top
             third (cs >= -1/3), and the reverse, anywhere.
  dS         along-track salinity change S(t) - S0 of cove starters (the
             tracker's own particle salt): rms, and mean for bottom / top
             third starters. lam's dS is advection alone (plus the model's
             mixing of the salt field); the excess in base / nd60 is what the
             random walk adds. A relative index, not an absolute truth: the
             absolute test is Tier 1 (20261218_vmix_columns.py).
TIER 3 (the headline numbers, same definitions as the pc_lj work)
  retention  cove starters inside pc_lj (cove & i <= 60): never-left and
             still-inside curves, whole column and bottom third; 1/e times;
             mean time to first exit, non-leavers counted as 14 d.
  inflow     upper-SP + outer-cove starters crossing pc_lj (outside -> inside,
             hourly) within 7 d; cs at the line interpolated in lon; bottom
             third cs_x <= -2/3, surface third cs_x >= -1/3. Volume per
             layer and start depth of the crossers.

STEP 1 reduce  (apogee: reads the track files) -> red_<variant>_<period>.p
STEP 2 plot    (anywhere)  figures + vmix_twins_summary.csv

Output: LO_output/DM_outs/20261218_vmix_twins/<gtx>/

On apogee (after the launcher has finished):
  nohup python 20261218_vmix_twins.py -step all > vmix_twins.log 2>&1 &
On the Mac (copy red_*.p into the output folder first):
  run 20261218_vmix_twins.py -step plot
"""
import argparse
import pickle
import sys

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

import vmix_test_columns_20261218 as vc
import pcsrc_regions as pr
from pcmap_regions import regions

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-step', default='all', choices=['reduce', 'plot', 'all'])
p.add_argument('-periods', default=','.join(vc.PERIODS))
p.add_argument('-variants', default='base,nd60,lam,orig')
p.add_argument('-days', type=float, default=14.0)
p.add_argument('-days_in', type=float, default=7.0, help='inflow window [d]')
p.add_argument('-redo', action='store_true')
args = p.parse_args()
periods = args.periods.split(',')
variants = args.variants.split(',')

I_LJ = 60
Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_vmix_twins' / args.gtx
Lfun.make_dir(out_dir)
trk = Ldir['LOo'] / 'tracks2' / args.gtx
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)

# grid: wb1 grid.nc = the t0 grid (h and mask identical, wb1_grid_vs_run_mask)
g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
wet = g.mask_rho.values == 1
g.close()
lon_ax, lat_ax = lon[0, :], lat[:, 0]
dlon, dlat = lon_ax[1] - lon_ax[0], lat_ax[1] - lat_ax[0]
NR, NC = lon.shape
cove = regions(Ldir, lon, lat)['cove']
LON_LJ = 0.5 * (lon_ax[I_LJ] + lon_ax[I_LJ + 1])      # the pc_lj line, between i 60 | 61


def run_files(var, per):
    """Track file(s) of one variant; 'orig' = the pcmap + pcsrc_spu pair."""
    P = vc.PERIODS[per]
    if var == 'orig':
        return [trk / ('pcmap_3d_sh%d_%s' % (P['sh'], P['rel'])) / ('release_%s.nc' % P['date']),
                trk / ('pcsrc_spu_3d_sh%d_%s' % (P['sh'], P['rel'])) / ('release_%s.nc' % P['date'])]
    name = {'base': 'vmix_twins_20261218_3d_sh%d_%s', 'lam': 'vmix_twins_20261218_3d_laminar_sh%d_%s',
            'nd60': 'vmix_twins_20261218_3d_sh%d_ndiv60_%s', 'nd180': 'vmix_twins_20261218_3d_sh%d_ndiv180_%s'}[var] % (P['sh'], per)
    return [trk / name / ('release_%s.nc' % P['date'])]


def to_ji(plon, plat):
    ok = np.isfinite(plon) & np.isfinite(plat)
    i = np.zeros(plon.shape, dtype=np.int16); j = np.zeros(plon.shape, dtype=np.int16)
    i[ok] = np.clip(np.round((plon[ok] - lon_ax[0]) / dlon), 0, NC - 1)
    j[ok] = np.clip(np.round((plat[ok] - lat_ax[0]) / dlat), 0, NR - 1)
    return j, i, ok


# =========================================================== STEP 1 reduce
def reduce(var, per):
    fn_out = out_dir / ('red_%s_%s.p' % (var, per))
    if fn_out.is_file() and not args.redo:
        print('%s exists' % fn_out.name); return
    fns = run_files(var, per)
    if not all(f.is_file() for f in fns):
        print('MISSING %s %s: %s' % (var, per, ', '.join(str(f) for f in fns if not f.is_file()))); return
    nt = int(round(args.days * 24)) + 1
    parts = {k: [] for k in ['lon', 'lat', 'cs', 'salt']}
    for fn in fns:
        ds = xr.open_dataset(fn)
        if ds.sizes['Time'] < nt:
            print('WARNING %s has %d frames < %d' % (fn.name, ds.sizes['Time'], nt))
        n = min(nt, ds.sizes['Time'])
        for k in parts:
            parts[k].append(ds[k].values[:n].astype(np.float32))
        t = ds.ot.values[:n]
        ds.close()
    X = {k: np.concatenate(v, axis=1) for k, v in parts.items()}
    J, I, ok = to_ji(X['lon'], X['lat'])
    j0, i0 = J[0].astype(int), I[0].astype(int)
    coh = np.where(cove[j0, i0], 'cove', 'spu')
    # volume per particle = h A stride^2 / (particles counted in its start cell),
    # as in 20261013_pcsrc_reduce.py (mean sea level; no release-tide rescale,
    # which is the same for every variant of a release)
    cell = j0 * NC + i0
    cnt = np.bincount(cell, minlength=NR * NC)[cell]
    stride = np.where(coh == 'cove', pr.SEED['cove']['stride'], pr.SEED['spu']['stride'])
    vol = h[j0, i0] * A[j0, i0] * stride ** 2 / cnt
    D = dict(t=t, lon=X['lon'], J=J, I=I, ok=ok, CS=np.round(X['cs'] * 1e4).astype(np.int16),
             salt=X['salt'], j0=j0, i0=i0, cs0=X['cs'][0], h0=h[j0, i0], cohort=coh, vol=vol,
             meta=dict(var=var, per=per, files=[str(f) for f in fns]))
    pickle.dump(D, open(fn_out, 'wb'))
    print('wrote %s: %d particles (%d cove, %d spu), %d frames'
          % (fn_out.name, len(vol), (coh == 'cove').sum(), (coh == 'spu').sum(), len(t)))
    sys.stdout.flush()


if args.step in ['reduce', 'all']:
    for per in periods:
        for var in variants:
            reduce(var, per)


# =========================================================== STEP 2 plot
V_COL = {'base': 'tab:red', 'nd60': 'tab:orange', 'nd180': 'gold', 'lam': 'tab:blue', 'orig': '0.5'}
V_LAB = {'base': 'base (ndiv 12, as run)', 'nd60': 'ndiv 60', 'nd180': 'ndiv 180',
         'lam': 'laminar (no random walk)', 'orig': 'original pcmap + pcsrc_spu'}
NB = 10
EDGES = np.linspace(0, 1, NB + 1)
V_COVE = (h * A)[cove].sum()


def wmean(x, w):
    return np.nansum(x * w) / np.nansum(w * np.isfinite(x))


def efold(curve, hrs):
    """First hour the curve is below 1/e (no fit); NaN if never."""
    k = np.where(curve < np.exp(-1))[0]
    return hrs[k[0]] / 24 if len(k) else np.nan


def analyse(D):
    nt = len(D['t'])
    hrs = np.arange(nt)
    cs = D['CS'] / 1e4
    ok = D['ok']
    w = D['vol']
    inc = ok & cove[D['J'], D['I']]                       # inside the cove
    inlj = inc & (D['I'] <= I_LJ)                         # inside pc_lj
    cohc = D['cohort'] == 'cove'
    R = dict(hrs=hrs)
    # census: volume-weighted depth-fraction histogram inside the cove
    H = np.full((nt, NB), np.nan)
    for t in range(nt):
        m = inc[t]
        if m.sum() >= 50:
            H[t] = np.histogram(np.clip(cs[t, m] + 1, 0, 1 - 1e-9), EDGES, weights=w[m])[0] / w[m].sum()
    R['census'] = H
    R['coverage'] = np.array([w[inc[t]].sum() for t in range(nt)]) / V_COVE
    # transfer between thirds, cove starters
    bot0, top0 = cohc & (D['cs0'] <= -2 / 3), cohc & (D['cs0'] >= -1 / 3)
    R['bot_to_top'] = np.array([wmean((cs[t] >= -1 / 3)[bot0] * 1.0, w[bot0]) for t in range(nt)])
    R['top_to_bot'] = np.array([wmean((cs[t] <= -2 / 3)[top0] * 1.0, w[top0]) for t in range(nt)])
    # along-track salinity change, cove starters
    dS = np.where(ok, D['salt'] - D['salt'][0][None], np.nan)
    R['rms_dS'] = np.sqrt(np.array([wmean(dS[t, cohc] ** 2, w[cohc]) for t in range(nt)]))
    R['dS_bot'] = np.array([wmean(dS[t, bot0], w[bot0]) for t in range(nt)])
    R['dS_top'] = np.array([wmean(dS[t, top0], w[top0]) for t in range(nt)])
    # retention at pc_lj: cove starters inside pc_lj
    st = cohc & inlj[0]
    for lay, sel in [('all', st), ('bot', st & (D['cs0'] <= -2 / 3))]:
        still = inlj[:, sel]
        never = np.logical_and.accumulate(still, axis=0)
        R['still_' + lay] = (still * w[sel]).sum(axis=1) / w[sel].sum()
        R['never_' + lay] = (never * w[sel]).sum(axis=1) / w[sel].sum()
        R['res_' + lay] = wmean(never.sum(axis=0) / 24.0, w[sel])         # first exit, censored at the record end
    # inflow through pc_lj: upper-SP + outer-cove starters, first outside -> inside step within days_in
    elig = (D['cohort'] == 'spu') | (cohc & (D['i0'] > I_LJ))
    elig &= ~inlj[0]
    nin = int(round(args.days_in * 24))
    step = ~inlj[:nin] & inlj[1:nin + 1] & ok[:nin] & ok[1:nin + 1]
    has = step.any(axis=0) & elig
    k = np.argmax(step, axis=0)
    pidx = np.where(has)[0]
    kk = k[pidx]
    l0, l1 = D['lon'][kk, pidx], D['lon'][kk + 1, pidx]
    f = np.clip((LON_LJ - l0) / np.where(l1 != l0, l1 - l0, np.nan), 0, 1)
    f = np.where(np.isfinite(f), f, 0.5)
    csx = (1 - f) * cs[kk, pidx] + f * cs[kk + 1, pidx]
    R['in_csx'] = csx
    R['in_w'] = w[pidx]
    R['in_z0'] = -D['cs0'][pidx] * D['h0'][pidx]                       # start depth [m], at mean sea level
    R['in_vol_bot'] = w[pidx][csx <= -2 / 3].sum()
    R['in_vol_surf'] = w[pidx][csx >= -1 / 3].sum()
    return R


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(c, 0.5)]


def plot():
    RES = {}
    for per in periods:
        for var in variants:
            fn = out_dir / ('red_%s_%s.p' % (var, per))
            if fn.is_file():
                RES[(var, per)] = analyse(pickle.load(open(fn, 'rb')))
                print('analysed %s %s' % (var, per)); sys.stdout.flush()
    vv = [v for v in variants if any((v, per) in RES for per in periods)]
    npr = len(periods)

    # ---- fig 1: census profiles inside the cove
    snaps = [1, 3, 7]
    fig, axs = plt.subplots(npr, len(snaps), figsize=(4.0 * len(snaps), 4.6 * npr), sharey=True, squeeze=False)
    for r, per in enumerate(periods):
        for c, d in enumerate(snaps):
            ax = axs[r, c]
            for v in vv:
                if (v, per) not in RES:
                    continue
                Rv = RES[(v, per)]
                t = min(d * 24, len(Rv['hrs']) - 1)
                a = Rv['census'][t] * NB
                ax.stairs(a, EDGES, orientation='horizontal', color=V_COL[v], lw=1.6,
                          label=V_LAB[v] if (r, c) == (0, 0) else None)
            ax.axvline(1, color='k', lw=0.8)
            cov = RES[(vv[0], per)]['coverage'][min(d * 24, len(RES[(vv[0], per)]['hrs']) - 1)]
            ax.set_title('%s, day %d (labelled %.0f%% of cove)' % (per, d, 100 * cov), fontsize=10)
            ax.set_xlim(0, 2)
            ax.grid(**GRID)
            if r == npr - 1:
                ax.set_xlabel('volume fraction / even')
        axs[r, 0].set_ylabel('height in column (0 bed, 1 surface)')
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(vv), fontsize=8.5, frameon=False)
    fig.suptitle('Particles inside the cove by height (10 equal-volume bins); 1 = evenly spread', y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out_dir / 'vmix_twins_census.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 2: time series
    panels = [('census_top', 'top tenth, inside cove (even 0.1)'), ('census_bot', 'bottom tenth, inside cove (even 0.1)'),
              ('bot_to_top', 'bottom-third starters now in top third'), ('top_to_bot', 'top-third starters now in bottom third'),
              ('rms_dS', 'rms along-track dS (cove starters)'), ('dS_bot', 'mean dS, bottom-third starters')]
    fig, axs = plt.subplots(npr, len(panels), figsize=(3.4 * len(panels), 3.2 * npr), sharex=True, squeeze=False)
    for r, per in enumerate(periods):
        for c, (key, lab) in enumerate(panels):
            ax = axs[r, c]
            for v in vv:
                if (v, per) not in RES:
                    continue
                Rv = RES[(v, per)]
                y = (Rv['census'][:, -1] if key == 'census_top' else Rv['census'][:, 0] if key == 'census_bot' else Rv[key])
                ax.plot(Rv['hrs'] / 24, y, color=V_COL[v], lw=1.3, label=V_LAB[v] if (r, c) == (0, 0) else None)
            if key.startswith('census'):
                ax.axhline(0.1, color='k', lw=0.8)
            ax.set_title('%s: %s' % (per, lab), fontsize=9)
            ax.grid(**GRID)
            if r == npr - 1:
                ax.set_xlabel('days')
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(vv), fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out_dir / 'vmix_twins_timeseries.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 3: retention at pc_lj
    fig, axs = plt.subplots(npr, 2, figsize=(10, 3.8 * npr), sharex=True, sharey=True, squeeze=False)
    for r, per in enumerate(periods):
        for c, lay in enumerate(['all', 'bot']):
            ax = axs[r, c]
            for v in vv:
                if (v, per) not in RES:
                    continue
                Rv = RES[(v, per)]
                ax.plot(Rv['hrs'] / 24, Rv['still_' + lay], color=V_COL[v], lw=1.6,
                        label=V_LAB[v] if (r, c) == (0, 0) else None)
                ax.plot(Rv['hrs'] / 24, Rv['never_' + lay], color=V_COL[v], lw=1.1, ls='--')
            ax.axhline(np.exp(-1), color='k', lw=0.8)
            ax.set_title('%s: water starting inside pc_lj, %s' % (per, 'whole column' if lay == 'all' else 'bottom third'),
                         fontsize=10)
            ax.grid(**GRID)
            if r == npr - 1:
                ax.set_xlabel('days')
        axs[r, 0].set_ylabel('fraction (solid still inside, dashed never left)')
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(vv), fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out_dir / 'vmix_twins_retention.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 4: inflow through pc_lj within days_in: start depth of bottom- and surface-third crossers
    fig, axs = plt.subplots(npr, 2, figsize=(10, 3.8 * npr), sharey=True, squeeze=False)
    zb = np.arange(0, 62, 2)
    for r, per in enumerate(periods):
        for c, (lay, cut) in enumerate([('bottom third', lambda x: x <= -2 / 3), ('surface third', lambda x: x >= -1 / 3)]):
            ax = axs[r, c]
            for v in vv:
                if (v, per) not in RES:
                    continue
                Rv = RES[(v, per)]
                m = cut(Rv['in_csx'])
                hz = np.histogram(np.clip(Rv['in_z0'][m], 0, zb[-1] - 1e-6), zb, weights=Rv['in_w'][m])[0] / 1e6
                ax.stairs(hz, zb, orientation='horizontal', color=V_COL[v], lw=1.5,
                          label='%s: %.0f e6 m3' % (V_LAB[v], Rv['in_w'][m].sum() / 1e6))
            ax.set_title('%s: entering pc_lj in the %s within %g d' % (per, lay, args.days_in), fontsize=10)
            ax.set_xlabel('volume per 2 m start-depth bin [e6 m3]')
            ax.legend(fontsize=7.5)
            ax.grid(**GRID)
        axs[r, 0].set_ylabel('start depth [m]')
    axs[0, 0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / 'vmix_twins_inflow.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- summary table
    rows = []
    for (v, per), Rv in RES.items():
        d = dict(period=per, variant=v)
        for lay in ['all', 'bot']:
            d['still_1e_%s' % lay] = efold(Rv['still_' + lay], Rv['hrs'])
            d['never_1e_%s' % lay] = efold(Rv['never_' + lay], Rv['hrs'])
            d['res_first_exit_%s' % lay] = Rv['res_' + lay]
        for day in [1, 3, 7]:
            t = min(day * 24, len(Rv['hrs']) - 1)
            d['top10_d%d' % day] = Rv['census'][t, -1]
            d['bot10_d%d' % day] = Rv['census'][t, 0]
            d['bot_to_top_d%d' % day] = Rv['bot_to_top'][t]
            d['rms_dS_d%d' % day] = Rv['rms_dS'][t]
        d['in_vol_bot_e6'] = Rv['in_vol_bot'] / 1e6
        d['in_vol_surf_e6'] = Rv['in_vol_surf'] / 1e6
        mb = Rv['in_csx'] <= -2 / 3
        d['in_bot_median_z0'] = wmedian(Rv['in_z0'][mb], Rv['in_w'][mb]) if mb.any() else np.nan
        rows.append(d)
    T = pd.DataFrame(rows).sort_values(['period', 'variant'])
    T.to_csv(out_dir / 'vmix_twins_summary.csv', index=False, float_format='%.4f')
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(T.to_string(index=False))
    print('figures and vmix_twins_summary.csv in %s' % out_dir)


if args.step in ['plot', 'all']:
    plot()
