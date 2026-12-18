"""
Inflowing vs deep DO at LOVEJOY (pc_lj), coloured by particle residence time:
the Penn Cove version of the Lynch Cove 'DO_deep vs DO_in' figure.

  x  DO_in    inflow-weighted DO in the BOTTOM THIRD of pc_lj. Hourly avg
              extraction (Huon q, oxygen, DZ) Godin-filtered to daily per cell;
              subtidal DO area weighted (<O dA>/<dA>); bottom third = cell
              centre at depth fraction <= -2/3 (daily mean DZ); inflow = cells
              with subtidal q into the cove (per-cell sign split, the
              eulerian_bulk 'cell' rule). DO_in = sum(q O) / sum(q) over them.
  y  DO_deep  volume-mean DO of the BOTTOM THIRD (depth fraction <= -2/3)
              landward of pc_lj (cove cells, i <= 60 -- the particle 'inside
              pc_lj' mask), from the hourly pc_cove_o2 box (his snapshots),
              then Godin-filtered to daily.
  colour      particle residence of the bottom third inside pc_lj (volume-
              weighted mean time to first exit, censored at 14 d), from
              DM_outs/20261217_pc_lj_do_residence_ts/residence_<gtx>_<year>.csv;
              monthly mean over releases starting in that month.

  squares     monthly means (calendar months of -year)
  grey dots   one per release: daily DO_in and DO_deep averaged over the
              release's first -win_days (+/- 12 h), as in 20261217_pc_lj_retention_vs_tef.py
  pink edge   months in which the hourly DO_deep dropped below 2 mg/L

  -layer subox replaces 'bottom third' on BOTH axes with water below the
  oxycline = the level interface with the largest dDO/dz in each column:
  at pc_lj from each face's daily (Godin) DO profile, inside the cove from
  every column's hourly profile. Outputs get the suffix _subox.

STEP calc caches the daily/hourly series (both years) to the output folder;
STEP plot reads them.

Outputs, to LO_output/DM_outs/20261218_pc_lj_do_in_vs_deep/:
  daily_<gtx>.csv, deep_hourly_<gtx>.csv          cached series
  monthly_<gtx>_<year>.csv, releases_<gtx>_<year>.csv
  pc_lj_do_in_vs_deep_<gtx>_<year>.png

run 20261218_pc_lj_do_in_vs_deep.py
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from lo_tools import Lfun
import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-ds0', default='2024.01.01')
p.add_argument('-ds1', default='2025.12.31')
p.add_argument('-year', type=int, default=2024)
p.add_argument('-win_days', type=float, default=3.0)
p.add_argument('-box', default='pc_cove_o2_2024.01.01_2025.12.31')
p.add_argument('-step', default='both', choices=['calc', 'plot', 'both'])
p.add_argument('-redo', action='store_true', help='recompute the cached series')
p.add_argument('-layer', default='bot', choices=['bot', 'subox'],
               help='bot = bottom third; subox = below the oxycline (max dDO/dz in each column)')
args = p.parse_args()

_spec = importlib.util.spec_from_file_location('exchange_fun', Path(__file__).parent / '20260916_exchange_fun.py')
xfun = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xfun)

Ldir = Lfun.Lstart(gridname='wb1')
dates = args.ds0 + '_' + args.ds1
out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_pc_lj_do_in_vs_deep'
Lfun.make_dir(out_dir)
LT = '' if args.layer == 'bot' else '_' + args.layer      # output suffix
fn_daily = out_dir / ('daily_%s%s.csv' % (args.gtx, LT))
fn_hourly = out_dir / ('deep_hourly_%s%s.csv' % (args.gtx, LT))
I_LJ = 60
O2MG = 32 / 1000            # mmol m-3 -> mg/L
BOT = -2 / 3


def below_oxycline(o, zc, ax=1):
    """Oxycline = the interface between adjacent levels with the largest
    dDO/dz (z up, so DO falling with depth is positive). Returns (mask of the
    levels below it, z of that interface). Levels run bed -> surface along ax."""
    o = np.moveaxis(o, ax, -1)
    zc = np.moveaxis(zc, ax, -1)
    with np.errstate(invalid='ignore', divide='ignore'):
        g = np.diff(o, axis=-1) / np.diff(zc, axis=-1)
    k = np.argmax(np.where(np.isfinite(g), g, -np.inf), axis=-1)       # interface k sits between levels k, k+1
    zi = 0.5 * (np.take_along_axis(zc, k[..., None], -1) + np.take_along_axis(zc, k[..., None] + 1, -1))[..., 0]
    msk = np.arange(o.shape[-1]) <= k[..., None]
    return np.moveaxis(msk, -1, ax), zi

# ================================================================ STEP calc ===
if args.step in ['calc', 'both'] and (args.redo or not fn_daily.exists()):
    # ---- DO_in: bottom-third inflow at pc_lj (hourly avg extraction) ----
    xs = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2' / ('extractions_avg_' + dates) / 'pc_lj.nc')
    tx = pd.DatetimeIndex(xs.time.values)
    q = xfun.INFLOW_SIGN['pc_lj'] * xs.q.values                     # (t, z, p), + into the cove
    DZ = xs.DZ.values
    dA = DZ * xs.dd.values[None, None, :]
    ox = xs.oxygen.values.astype(float) * O2MG
    xs.close()
    q_lp = xfun.godin_daily(q)
    dA_lp = xfun.godin_daily(dA)
    with np.errstate(invalid='ignore', divide='ignore'):
        o_lp = xfun.godin_daily(ox * dA) / dA_lp
    DZ_lp = xfun.godin_daily(DZ)
    H = DZ_lp.sum(axis=1, keepdims=True)                           # z index 0 = bed
    frac = (np.cumsum(DZ_lp, axis=1) - DZ_lp / 2) / H - 1           # depth fraction of cell centre
    if args.layer == 'bot':
        sel = frac <= BOT
        zox_lj = np.full(q_lp.shape[0], np.nan)
    else:                                                           # oxycline from the daily (subtidal) profile per face
        zab = np.cumsum(DZ_lp, axis=1) - DZ_lp / 2                  # height above the bed
        sel, zi = below_oxycline(o_lp, zab, ax=1)
        zox_lj = np.nanmean(H[:, 0, :] - zi, axis=1)                # oxycline depth below the surface, face mean
    fin = np.where((q_lp > 0) & sel, q_lp, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        DO_in = np.nansum(fin * o_lp, axis=(1, 2)) / np.nansum(fin, axis=(1, 2))
    Q_in_bot = np.nansum(fin, axis=(1, 2))
    td = pd.DatetimeIndex(xfun.daily_time(tx))
    print('DO_in (%s): %d days, mean %.2f mg/L, inflow in the layer mean %.1f m3/s, oxycline depth at pc_lj %.1f m'
          % (args.layer, len(td), np.nanmean(DO_in), Q_in_bot.mean(), np.nanmean(zox_lj)), flush=True)

    # ---- DO_deep: bottom-third volume mean landward of pc_lj (hourly box) ----
    g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
    lon, lat, mask = g.lon_rho.values, g.lat_rho.values, g.mask_rho.values
    g.close()
    R = pr.regions(Ldir, lon, lat, mask == 1)
    inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
    bx = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'box' / (args.box + '.nc'))
    bj0 = int(np.argmin(np.abs(lat[:, 0] - float(bx.lat_rho[0, 0]))))
    bi0 = int(np.argmin(np.abs(lon[0, :] - float(bx.lon_rho[0, 0]))))
    NJ, NI = bx.sizes['eta_rho'], bx.sizes['xi_rho']
    assert np.allclose(lon[bj0:bj0 + NJ, bi0:bi0 + NI], bx.lon_rho.values)
    ins_b = inside[bj0:bj0 + NJ, bi0:bi0 + NI]
    jj, ii = np.where(ins_b)
    js, is_ = slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1)
    m = ins_b[js, is_]
    A = (1 / (bx.pm.values * bx.pn.values))[js, is_]
    print('DO_deep: %d inside cells (box j %d-%d, i %d-%d)' % (m.sum(), js.start, js.stop - 1, is_.start, is_.stop - 1))
    tb = pd.DatetimeIndex(bx.ocean_time.values)
    DO_deep_h = np.full(len(tb), np.nan)
    zox_h = np.full(len(tb), np.nan)
    NB = 720
    for k0 in range(0, len(tb), NB):
        sl = slice(k0, min(k0 + NB, len(tb)))
        zw = bx.z_w[sl, :, js, is_].values
        zeta = bx.zeta[sl, js, is_].values
        o = bx.oxygen[sl, :, js, is_].values.astype(float) * O2MG
        dz = np.diff(zw, axis=1)
        fr = (0.5 * (zw[:, 1:] + zw[:, :-1]) - zeta[:, None]) / (zw[:, -1:] - zw[:, :1])
        if args.layer == 'bot':
            sel = fr <= BOT
        else:                                                       # hourly oxycline in every cove column
            zr = 0.5 * (zw[:, 1:] + zw[:, :-1])
            sel, zi = below_oxycline(o, zr, ax=1)
            zox_h[sl] = (np.where(m[None], zeta - zi, 0) * A[None]).sum(axis=(1, 2)) / (A * m).sum()
        w = np.where(sel & m[None, None], dz * A[None, None], 0.0)
        assert np.isfinite(o[w > 0]).all()
        DO_deep_h[sl] = np.where(w > 0, o * w, 0.0).sum(axis=(1, 2, 3)) / w.sum(axis=(1, 2, 3))  # land is NaN
        print('  box hours %d-%d of %d' % (sl.start, sl.stop - 1, len(tb)), flush=True)
    bx.close()
    deep_h = pd.DataFrame(dict(DO_deep=DO_deep_h, z_oxy_cove=zox_h), index=tb)
    deep_h.to_csv(fn_hourly, float_format='%.4f')
    deep_h = deep_h.DO_deep
    # Godin to daily on the same day stamps as DO_in (box at hh:00, extraction at hh:30)
    DO_deep_lp = pd.Series(xfun.godin_daily(DO_deep_h), index=pd.DatetimeIndex(xfun.daily_time(tb)))
    D = pd.DataFrame(dict(DO_in=DO_in, Q_in_layer=Q_in_bot, z_oxy_lj=zox_lj), index=td.floor('D'))
    D['DO_deep'] = DO_deep_lp.groupby(DO_deep_lp.index.floor('D')).mean().reindex(D.index)
    D.index.name = 'day'
    D.to_csv(fn_daily, float_format='%.4f')
    print('saved', fn_daily, flush=True)

if args.step == 'calc':
    raise SystemExit

# ================================================================ STEP plot ===
D = pd.read_csv(fn_daily, index_col=0, parse_dates=True)
deep_h = pd.read_csv(fn_hourly, index_col=0, parse_dates=True).DO_deep
res = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_do_residence_ts'
                  / ('residence_%s_%d.csv' % (args.gtx, args.year)))
res['t0'] = pd.to_datetime(res.t0, format='mixed')

# per release (grey dots)
day_t = D.index + pd.Timedelta(hours=12)              # daily Godin values sit at ~12:30
rows = []
for _, r in res.iterrows():
    a = r.t0 - pd.Timedelta(hours=12)
    b = r.t0 + pd.Timedelta(days=args.win_days, hours=12)
    s = D[(day_t >= a) & (day_t < b)]
    rows.append(dict(sub_tag=r.sub_tag, t0=r.t0, res_d=r.res_d, n_days=len(s),
                     DO_in=s.DO_in.mean(), DO_deep=s.DO_deep.mean()))
RL = pd.DataFrame(rows)
RL.to_csv(out_dir / ('releases_%s_%d%s.csv' % (args.gtx, args.year, LT)), index=False, float_format='%.4g')

# monthly (squares)
Dy = D[D.index.year == args.year]
M = Dy.groupby(Dy.index.month)[['DO_in', 'DO_deep']].mean()
M['T_res'] = res.groupby(res.t0.dt.month).res_d.mean()
M['n_rel'] = res.groupby(res.t0.dt.month).size()
hy = deep_h[deep_h.index.year == args.year]
M['DO_deep_min_h'] = hy.groupby(hy.index.month).min()
if 'z_oxy_lj' in Dy and Dy.z_oxy_lj.notna().any():
    M['z_oxy_lj'] = Dy.groupby(Dy.index.month).z_oxy_lj.mean()
    zc_ = pd.read_csv(fn_hourly, index_col=0, parse_dates=True).z_oxy_cove
    zc_ = zc_[zc_.index.year == args.year]
    M['z_oxy_cove'] = zc_.groupby(zc_.index.month).mean()
M['hypoxic'] = M.DO_deep_min_h < 2
M.index.name = 'month'
M.to_csv(out_dir / ('monthly_%s_%d%s.csv' % (args.gtx, args.year, LT)), float_format='%.4g')
print(M.round(2).to_string())

# ---- figure ----
cmap = plt.get_cmap('plasma_r')
vmax = float(np.ceil(M.T_res.max()))
norm = Normalize(0, vmax)
LIM = [0, 12]
fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
ax.scatter(RL.DO_in, RL.DO_deep, s=22, color='gray', alpha=0.5, edgecolor='none', zorder=2)
ax.plot(LIM, LIM, color='0.35', lw=1, zorder=1)
ax.text(1.3, 0.55, 'unity', rotation=45, fontsize=9, color='0.35', ha='left', va='bottom')
for hyp, ec, lw in [(False, 'k', 0.8), (True, '#f4589c', 2.0)]:
    mm = M[M.hypoxic == hyp]
    ax.scatter(mm.DO_in, mm.DO_deep, s=90, marker='s', c=mm.T_res, cmap=cmap, norm=norm,
               edgecolor=ec, linewidth=lw, zorder=3)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=ax, pad=0.02)
cb.set_label(r'Monthly mean residence time [days]')
ax.set_xlim(LIM); ax.set_ylim(LIM)
ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
ax.set_aspect('equal')
ax.grid(color='lightgray', linestyle='--', alpha=0.5, zorder=0)
ax.set_xlabel(r'Monthly mean DO$_{in}$ [mg L$^{-1}$]')
ax.set_ylabel(r'Monthly mean DO$_{deep}$ [mg L$^{-1}$]')
ax.set_title('Penn Cove (inside Lovejoy), %d%s' % (args.year, '' if args.layer == 'bot' else ', below oxycline'), loc='left', fontweight='bold', fontsize=10)
fn = out_dir / ('pc_lj_do_in_vs_deep_%s_%d%s.png' % (args.gtx, args.year, LT))
fig.savefig(fn, bbox_inches='tight', dpi=500, transparent=True)
plt.close(fig)
print('saved', fn)
