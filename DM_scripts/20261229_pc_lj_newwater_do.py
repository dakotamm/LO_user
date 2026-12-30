"""
The Lynch-Cove-style DO_deep vs DO_in figure at Lovejoy (pc_lj), with DO_in
taken from water that has NEVER BEEN INSIDE PENN COVE: upper-Saratoga pcsrc
particles crossing pc_lj on their first pass through the cove.

STEP cross (apogee, next to the reduced files; one small file per release, resumes)
    population  upper-Saratoga cohort only (seeded outside pc_lp); the cove
                cohort, including the outer cove between pc_lj and pc_lp, is left out
    first pass  first hour inside the cove (pcsrc_regions cove = landward of
                pc_lp), then the first outside -> inside step across pc_lj with
                NO frame outside the cove in between (a trip back out through
                pc_lp disqualifies it); the pc_lj crossing must be within
                -days_in of release
    stored      hour of the crossing, cs at the line (linear in longitude),
                cell + cs at the two frames, release-tide volume
STEP do (Mac; needs cross/ + the pc_cove_o2 box)
    DO_in = mean of DO at the two crossing frames (box, cs_depth.at_cs);
    layer: bot = cs at the line <= -2/3, subox = below the oxycline (max dDO/dz)
    of the first-inside column at that hour
STEP plot (Mac), for -layer bot and subox:
    x  monthly volume-weighted DO_in of first-pass crossers in that layer,
       by month of the crossing
    y  monthly DO_deep for the same layer, unchanged from
       20261218_pc_lj_do_in_vs_deep.py (cached daily_<gtx>[_subox].csv)
    colour  monthly mean particle residence (same as before)
    grey    one per release: its crossers' DO_in vs the hourly DO_deep at each
            crossing hour, same weights
    pink    months whose hourly DO_deep dropped below 2 mg/L

Outputs: LO_output/DM_outs/20261229_pc_lj_newwater_do/<gtx>/
    cross/<sub_tag>.p, cross_do_<YM>.p, newwater_<YM>[_subox].png, monthly/releases CSVs

Mac test (Aug 2025 reduced files are local; there is no 2025 residence, so no colour):
    python 20261229_pc_lj_newwater_do.py -year 2025 -month 8
apogee:
    nohup python 20261229_pc_lj_newwater_do.py -year 2024 -step cross > pc_lj_newwater_cross.log 2>&1 &
then copy DM_outs/20261229_pc_lj_newwater_do/<gtx>/cross/ to the Mac and run -step do, then -step plot.
"""
import argparse
import pickle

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
p.add_argument('-year', type=int, default=2024)
p.add_argument('-month', type=int, default=0, help='0 = all months of -year')
p.add_argument('-days_in', type=float, default=7.0, help='pc_lj crossing within this many days of release')
p.add_argument('-step', default='all', choices=['cross', 'do', 'plot', 'all'])
p.add_argument('-box', default='pc_cove_o2_2024.01.01_2025.12.31')
args = p.parse_args()

I_LJ = 60
Ldir = Lfun.Lstart(gridname='wb1')
red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_lj_newwater_do' / args.gtx
cross_dir = out_dir / 'cross'
Lfun.make_dir(cross_dir)
pat = '*_%d.%02d.*.p' % (args.year, args.month) if args.month else '*_%d.*.p' % args.year
YM = '%d' % args.year + ('_%02d' % args.month if args.month else '')

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()

# ============================================================= STEP cross ===
if args.step in ['cross', 'all']:
    R = pr.regions(Ldir, lon, lat, mask == 1)
    cove = R['cove']
    inside = cove & (np.indices(lon.shape)[1] <= I_LJ)
    s_lj = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1' / 'pc_lj.p', 'rb'))
    lon_lj = float(np.mean(s_lj.x.values.astype(float)))
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()
    fns = sorted(red_dir.glob(pat))
    print('STEP cross: %d reduced releases (%s); cove %d cells, inside pc_lj %d'
          % (len(fns), pat, cove.sum(), inside.sum()), flush=True)

    for fn in fns:
        fo = cross_dir / fn.name
        if fo.exists():
            continue
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = meta['nf']
        m = np.where(P.cohort.values == 'spu')[0]                 # upper Saratoga only
        J = H['J'][:nf, m].astype(int); I = H['I'][:nf, m].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        inc = ok & cove[Jc, Ic]                                   # inside the cove (landward of pc_lp)
        ins = ok & inside[Jc, Ic]                                 # inside pc_lj
        outlj = ok & ~inside[Jc, Ic]
        CS = np.where(H['CS'][:nf, m] == -32768, np.nan, H['CS'][:nf, m] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)[m]
        k_max = int(round(args.days_in * 24)) - 1                 # crossing frame k+1 within days_in

        ever = inc.any(axis=0)
        kc = np.argmax(inc, axis=0)                               # first frame inside the cove
        step_in = outlj[:-1] & ins[1:]                            # outside pc_lj at k, inside at k+1
        tt = np.arange(nf - 1)[:, None]
        cand = step_in & (tt >= kc[None]) & (tt <= k_max)
        has = ever & cand.any(axis=0)
        kx = np.argmax(cand, axis=0)                              # first pc_lj crossing after entering the cove
        # first pass: every frame from first cove entry to the crossing is inside the cove
        left = (~inc) & (np.arange(nf)[:, None] >= kc[None]) & (np.arange(nf)[:, None] <= kx[None] + 1)
        first = has & ~left.any(axis=0)
        n = np.where(first)[0]
        k = kx[n]
        x0 = lon[Jc[k, n], Ic[k, n]]; x1 = lon[Jc[k + 1, n], Ic[k + 1, n]]
        with np.errstate(invalid='ignore', divide='ignore'):
            f = np.clip((x0 - lon_lj) / np.where(x0 != x1, x0 - x1, np.nan), 0, 1)
        f = np.where(np.isfinite(f), f, 0.5)
        C = pd.DataFrame(dict(sub_tag=meta['sub_tag'], t0=t0, pidx=m[n], w=w[n], k_cove=kc[n], k_x=k,
                              cs_x=CS[k, n] + f * (CS[k + 1, n] - CS[k, n]),
                              J0=Jc[k, n], I0=Ic[k, n], CS0=CS[k, n],
                              J1=Jc[k + 1, n], I1=Ic[k + 1, n], CS1=CS[k + 1, n]))
        st = dict(n_spu=len(m), n_cove_in=int((ever & (kc <= k_max)).sum()),
                  n_cross=int(has.sum()), n_first=len(n))
        pickle.dump(dict(t0=t0, nf=nf, stats=st, cross=C), open(fo, 'wb'))
        print('  %-14s spu %d | entered cove %4d | crossed pc_lj %4d | first pass %4d (%.0f%% of crossers)'
              % (meta['sub_tag'], st['n_spu'], st['n_cove_in'], st['n_cross'], st['n_first'],
                 100 * st['n_first'] / max(st['n_cross'], 1)), flush=True)

# ================================================================= STEP do ===
fn_do = out_dir / ('cross_do_%s.p' % YM)
if args.step in ['do', 'all']:
    import cs_depth
    fls = sorted(cross_dir.glob(pat))
    C = pd.concat([pickle.load(open(f, 'rb'))['cross'] for f in fls], ignore_index=True)
    C['t_x'] = C.t0 + pd.to_timedelta(C.k_x + 1, unit='h')          # first frame inside pc_lj
    print('STEP do: %d releases, %d first-pass crossers' % (len(fls), len(C)), flush=True)
    bx = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'box' / (args.box + '.nc'))
    bj0 = int(np.argmin(np.abs(lat[:, 0] - float(bx.lat_rho[0, 0]))))
    bi0 = int(np.argmin(np.abs(lon[0, :] - float(bx.lon_rho[0, 0]))))
    NJ, NI = bx.sizes['eta_rho'], bx.sizes['xi_rho']
    assert np.allclose(lon[bj0:bj0 + NJ, bi0:bi0 + NI], bx.lon_rho.values)
    V = cs_depth.sigma_info(bx)
    BH = bx.h.values
    bt = pd.DatetimeIndex(bx.ocean_time.values)
    Q = pd.concat([pd.DataFrame(dict(row=np.arange(len(C)), fr=fr,
                                     t=(C.t0 + pd.to_timedelta(C.k_x + fr, unit='h')).values,
                                     jb=C['J%d' % fr].values - bj0, ib=C['I%d' % fr].values - bi0,
                                     cs=C['CS%d' % fr].values)) for fr in [0, 1]], ignore_index=True)
    Q['it'] = bt.get_indexer(pd.DatetimeIndex(Q.t))
    inbox = (Q.jb >= 0) & (Q.jb < NJ) & (Q.ib >= 0) & (Q.ib < NI) & (Q.it >= 0) & np.isfinite(Q.cs)
    print('  %d frame samples, %.3f%% outside the box (-> NaN)' % (len(Q), 100 * (1 - inbox.mean())), flush=True)
    Q['DO'] = np.nan
    Q['F_oxy'] = np.nan
    Qi = Q[inbox]
    its = np.unique(Qi.it.values)
    for b in range(0, len(its), 500):
        blk = its[b:b + 500]
        OX = bx.oxygen.isel(ocean_time=blk).values * 32 / 1000
        pos = {it: n for n, it in enumerate(blk)}
        for it, s in Qi[Qi.it.isin(blk)].groupby('it'):
            o3 = OX[pos[it]]
            j, i = s.jb.values, s.ib.values
            Q.loc[s.index, 'DO'] = cs_depth.at_cs(o3, s.cs.values, j, i, BH, V)
            m1 = (s.fr == 1).values                                 # oxycline of the first-inside column
            if m1.any():
                F = cs_depth.level_fraction(BH[j[m1], i[m1]], V)
                col = o3[:, j[m1], i[m1]]
                k = np.argmax(np.diff(col, axis=0) / np.diff(F, axis=0), axis=0)
                nn = np.arange(m1.sum())
                Q.loc[s.index[m1], 'F_oxy'] = 0.5 * (F[k, nn] + F[k + 1, nn])
        print('  box hours %d / %d' % (min(b + 500, len(its)), len(its)), flush=True)
    bx.close()
    pv = Q.pivot_table(index='row', columns='fr', values='DO', aggfunc='first').reindex(range(len(C)))
    C['DO_in'] = 0.5 * (pv[0] + pv[1]).values
    C['F_oxy'] = Q[Q.fr == 1].set_index('row').F_oxy.reindex(range(len(C))).values
    C['lay_bot'] = C.cs_x <= -2 / 3
    C['lay_subox'] = C.CS1 < C.F_oxy
    pickle.dump(C, open(fn_do, 'wb'))
    print('  saved %s; DO_in finite %.2f%%; crossers bottom third %.1f%%, below oxycline %.1f%%'
          % (fn_do.name, 100 * C.DO_in.notna().mean(), 100 * C.lay_bot.mean(), 100 * C.lay_subox.mean()), flush=True)

# =============================================================== STEP plot ===
if args.step in ['plot', 'all']:
    C = pickle.load(open(fn_do, 'rb'))
    C = C[C.DO_in.notna()]
    old_dir = Ldir['LOo'] / 'DM_outs' / '20261218_pc_lj_do_in_vs_deep'
    fn_res = (Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_do_residence_ts'
              / ('residence_%s_%d.csv' % (args.gtx, args.year)))
    res = pd.read_csv(fn_res) if fn_res.exists() else None
    if res is not None:
        res['t0'] = pd.to_datetime(res.t0, format='mixed')
    cmap = plt.get_cmap('plasma_r')
    norm = Normalize(0, 4)                                          # same scale as the earlier figures
    LIM = [0, 12]
    for lay, LT, ltxt in [('bot', '', 'bottom third'), ('subox', '_subox', 'below oxycline')]:
        D = pd.read_csv(old_dir / ('daily_%s%s.csv' % (args.gtx, LT)), index_col=0, parse_dates=True)
        dh = pd.read_csv(old_dir / ('deep_hourly_%s%s.csv' % (args.gtx, LT)), index_col=0, parse_dates=True).DO_deep
        c = C[C['lay_' + lay]].copy()
        c['DO_deep_h'] = dh.reindex(pd.DatetimeIndex(c.t_x)).values
        wm = lambda d, col: np.average(d[col], weights=d.w) if len(d) else np.nan
        RL = pd.DataFrame([dict(sub_tag=st, t0=d.t0.iloc[0], n=len(d), DO_in=wm(d, 'DO_in'),
                                DO_deep=wm(d.dropna(subset=['DO_deep_h']), 'DO_deep_h'))
                           for st, d in c.groupby('sub_tag')])
        RL.to_csv(out_dir / ('releases_%s%s.csv' % (YM, LT)), index=False, float_format='%.4g')
        # monthly: x by month of the crossing; y and colour exactly as in 20261218_pc_lj_do_in_vs_deep.py
        c['mo'] = pd.DatetimeIndex(c.t_x).month
        c = c[pd.DatetimeIndex(c.t_x).year == args.year]
        M = pd.DataFrame({'DO_in_new': c.groupby('mo').apply(lambda d: wm(d, 'DO_in'), include_groups=False),
                          'n_cross': c.groupby('mo').size()})
        Dy = D[D.index.year == args.year]
        M['DO_in_eul'] = Dy.groupby(Dy.index.month).DO_in.mean().reindex(M.index)
        M['DO_deep'] = Dy.groupby(Dy.index.month).DO_deep.mean().reindex(M.index)
        hy = dh[dh.index.year == args.year]
        M['hypoxic'] = (hy.groupby(hy.index.month).min() < 2).reindex(M.index).fillna(False)
        M['T_res'] = res.groupby(res.t0.dt.month).res_d.mean().reindex(M.index) if res is not None else np.nan
        M.index.name = 'month'
        M.to_csv(out_dir / ('monthly_%s%s.csv' % (YM, LT)), float_format='%.4g')
        print('\n%s\n%s' % (ltxt, M.round(2).to_string()))

        fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
        ax.scatter(RL.DO_in, RL.DO_deep, s=22, color='gray', alpha=0.5, edgecolor='none', zorder=2)
        ax.plot(LIM, LIM, color='0.35', lw=1, zorder=1)
        ax.text(1.3, 0.55, 'unity', rotation=45, fontsize=9, color='0.35', ha='left', va='bottom')
        for hyp, ec, lw in [(False, 'k', 0.8), (True, '#f4589c', 2.0)]:
            mm = M[M.hypoxic == hyp]
            if M.T_res.notna().any():
                ax.scatter(mm.DO_in_new, mm.DO_deep, s=90, marker='s', c=mm.T_res, cmap=cmap, norm=norm,
                           edgecolor=ec, linewidth=lw, zorder=3)
            else:
                ax.scatter(mm.DO_in_new, mm.DO_deep, s=90, marker='s', color='w', edgecolor=ec, linewidth=lw, zorder=3)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
        cb.set_label('Monthly mean residence time [days]')
        ax.set_xlim(LIM); ax.set_ylim(LIM)
        ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
        ax.set_aspect('equal')
        ax.grid(color='lightgray', linestyle='--', alpha=0.5, zorder=0)
        ax.set_xlabel(r'Monthly mean DO$_{in}$, new water [mg L$^{-1}$]')
        ax.set_ylabel(r'Monthly mean DO$_{deep}$ [mg L$^{-1}$]')
        ax.set_title('Penn Cove (inside Lovejoy), %s, %s' % (YM.replace('_', '-'), ltxt),
                     loc='left', fontweight='bold', fontsize=10)
        fn = out_dir / ('newwater_%s%s.png' % (YM, LT))
        fig.savefig(fn, bbox_inches='tight', dpi=500, transparent=True)
        plt.close(fig)
        print('saved', fn)
