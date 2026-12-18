"""
DO of the SAME water going into and coming out of Lovejoy (pc_lj), from the
pcsrc particles (upper-Saratoga cohort + the spliced pcmap cove cohort).
No filtering, no background: every in -> out loop is its own reference.

STEP loops (apogee, next to the reduced files; one small file per release, so
           it resumes by skipping releases already written)
    inside  = cove cells (pcsrc_regions cove) with i <= 60, as everywhere for pc_lj
    entry   = any hour k -> k+1 a particle goes outside -> inside, k+1 within
              -days_in of release (every crossing, not just the first)
    exit    = the next hour k' -> k'+1 it goes inside -> outside
    tau     = k' - k hours (entry midpoint to exit midpoint); no exit within the
              track = censored
    cs at the line, in and out, interpolated by longitude between the two frames
    weight  = release-tide volume (pcsrc_regions.release_tide_vol)
STEP do   (Mac; needs loops/ + the pc_cove_o2 box)
    DO_entry = mean of DO at the two entry frames, DO_exit = same at the exit
    frames, both sampled at the particle's cell + depth fraction (cs_depth.at_cs,
    linear in z -- not the stored DO0 / DO-path files, see pcsrc_do_sigma_bug).
    Entry layer: bot = cs at the line <= -2/3; subox = below the oxycline (max
    dDO/dz) of the first-inside column at that hour.
STEP plot (Mac)
    loops with tau >= -min_h (tidal sloshing cut) and not censored;
    Lynch-style DO_exit vs DO_entry (grey = per-release means, squares = monthly
    means, colour = mean tau), plus tau distribution and dDO vs tau.

Outputs: LO_output/DM_outs/20261218_pc_lj_inout_do/<gtx>/
    loops/<sub_tag>.p, loops_do_<year>.p, inout_*.png, monthly/releases CSVs

Mac test (Aug 2025 reduced files are local):
    python 20261218_pc_lj_inout_do.py -year 2025 -month 8 -step all
apogee:
    nohup python 20261218_pc_lj_inout_do.py -year 2024 -step loops > pc_lj_inout_loops.log 2>&1 &
then copy DM_outs/20261218_pc_lj_inout_do/<gtx>/loops/ to the Mac and run -step do, -step plot.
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
p.add_argument('-days_in', type=float, default=7.0, help='entries within this many days of release')
p.add_argument('-step', default='all', choices=['loops', 'do', 'plot', 'all'])
p.add_argument('-box', default='pc_cove_o2_2024.01.01_2025.12.31')
p.add_argument('-layer', default='bot', choices=['bot', 'subox', 'all'], help='entry layer for the plots')
p.add_argument('-min_h', type=float, default=25.0, help='drop loops shorter than this [h] (tidal sloshing)')
args = p.parse_args()

I_LJ = 60
Ldir = Lfun.Lstart(gridname='wb1')
red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_pc_lj_inout_do' / args.gtx
loop_dir = out_dir / 'loops'
Lfun.make_dir(loop_dir)
pat = '*_%d.%02d.*.p' % (args.year, args.month) if args.month else '*_%d.*.p' % args.year
YM = '%d' % args.year + ('_%02d' % args.month if args.month else '')

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()

# ============================================================== STEP loops ===
if args.step in ['loops', 'all']:
    R = pr.regions(Ldir, lon, lat, mask == 1)
    inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
    s_lj = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1' / 'pc_lj.p', 'rb'))
    lon_lj = float(np.mean(s_lj.x.values.astype(float)))
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()
    fns = sorted(red_dir.glob(pat))
    print('STEP loops: %d reduced releases (%s), inside pc_lj %d cells, line at lon %.5f'
          % (len(fns), pat, inside.sum(), lon_lj), flush=True)

    def cs_at_line(CS, Jc, Ic, k, n):
        """cs where the hourly step k -> k+1 crosses the line, linear in longitude."""
        x0 = lon[Jc[k, n], Ic[k, n]]; x1 = lon[Jc[k + 1, n], Ic[k + 1, n]]
        with np.errstate(invalid='ignore', divide='ignore'):
            f = np.clip((x0 - lon_lj) / np.where(x0 != x1, x0 - x1, np.nan), 0, 1)
        f = np.where(np.isfinite(f), f, 0.5)
        return CS[k, n] + f * (CS[k + 1, n] - CS[k, n])

    for fn in fns:
        fo = loop_dir / fn.name
        if fo.exists():
            continue
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = meta['nf']
        J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        ins = ok & inside[Jc, Ic]
        out = ok & ~inside[Jc, Ic]
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        step_in = out[:-1] & ins[1:]                      # (nf-1, NP): outside at k, inside at k+1
        step_out = ins[:-1] & out[1:]
        k_max = int(round(args.days_in * 24)) - 1          # entry frame k+1 within days_in
        ki, ni = np.where(step_in[:k_max + 1])
        # next exit after each entry: first k' >= k+1 with step_out[k', n]
        ko = np.full(len(ki), -1)
        for n in np.unique(ni):
            kn = np.where(step_out[:, n])[0]
            sel = np.where(ni == n)[0]
            pos = np.searchsorted(kn, ki[sel] + 1)
            got = pos < len(kn)
            ko[sel[got]] = kn[pos[got]]
        cens = ko < 0
        kx = np.where(cens, 0, ko)
        L = pd.DataFrame(dict(sub_tag=meta['sub_tag'], t0=t0, pidx=ni, cohort=P.cohort.values[ni], w=w[ni],
                              k_in=ki, k_out=ko, censored=cens,
                              tau_h=np.where(cens, np.nan, ko - ki).astype(float),
                              cs_in=cs_at_line(CS, Jc, Ic, ki, ni),
                              cs_out=np.where(cens, np.nan, cs_at_line(CS, Jc, Ic, kx, ni))))
        for tag, kk in [('in0', ki), ('in1', ki + 1), ('out0', kx), ('out1', kx + 1)]:
            L['J_' + tag] = Jc[kk, ni].astype(np.int16)
            L['I_' + tag] = Ic[kk, ni].astype(np.int16)
            L['CS_' + tag] = CS[kk, ni].astype(np.float32)
        pickle.dump(dict(t0=t0, nf=nf, n_particles=len(P), loops=L), open(fo, 'wb'))
        print('  %-14s loops %5d (particles %4d), censored %4.1f%%, tau median %5.1f h'
              % (meta['sub_tag'], len(L), len(np.unique(ni)), 100 * cens.mean(), np.nanmedian(L.tau_h)), flush=True)

# ================================================================= STEP do ===
fn_do = out_dir / ('loops_do_%s.p' % YM)
if args.step in ['do', 'all']:
    import cs_depth
    fls = sorted(loop_dir.glob(pat))
    LL = pd.concat([pickle.load(open(f, 'rb'))['loops'] for f in fls], ignore_index=True)
    print('STEP do: %d releases, %d loops' % (len(fls), len(LL)), flush=True)
    bx = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'box' / (args.box + '.nc'))
    bj0 = int(np.argmin(np.abs(lat[:, 0] - float(bx.lat_rho[0, 0]))))
    bi0 = int(np.argmin(np.abs(lon[0, :] - float(bx.lon_rho[0, 0]))))
    NJ, NI = bx.sizes['eta_rho'], bx.sizes['xi_rho']
    assert np.allclose(lon[bj0:bj0 + NJ, bi0:bi0 + NI], bx.lon_rho.values)
    V = cs_depth.sigma_info(bx)
    BH = bx.h.values
    bt = pd.DatetimeIndex(bx.ocean_time.values)

    # one request per (loop, frame); exit frames only for loops that exit
    req = []
    for tag, koff in [('in0', 0), ('in1', 1), ('out0', 0), ('out1', 1)]:
        kk = LL.k_in if tag.startswith('in') else LL.k_out
        use = np.ones(len(LL), bool) if tag.startswith('in') else ~LL.censored.values
        req.append(pd.DataFrame(dict(row=np.where(use)[0], tag=tag,
                                     t=(LL.t0 + pd.to_timedelta(kk + koff, unit='h'))[use].values,
                                     jb=LL['J_' + tag].values[use].astype(int) - bj0,
                                     ib=LL['I_' + tag].values[use].astype(int) - bi0,
                                     cs=LL['CS_' + tag].values[use])))
    Q = pd.concat(req, ignore_index=True)
    Q['it'] = bt.get_indexer(pd.DatetimeIndex(Q.t))
    inbox = (Q.jb >= 0) & (Q.jb < NJ) & (Q.ib >= 0) & (Q.ib < NI) & (Q.it >= 0) & np.isfinite(Q.cs)
    print('  %d frame samples, %.3f%% outside the box (-> NaN)' % (len(Q), 100 * (1 - inbox.mean())), flush=True)
    Q['DO'] = np.nan
    Q['F_oxy'] = np.nan
    Qi = Q[inbox]
    its = np.unique(Qi.it.values)
    for b in range(0, len(its), 500):
        blk = its[b:b + 500]
        OX = bx.oxygen.isel(ocean_time=blk).values * 32 / 1000        # (nb, N, NJ, NI) mg/L
        pos = {it: n for n, it in enumerate(blk)}
        for it, s in Qi[Qi.it.isin(blk)].groupby('it'):
            o3 = OX[pos[it]]
            j, i = s.jb.values, s.ib.values
            Q.loc[s.index, 'DO'] = cs_depth.at_cs(o3, s.cs.values, j, i, BH, V)
            m1 = (s.tag == 'in1').values                               # oxycline of the first-inside column
            if m1.any():
                F = cs_depth.level_fraction(BH[j[m1], i[m1]], V)       # (N, n), bed -> surface
                col = o3[:, j[m1], i[m1]]
                k = np.argmax(np.diff(col, axis=0) / np.diff(F, axis=0), axis=0)
                n = np.arange(m1.sum())
                Q.loc[s.index[m1], 'F_oxy'] = 0.5 * (F[k, n] + F[k + 1, n])
        print('  box hours %d / %d' % (min(b + 500, len(its)), len(its)), flush=True)
    bx.close()

    pv = Q.pivot_table(index='row', columns='tag', values='DO', aggfunc='first')
    LL['DO_in'] = 0.5 * (pv['in0'] + pv['in1']).reindex(range(len(LL))).values
    LL['DO_out'] = 0.5 * (pv['out0'] + pv['out1']).reindex(range(len(LL))).values
    LL['F_oxy_in'] = Q[Q.tag == 'in1'].set_index('row').F_oxy.reindex(range(len(LL))).values
    LL['lay_bot'] = LL.cs_in <= -2 / 3
    LL['lay_subox'] = LL.CS_in1 < LL.F_oxy_in
    LL = LL.drop(columns=[c for c in LL if c[:2] in ['J_', 'I_']])
    pickle.dump(LL, open(fn_do, 'wb'))
    print('  saved %s; DO_in finite %.2f%%, DO_out finite (exits) %.2f%%; entries bottom third %.1f%%, below oxycline %.1f%%'
          % (fn_do.name, 100 * LL.DO_in.notna().mean(), 100 * LL.DO_out[~LL.censored].notna().mean(),
             100 * LL.lay_bot.mean(), 100 * LL.lay_subox.mean()), flush=True)
