"""
Light fix for the OUTFLOW half of 20261202_pc_lj_do_anom_ts.py: DO at the
first exit from pc_lj sampled from the hourly pc_cove_o2 box (his snapshots,
2024-2025, cove columns i 37-68) with cs_depth.at_cs (linear in z at the
tracker's depth fraction), instead of the DO-path files, which used the wrong
rule (s_rho = cs; see cs_depth.py). No history-file walk.

STEP 1  exits (needs the pcsrc reduced files -> apogee): per 2024 release, the
        cove-cohort particles that start inside pc_lj (cove cells, i <= 60),
        any depth; first exit within -days_out (inside at k, valid + outside
        at k+1). Keeps t0, k, J/I/CS at k and k+1, cs0, w (release_tide_vol).
        -> exits.p (small; copy it to the Mac). Skipped if exits.p exists
        (-redo_exits to rebuild).
STEP 2  DO (needs exits.p + the pc_cove_o2 box + the pc_lj extraction -> Mac
        or apogee): DO at exit = mean of the box DO at the two frames; NaN when
        a frame is outside the box (first-outside cell i > 68). Exit third
        from the mean cs. anom_out = w-mean of (DO at exit - flux-weighted
        OUTflowing DO at pc_lj in the exit third over [t0, t0 + days_out]),
        for starters in the bottom third (cs0 <= -2/3), as before.
        Writes the outflow columns of do_anom_ts.csv (old DO-path values kept
        as *_dopath), so `20261202_pc_lj_do_anom_ts.py -plot_only True` replots.

Output: LO_output/DM_outs/20261202_pc_lj_do_anom_ts/<gtx>/exits.p, do_anom_ts.csv

On apogee:
  nohup python 20261202_pc_lj_out_do_box.py -step exits > pc_lj_out_exits.log 2>&1 &
On the Mac (after copying exits.p into the output folder):
  run 20261202_pc_lj_out_do_box.py -step do
  run 20261202_pc_lj_do_anom_ts.py -plot_only True
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

import cs_depth

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-year', type=int, default=2024)
p.add_argument('-days_out', type=float, default=14.0)
p.add_argument('-step', default='both', choices=['exits', 'do', 'both'])
p.add_argument('-redo_exits', action='store_true')
p.add_argument('-box', default='pc_cove_o2_2024.01.01_2025.12.31')
args = p.parse_args()

I_LJ = 60
THIRDS = [('bot', slice(0, 10)), ('mid', slice(10, 20)), ('surf', slice(20, 30))]
FIRST_F = {'winter': 'F_2024.01.21', 'low DO': 'F_2024.08.30'}

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_do_anom_ts' / args.gtx
Lfun.make_dir(out_dir)
fn_ex = out_dir / 'exits.p'

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()

# ================================================================ STEP 1 ===
if args.step in ['exits', 'both'] and (args.redo_exits or not fn_ex.exists()):
    import pcsrc_regions as pr
    R = pr.regions(Ldir, lon, lat, mask == 1)
    inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()
    red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
    fns = sorted(red_dir.glob('*_%d.*.p' % args.year))
    print('STEP 1: %d reduced releases' % len(fns), flush=True)
    EX = {}
    for fn in fns:
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = min(meta['nf'], int(round(args.days_out * 24)) + 1)
        J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
        ok = J >= 0
        ins = ok & inside[np.where(ok, J, 0), np.where(ok, I, 0)]
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        m = np.where((P.cohort.values == 'cove') & ins[0])[0]
        step_out = ins[:-1, m] & ok[1:, m] & ~ins[1:, m]
        has = step_out.any(axis=0)
        k = np.argmax(step_out, axis=0)
        mm, kk = m[has], k[has]
        EX[fn.stem] = dict(t0=t0, n_start=len(m), n_start_bot=int((CS[0, m] <= -2 / 3).sum()),
                           cs0=CS[0, mm].astype(np.float32), w=w[mm], k=kk.astype(np.int16),
                           J=np.stack([J[kk, mm], J[kk + 1, mm]]).astype(np.int16),
                           I=np.stack([I[kk, mm], I[kk + 1, mm]]).astype(np.int16),
                           CS=np.stack([CS[kk, mm], CS[kk + 1, mm]]).astype(np.float32))
        print('  %-14s start inside %4d, first exit %4d' % (fn.stem, len(m), len(mm)), flush=True)
    pickle.dump(EX, open(fn_ex, 'wb'))
    print('STEP 1: saved', fn_ex, flush=True)

if args.step == 'exits':
    raise SystemExit

# ================================================================ STEP 2 ===
EX = pickle.load(open(fn_ex, 'rb'))
bx = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'box' / (args.box + '.nc'))
bj0 = int(np.argmin(np.abs(lat[:, 0] - float(bx.lat_rho[0, 0]))))
bi0 = int(np.argmin(np.abs(lon[0, :] - float(bx.lon_rho[0, 0]))))
NJ, NI = bx.sizes['eta_rho'], bx.sizes['xi_rho']
assert np.allclose(lon[bj0:bj0 + NJ, bi0:bi0 + NI], bx.lon_rho.values)
V = cs_depth.sigma_info(bx)
BH = bx.h.values
bt = pd.DatetimeIndex(bx.ocean_time.values)
print('STEP 2: box i %d-%d, j %d-%d, %s to %s' % (bi0, bi0 + NI - 1, bj0, bj0 + NJ - 1, bt[0], bt[-1]))

xs = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                     / 'extractions_avg_2024.01.01_2025.12.31' / 'pc_lj.nc')
xt = pd.DatetimeIndex(xs.time.values)
XQ = xs.q.values
XO = xs.oxygen.values * 32 / 1000
xs.close()

# every (hour, box j, box i, cs) request, then one box read per block of hours
req = []
for kind, src in [('out', EX)]:
  for st, e in src.items():
    for f in [0, 1]:
        t = e['t0'] + pd.to_timedelta(e['k'].astype(int) + f, unit='h')
        req.append(pd.DataFrame(dict(kind=kind, st=st, f=f, q=np.arange(len(e['k'])), t=t,
                                     jb=e['J'][f].astype(int) - bj0, ib=e['I'][f].astype(int) - bi0,
                                     cs=e['CS'][f])))
Q = pd.concat(req, ignore_index=True)
inbox = (Q.jb >= 0) & (Q.jb < NJ) & (Q.ib >= 0) & (Q.ib < NI) & Q.t.isin(bt) & np.isfinite(Q.cs)
print('  %d frame samples, %.2f%% outside the box (-> NaN)' % (len(Q), 100 * (1 - inbox.mean())))
Q['DO'] = np.nan
Qi = Q[inbox].copy()
Qi['it'] = bt.get_indexer(Qi.t)
its = np.unique(Qi.it.values)
for b in range(0, len(its), 500):
    blk = its[b:b + 500]
    OX = bx.oxygen.isel(ocean_time=blk).values * 32 / 1000            # (nb, N, NJ, NI)
    pos = {it: n for n, it in enumerate(blk)}
    sub = Qi[Qi.it.isin(blk)]
    for it, s in sub.groupby('it'):
        Q.loc[s.index, 'DO'] = cs_depth.at_cs(OX[pos[it]], s.cs.values, s.jb.values, s.ib.values, BH, V)
    print('  box hours %d / %d' % (min(b + 500, len(its)), len(its)), flush=True)
bx.close()

rows = []
for st, e in EX.items():
    q = Q[(Q.kind == 'out') & (Q.st == st)]
    d0 = q[q.f == 0].sort_values('q').DO.values
    d1 = q[q.f == 1].sort_values('q').DO.values
    DOe = 0.5 * (d0 + d1)
    CSx = 0.5 * (e['CS'][0] + e['CS'][1])
    xlay = np.where(CSx <= -2 / 3, 'bot', np.where(CSx >= -1 / 3, 'surf', 'mid'))
    it = (xt >= e['t0']) & (xt <= e['t0'] + pd.Timedelta(days=args.days_out))
    qo = np.where(XQ[it] > 0, XQ[it], 0.0)
    ref = {lay: float((qo[:, ks] * XO[it][:, ks]).sum() / qo[:, ks].sum()) for lay, ks in THIRDS}
    sel = (e['cs0'] <= -2 / 3) & np.isfinite(DOe) & np.isfinite(CSx)
    r = dict(sub_tag=st, n_out_start=e['n_start_bot'], n_out=int(sel.sum()),
             **{'out_ref_' + lay: ref[lay] for lay, _ in THIRDS})
    if sel.any():
        ww = e['w'][sel]
        r['DO_out'] = np.average(DOe[sel], weights=ww)
        r['anom_out'] = np.average(DOe[sel] - np.array([ref[x] for x in xlay[sel]]), weights=ww)
        r['exit_bot_frac'] = ww[xlay[sel] == 'bot'].sum() / ww.sum()
    rows.append(r)
O = pd.DataFrame(rows)

fn_csv = out_dir / 'do_anom_ts.csv'
TS = pd.read_csv(fn_csv); TS['t0'] = pd.to_datetime(TS.t0, format='mixed')
OUTC = ['n_out_start', 'n_out', 'out_ref_bot', 'out_ref_mid', 'out_ref_surf', 'DO_out', 'anom_out', 'exit_bot_frac']
if 'anom_out_dopath' not in TS:
    for c in OUTC:
        if c in TS:
            TS[c + '_dopath'] = TS[c]
TS = TS.drop(columns=[c for c in OUTC if c in TS]).merge(O, on='sub_tag', how='left')
TS.to_csv(fn_csv, index=False, float_format='%.5g')
print('STEP 2: outflow columns rewritten in', fn_csv)
for se, st in FIRST_F.items():
    r = TS[TS.sub_tag == st]
    if len(r):
        r = r.iloc[0]
        print('check %-7s %s: outflow %+.2f (DO-path %+.2f); residence_map gave %s; n %d of %d'
              % (se, st, r.anom_out, r.anom_out_dopath, {'winter': '-0.30', 'low DO': '-0.88'}[se],
                 r.n_out, r.n_out_start))
print('all releases: outflow mean %+.2f (DO-path %+.2f)' % (TS.anom_out.mean(), TS.anom_out_dopath.mean()))
