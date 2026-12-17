"""
Time series over every 2024 pcsrc release of the BOTTOM-THIRD DO anomaly of
the water flowing IN through Lovejoy (pc_lj) and of the water flowing OUT,
using the same definitions as the most recent particle figures:

INFLOW  (as 20261202_pc_lj_start_heat_anom.py / 20261202_pc_lj_anom_maps.py,
        from 20261201_pc_lj_layer_source.py + 20261201_pc_lj_origin_do.py
        -exclude 'outer cove')
        crossers = upper-SP particles (outer-cove starters left out) whose first
        outside -> inside step across pc_lj within -days_in (7 d) is in the
        bottom third at the line (cs_x <= -2/3, cs interpolated by lon).
        DO0 = DO at the release hour at the start cell, interpolated in z to z0.
        available water = every upper-SP cell, all levels, weighted by dz * A,
        from the history file at the release hour.
          anom_in_tot = mean DO0 - mean DO of the available water
          anom_in_loc = mean (DO0 - E[DO | z0]), E from the available water
                        in 2 m depth bins
        (crossing-volume-weighted means, w = release_tide_vol)
OUTFLOW (as 20261202_pc_lj_residence_map.py -metric anom_out)
        particles = cove cohort starting inside pc_lj (cove cells, i <= 60) in
        the bottom third (cs0 <= -2/3). First exit within -days_out (14 d):
        DO at exit = mean of the DO-path value at the last frame inside and the
        first frame outside (20261013_pcsrc_do_path.py); exit third from the
        mean cs of those frames.
          anom_out = mean (DO at exit - mean OUTflowing DO at pc_lj in the exit
                     third), the reference = flux-weighted DO over the cells
                     flowing out (q > 0) of the hourly extractions_avg pc_lj
                     section in that third of the 30 s-levels, over
                     [t0, t0 + days_out]
        (w-weighted over particles with a first exit and DO)

Resumable: each release is appended to do_anom_ts_partial.csv and skipped on a
rerun; the final table is do_anom_ts.csv. -plot_only replots from the CSV (Mac).
Prints the first-flood fortnight releases for a check against the earlier
numbers (inflow tot +0.05 / -1.40, outflow -0.30 / -0.88: winter / low DO).

Output: LO_output/DM_outs/20261202_pc_lj_do_anom_ts/<gtx>/
        do_anom_ts.csv, do_anom_ts.png

On apogee (reduced files, DO-path files, history files):
  nohup python 20261202_pc_lj_do_anom_ts.py > pc_lj_do_anom_ts.log 2>&1 &
On the Mac (after copying do_anom_ts.csv into the output folder):
  run 20261202_pc_lj_do_anom_ts.py -plot_only True
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lo_tools import Lfun, zrfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-ro', type=int, default=2, help='roms_out number for the history files')
p.add_argument('-year', type=int, default=2024)
p.add_argument('-days_in', type=float, default=7.0, help='inflow: crossings within this lag [d]')
p.add_argument('-days_out', type=float, default=14.0, help='outflow: first exits within this time [d]')
p.add_argument('-plot_only', type=Lfun.boolean_string, default=False)
args = p.parse_args()

I_LJ = 60
FORTNIGHTS = {'winter': ('2024-01-21 01:00', '2024-02-04 06:00'),
              'low DO': ('2024-08-28 17:00', '2024-09-12 06:00')}
FIRST_F = {'winter': 'F_2024.01.21', 'low DO': 'F_2024.08.30'}
THIRDS = [('bot', slice(0, 10)), ('mid', slice(10, 20)), ('surf', slice(20, 30))]

gridname, tag, ex_name = args.gtx.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_do_anom_ts' / args.gtx
Lfun.make_dir(out_dir)
fn_csv = out_dir / 'do_anom_ts.csv'
fn_part = out_dir / 'do_anom_ts_partial.csv'

if not args.plot_only:
    import pcsrc_regions as pr
    Ldir['roms_out'] = Ldir['roms_out' + str(args.ro)] if args.ro > 0 else Ldir['roms_out']
    red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
    dop_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_do_path' / args.gtx

    # -------------------------------------------------------- STEP 1: grid ---
    g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
    lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
    A = 1 / (g.pm.values * g.pn.values)
    mask = g.mask_rho.values
    g.close()
    R = pr.regions(Ldir, lon, lat, mask == 1)
    inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
    avail = R['spu']                                     # outer cove excluded
    s_lj = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1' / 'pc_lj.p', 'rb'))
    lon_lj = float(np.mean(s_lj.x.values.astype(float)))
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()

    # pc_lj hourly section (q > 0 = out of the cove), oxygen in mg/L
    xs = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                         / 'extractions_avg_2024.01.01_2025.12.31' / 'pc_lj.nc')
    xt = pd.DatetimeIndex(xs.time.values)
    XQ = xs.q.values
    XO = xs.oxygen.values * 32 / 1000
    xs.close()
    print('STEP 1: inside pc_lj %d cells, upper SP %d cells, pc_lj extraction %d hours'
          % (inside.sum(), avail.sum(), len(xt)))

    done = set(pd.read_csv(fn_part).sub_tag) if fn_part.exists() else set()
    fns = sorted(red_dir.glob('*_%d.*.p' % args.year))
    print('STEP 2: %d reduced releases, %d already done' % (len(fns), len(done)))

    for fn in fns:
        if fn.stem in done:
            continue
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        coh = P.cohort.values
        row = dict(sub_tag=fn.stem, t0=t0)

        # ---------------- available water + DO0 from the history file at t0 ---
        fn_his = Lfun.get_fn_list('hourly', Ldir, t0.strftime(Lfun.ds_fmt), t0.strftime(Lfun.ds_fmt))[t0.hour]
        G, S, T = zrfun.get_basic_info(fn_his)
        assert abs((pd.Timestamp(T['dt']) - t0) / pd.Timedelta(minutes=1)) <= 1, (fn_his, T['dt'], t0)
        ds = xr.open_dataset(fn_his)
        zeta = ds.zeta.values[0]
        ox = ds.oxygen.values[0] * 32 / 1000
        ds.close()
        z_rho, z_w = zrfun.get_z(h, zeta, S)
        dz = np.diff(z_w, axis=0)
        av_do = ox[:, avail].ravel()
        av_w = (dz[:, avail] * A[avail][None]).ravel()
        av_d = -z_rho[:, avail].ravel()
        av_mean = (av_w * av_do).sum() / av_w.sum()
        DB = np.arange(0, 102, 2.0)
        num = np.histogram(av_d, DB, weights=av_w * av_do)[0]
        den = np.histogram(av_d, DB, weights=av_w)[0]
        gd = den > 0
        Ez_c, Ez_v = (0.5 * (DB[1:] + DB[:-1]))[gd], num[gd] / den[gd]
        row['av_mean'] = av_mean

        # ---------------- INFLOW: bottom-third crossers within days_in ---
        nf = min(meta['nf'], int(round(args.days_in * 24)) + 1)
        J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        ins = ok & inside[Jc, Ic]
        out = ok & ~inside[Jc, Ic]
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        step_in = out[:-1] & ins[1:]
        has = out[0] & (coh == 'spu') & step_in.any(axis=0)
        k = np.argmax(step_in, axis=0)
        n = np.where(has)[0]
        kk = k[n]
        x0 = lon[Jc[kk, n], Ic[kk, n]]; x1 = lon[Jc[kk + 1, n], Ic[kk + 1, n]]
        f = np.clip((x0 - lon_lj) / np.where(x0 != x1, x0 - x1, np.nan), 0, 1)
        f = np.where(np.isfinite(f), f, 0.5)
        cs_x = CS[kk, n] + f * (CS[kk + 1, n] - CS[kk, n])
        n = n[cs_x <= -2 / 3]
        row['n_in'] = len(n)
        row['V_in'] = w[n].sum()
        if len(n):
            j0, i0 = P.j0.values[n], P.i0.values[n]
            zp = P.z0.values[n]                              # z (negative down)
            DO0 = np.array([np.interp(zz, z_rho[:, j, i], ox[:, j, i]) for j, i, zz in zip(j0, i0, zp)])
            Ez = np.interp(-zp, Ez_c, Ez_v)
            ww = w[n]
            row['DO_in'] = np.average(DO0, weights=ww)
            row['anom_in_tot'] = row['DO_in'] - av_mean
            row['anom_in_loc'] = np.average(DO0 - Ez, weights=ww)

        # ---------------- OUTFLOW: first exit of bottom-third starters ---
        fn_do = dop_dir / (fn.stem + '_DO.p')
        if fn_do.exists():
            DOp = pickle.load(open(fn_do, 'rb'))['DO'].astype(np.float32)
            nf = min(meta['nf'], int(round(args.days_out * 24)) + 1, DOp.shape[0])
            J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
            ok = J >= 0
            ins = ok & inside[np.where(ok, J, 0), np.where(ok, I, 0)]
            CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
            m = np.where((coh == 'cove') & ins[0] & (CS[0] <= -2 / 3))[0]
            step_out = ins[:-1] & ok[1:] & ~ins[1:]          # inside at k, valid + outside at k+1
            has = step_out[:, m].any(axis=0)
            m = m[has]
            ke = np.argmax(step_out[:, m], axis=0)
            DOe = 0.5 * (DOp[ke, m] + DOp[ke + 1, m])
            CSx = 0.5 * (CS[ke, m] + CS[ke + 1, m])
            xlay = np.where(CSx <= -2 / 3, 'bot', np.where(CSx >= -1 / 3, 'surf', 'mid'))
            it = (xt >= t0) & (xt <= t0 + pd.Timedelta(days=args.days_out))
            qo = np.where(XQ[it] > 0, XQ[it], 0.0)
            ref = {lay: float((qo[:, ks] * XO[it][:, ks]).sum() / qo[:, ks].sum()) for lay, ks in THIRDS}
            good = np.isfinite(DOe) & np.isfinite(CSx)
            row['n_out_start'] = int(((coh == 'cove') & ins[0] & (CS[0] <= -2 / 3)).sum())
            row['n_out'] = int(good.sum())
            for lay, _ in THIRDS:
                row['out_ref_' + lay] = ref[lay]
            if good.any():
                ww = w[m][good]
                row['DO_out'] = np.average(DOe[good], weights=ww)
                row['anom_out'] = np.average(DOe[good] - np.array([ref[x] for x in xlay[good]]), weights=ww)
                row['exit_bot_frac'] = ww[xlay[good] == 'bot'].sum() / ww.sum()
        else:
            print('  no DO-path file for %s: outflow skipped' % fn.stem)

        pd.DataFrame([row]).to_csv(fn_part, mode='a', header=not fn_part.exists(), index=False,
                                   float_format='%.5g')
        print('  %-14s t0 %s  in n %4d anom tot %+.2f loc %+.2f | out n %4d anom %+.2f'
              % (fn.stem, t0.strftime('%m-%d %H:%M'), row['n_in'], row.get('anom_in_tot', np.nan),
                 row.get('anom_in_loc', np.nan), row.get('n_out', 0), row.get('anom_out', np.nan)), flush=True)

    TS = pd.read_csv(fn_part).drop_duplicates('sub_tag', keep='last'); TS['t0'] = pd.to_datetime(TS.t0, format='mixed')
    TS = TS.sort_values('t0').reset_index(drop=True)
    TS.to_csv(fn_csv, index=False, float_format='%.5g')
    print('STEP 2: saved', fn_csv)

# ================================================================ STEP 3 ===
TS = pd.read_csv(fn_csv); TS['t0'] = pd.to_datetime(TS.t0, format='mixed')
for se, st in FIRST_F.items():
    r = TS[TS.sub_tag == st]
    if len(r):
        r = r.iloc[0]
        print('check %-7s %s: inflow tot %+.2f loc %+.2f | outflow %+.2f'
              % (se, st, r.anom_in_tot, r.anom_in_loc, r.anom_out))
for se, (a, b) in FORTNIGHTS.items():
    t = TS[(TS.t0 >= a) & (TS.t0 <= b)]
    print('fortnight %-7s (%d releases): inflow tot %+.2f loc %+.2f | outflow %+.2f'
          % (se, len(t), t.anom_in_tot.mean(), t.anom_in_loc.mean(), t.anom_out.mean()))
print('all %d releases: inflow tot %+.2f loc %+.2f | outflow %+.2f'
      % (len(TS), TS.anom_in_tot.mean(), TS.anom_in_loc.mean(), TS.anom_out.mean()))

INK, C_IN, C_LOC, C_OUT = '#222222', '#2a78d6', '#8fb8e8', '#e8000d'
fig, axs = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
panels = [(axs[0], [('anom_in_tot', C_IN, 'DO at origin - upper-SP mean DO at release', 2.0)],
           'INFLOW, bottom third at pc_lj\n(origin DO anomaly) [mg/L]'),
          (axs[1], [('anom_out', C_OUT, 'DO at first exit - outflowing DO in exit third', 2.0)],
           'OUTFLOW, bottom-third starters\n(exit DO anomaly) [mg/L]')]
for ax, series, ylab in panels:
    for se, (a, b) in FORTNIGHTS.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color='0.85', zorder=0)
    ax.axhline(0, color=INK, lw=0.8)
    for col, c, lab, lw in series:
        for ef, mk in [('E', 'o'), ('F', 's')]:
            t = TS[TS.sub_tag.str.startswith(ef)]
            ax.plot(t.t0, t[col], marker=mk, ms=4, lw=0, color=c,
                    label='%s, %s releases' % (lab, 'ebb' if ef == 'E' else 'flood'),
                    mfc=c if ef == 'F' else 'none')
        ax.plot(TS.t0, TS[col], '-', color=c, lw=lw * 0.5, alpha=0.7)
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
axs[0].text(mdates.date2num(pd.Timestamp(FORTNIGHTS['winter'][0])), 1, ' winter', transform=axs[0].get_xaxis_transform(),
            va='top', fontsize=8, color='0.35')
axs[0].text(mdates.date2num(pd.Timestamp(FORTNIGHTS['low DO'][0])), 1, ' low DO', transform=axs[0].get_xaxis_transform(),
            va='top', fontsize=8, color='0.35')
axs[1].set_xlabel('release time (%d)' % args.year)
fig.suptitle('%s: bottom-third DO anomaly at Lovejoy (pc_lj) per pcsrc release\n'
             'inflow = crossers within %g d (outer cove excluded); outflow = first exit within %g d'
             % (args.gtx, args.days_in, args.days_out), fontsize=11)
fig.tight_layout()
fig.savefig(out_dir / 'do_anom_ts.png', dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('STEP 3: saved', out_dir / 'do_anom_ts.png')
