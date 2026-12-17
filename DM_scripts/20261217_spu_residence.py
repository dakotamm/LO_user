"""
Residence time of UPPER SARATOGA PASSAGE water (the pcsrc 'spu' cohort =
sp_head polygon minus Penn Cove, seeded DZ 4 m / stride 2 in every pcsrc
release), set beside the pc_lj bottom-water residence time.

-step reduce (apogee: needs the 2024 pcsrc reduced files)
  per release, spu starters, release-tide volume (pcsrc_regions.release_tide_vol):
    never_<all|bot>  hourly fraction of starting volume not yet out of spu (first exit)
    still_<all|bot>  hourly fraction inside spu at hour t (re-entry counts)
    res_<all|bot>    volume-weighted mean time to FIRST exit, censored at -days
                     (exit between frames k and k+1 -> k + 0.5 h, as in exits.p)
    cens_<all|bot>   volume share still never-left at -days
    efold_<all|bot>  e-folding time of the never-left curve from a log-linear fit over
                     days 2 to -days (extrapolates past the 14-d window)
    to_<cove|skb|south|lost>  share of starting volume whose first exit goes there
                     by -days (lost = particle off the grid)
  bot = start in the bottom third (cs0 <= -2/3), same rule as pc_lj.
  -> DM_outs/20261217_spu_residence/spu_residence_<gtx>_<year>.p
     (checkpoints to ..._partial.p after every release, resumes from it)
-step plot (Mac, after copying that .p over)
  a  median never-left curves (IQR band): spu all, spu bottom third, pc_lj bottom
     third (pc_lj from exits.p, same construction as 20261217_pc_lj_retention_wind.py)
  b  residence time series: spu all, spu bottom, pc_lj bottom
  c  where upper Saratoga water goes on its first exit (stacked)
  -> spu_residence_<gtx>_<year>.png, spu_residence_<gtx>_<year>.csv

apogee:
  nohup python 20261217_spu_residence.py -step reduce > spu_residence.log 2>&1 &
Mac:
  python 20261217_spu_residence.py -step plot
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-year', default='2024')
p.add_argument('-days', type=float, default=14.0, help='window / censoring time [d]')
p.add_argument('-step', default='plot', choices=['reduce', 'plot', 'both'])
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_spu_residence'
Lfun.make_dir(out_dir)
out_fn = out_dir / ('spu_residence_%s_%s.p' % (args.gtx, args.year))
part_fn = out_dir / ('spu_residence_%s_%s_partial.p' % (args.gtx, args.year))
NH = int(round(args.days * 24))
DEST = ['cove', 'skb', 'south', 'lost']


# -------------------------------------------------------------- reduce ---
def reduce():
    red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
    g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
    lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
    A = 1 / (g.pm.values * g.pn.values)
    mask = g.mask_rho.values
    g.close()
    R = pr.regions(Ldir, lon, lat, mask == 1)
    inside, REGID = R['spu'], R['REGID']
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()

    fns = sorted(red_dir.glob('[EF]_%s.*.p' % args.year))
    OUT = pickle.load(open(part_fn, 'rb')) if part_fn.exists() else {}
    print('%d reduced files; %d already done' % (len(fns), len(OUT)), flush=True)
    for fn in fns:
        if fn.stem in OUT:
            continue
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = min(meta['nf'], NH + 1)
        m = np.where((P.cohort.values == 'spu'))[0]
        J = H['J'][:nf, m].astype(int); I = H['I'][:nf, m].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        ins = ok & inside[Jc, Ic]
        reg = np.where(ok, REGID[Jc, Ic], -9)               # -9 = off the grid
        CS0 = np.where(H['CS'][0, m] == -32768, np.nan, H['CS'][0, m] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)[m]
        keep = ins[0]                                        # start cell is spu by design; guard anyway
        never_in = np.logical_and.accumulate(ins, axis=0)
        left = ~never_in[-1]
        kout = np.where(left, np.argmin(never_in, axis=0), nf)   # first frame outside
        t_exit = np.where(left, kout - 0.5, NH)                  # hours, censored at NH
        dest = np.full(len(m), 'none', dtype=object)
        rk = reg[np.minimum(kout, nf - 1), np.arange(len(m))]
        for code, name in [(0, 'cove'), (2, 'skb'), (3, 'south'), (-9, 'lost')]:
            dest[left & (rk == code)] = name
        rec = dict(t0=t0, nf=nf, n_start=int(keep.sum()))
        for lk, sel in [('all', keep), ('bot', keep & (CS0 <= -2 / 3))]:
            ww = w[sel]
            rec['never_' + lk] = (never_in[:, sel] @ ww / ww.sum()).astype(np.float32)
            rec['still_' + lk] = (ins[:, sel] @ ww / ww.sum()).astype(np.float32)
            rec['res_' + lk] = float(np.sum(ww * t_exit[sel]) / ww.sum() / 24)
            rec['cens_' + lk] = float(ww[~left[sel]].sum() / ww.sum())
            c = rec['never_' + lk].astype(float)
            tt = np.arange(nf) / 24
            fit = (tt >= 2) & (c > 0)
            sl = np.polyfit(tt[fit], np.log(c[fit]), 1)[0] if fit.sum() > 24 else np.nan
            rec['efold_' + lk] = float(-1 / sl) if sl < 0 else np.inf
            for dn in DEST:
                rec['to_%s_%s' % (dn, lk)] = float(ww[dest[sel] == dn].sum() / ww.sum())
        OUT[fn.stem] = rec
        pickle.dump(OUT, open(part_fn, 'wb'))
        print('  %-13s n %4d  res all/bot %.2f/%.2f d  cens %.2f/%.2f  efold %.1f/%.1f d  to cove %.2f'
              % (fn.stem, rec['n_start'], rec['res_all'], rec['res_bot'], rec['cens_all'],
                 rec['cens_bot'], rec['efold_all'], rec['efold_bot'], rec['to_cove_all']), flush=True)
    pickle.dump(OUT, open(out_fn, 'wb'))
    part_fn.unlink(missing_ok=True)
    print('saved %s (%d releases)' % (out_fn, len(OUT)), flush=True)


# ---------------------------------------------------------------- plot ---
def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import matplotlib.patheffects as pe

    OUT = pickle.load(open(out_fn, 'rb'))
    tags = sorted(OUT, key=lambda k: OUT[k]['t0'])
    cols = [c for c in OUT[tags[0]] if c.startswith(('res_', 'cens_', 'efold_', 'to_'))]
    S = pd.DataFrame([dict(sub_tag=t, t0=OUT[t]['t0'], n_start=OUT[t]['n_start'],
                           **{c: OUT[t][c] for c in cols}) for t in tags])

    # pc_lj bottom third: residence + never-left curves from exits.p
    EX = pickle.load(open(Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_do_anom_ts' / args.gtx / 'exits.p', 'rb'))
    th = np.arange(NH + 1)
    lj_rows, lj_cur = [], []
    for tag, e in EX.items():
        if pd.Timestamp(e['t0']).year != int(args.year):
            continue
        b = e['cs0'] <= -2 / 3
        t_h, w = e['k'][b] + 0.5, e['w'][b]
        n_c = e['n_start_bot'] - b.sum()
        wc = w.mean() if len(w) else np.nan
        tot = w.sum() + n_c * wc
        lj_rows.append(dict(sub_tag=tag, lj_res_bot=(np.sum(w * t_h) + n_c * wc * NH) / tot / 24))
        lj_cur.append(1 - np.array([w[t_h <= hh].sum() for hh in th]) / tot)
    S = S.merge(pd.DataFrame(lj_rows, columns=['sub_tag', 'lj_res_bot']), on='sub_tag', how='left')
    S.to_csv(out_dir / ('spu_residence_%s_%s.csv' % (args.gtx, args.year)), index=False, float_format='%.4g')

    _f = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261125_pc_seasonal_fortnights' / 'fortnights.p')
    FORT = list(_f.loc[_f.t0.isin(pd.to_datetime(['2024-01-21 01:00', '2024-08-28 17:00'])),
                       ['t0', 't1']].itertuples(index=False, name=None))

    FS = 13
    GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
    C = {'spu_all': '#2a7f62', 'spu_bot': '#4565e8', 'lj_bot': '#333333'}
    LAB = {'spu_all': 'upper Saratoga, whole column', 'spu_bot': 'upper Saratoga, bottom third',
           'lj_bot': 'Lovejoy (pc_lj), bottom third'}
    CD = {'cove': '#e04256', 'skb': '#e8a33d', 'south': '#7a7a7a', 'lost': '#cfcfcf'}
    LD = {'cove': 'into Penn Cove', 'skb': 'north to Skagit Bay', 'south': 'south (lower Saratoga)',
          'lost': 'off grid'}

    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.3], height_ratios=[1, 1], hspace=0.12, wspace=0.18)
    axc = fig.add_subplot(gs[:, 0])
    axr = fig.add_subplot(gs[0, 1])
    axd = fig.add_subplot(gs[1, 1], sharex=axr)

    # a: curves
    NC = min(len(OUT[t]['never_all']) for t in tags)
    curves = {'spu_all': np.array([OUT[t]['never_all'][:NC] for t in tags]),
              'spu_bot': np.array([OUT[t]['never_bot'][:NC] for t in tags]),
              'lj_bot': np.array(lj_cur)[:, :NC] if lj_cur else None}
    for k, Cn in curves.items():
        if Cn is None:
            continue
        q25, q50, q75 = np.nanpercentile(Cn, [25, 50, 75], axis=0)
        x = np.arange(NC) / 24
        axc.fill_between(x, q25, q75, color=C[k], alpha=0.18, lw=0)
        axc.plot(x, q50, color=C[k], lw=2.4, label=LAB[k])
        below = np.where(q50 <= np.exp(-1))[0]
        print('%-8s median curve: 1/e at %s; never-left at 7/14 d %.2f/%.2f'
              % (k, '%.2f d' % x[below[0]] if len(below) else '> %.0f d' % args.days,
                 q50[min(7 * 24, NC - 1)], q50[NC - 1]))
    axc.axhline(np.exp(-1), color='k', lw=0.7, ls=':')
    axc.text(args.days, np.exp(-1) + 0.01, '1/e', ha='right', va='bottom', fontsize=FS - 3)
    axc.set_xlim(0, args.days)
    axc.set_ylim(0, 1)
    axc.set_xlabel('days since release', fontsize=FS)
    axc.set_ylabel('fraction of starting volume that has not left', fontsize=FS)
    axc.legend(loc='upper right', fontsize=FS - 4, framealpha=0.9)

    # b: residence time series
    for s0, s1 in FORT:
        for ax in (axr, axd):
            ax.axvspan(s0, s1, color='#c4c4c4', lw=0, zorder=-1)
    for k, col in [('spu_all', 'res_all'), ('spu_bot', 'res_bot'), ('lj_bot', 'lj_res_bot')]:
        axr.plot(S.t0, S[col], '-', color=C[k], lw=1.0, alpha=0.8)
        e, f = S[S.sub_tag.str.startswith('E')], S[S.sub_tag.str.startswith('F')]
        axr.plot(e.t0, e[col], 'o', ms=3.5, mfc='none', mec=C[k], mew=1.0)
        axr.plot(f.t0, f[col], 's', ms=3.5, color=C[k])
    axr.axhline(args.days, color='k', lw=0.7, ls=':')
    axr.set_ylim(0, args.days * 1.05)
    axr.set_ylabel('residence time [d]\n(first exit, censored at %.0f d)' % args.days, fontsize=FS)
    plt.setp(axr.get_xticklabels(), visible=False)

    # c: first-exit destination (whole column)
    bottom = np.zeros(len(S))
    for dn in DEST:
        v = S['to_%s_all' % dn].values
        axd.fill_between(S.t0, bottom, bottom + v, step=None, color=CD[dn], lw=0, label=LD[dn])
        bottom += v
    axd.fill_between(S.t0, bottom, 1, facecolor='w', edgecolor='k', lw=0.4, label='not left by %.0f d' % args.days)
    axd.plot(S.t0, bottom, color='k', lw=0.6)
    axd.set_ylim(0, 1)
    axd.set_ylabel('upper Saratoga water:\nfirst exit goes to', fontsize=FS)
    axd.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=FS - 4, framealpha=0.9)
    axd.xaxis.set_major_locator(mdates.MonthLocator())
    axd.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    yr = int(args.year)
    axd.set_xlim(pd.Timestamp('%d-01-01' % yr), pd.Timestamp('%d-01-01' % (yr + 1)))

    for ax, lab in zip([axc, axr, axd], 'abc'):
        ax.grid(**GRID)
        ax.tick_params(labelsize=FS - 2)
        ax.text(0.012, 0.985, lab, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold', va='top',
                path_effects=[pe.withStroke(linewidth=3, foreground='w')])
    fn = out_dir / ('spu_residence_%s_%s.png' % (args.gtx, args.year))
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)
    for c in ['res_all', 'res_bot', 'lj_res_bot', 'cens_all', 'cens_bot', 'efold_all', 'efold_bot',
              'to_cove_all', 'to_skb_all', 'to_south_all', 'to_cove_bot']:
        v = S[c].replace(np.inf, np.nan)
        print('%-12s median %.2f  range %.2f-%.2f' % (c, v.median(), v.min(), v.max()))


if args.step in ('reduce', 'both'):
    reduce()
if args.step in ('plot', 'both'):
    plot()
