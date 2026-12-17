"""
Retention curves inside Lovejoy (pc_lj) for pcsrc releases that start with the
along-cove salinity gradient near zero, split by the wind that follows:
down-cove event / up-cove event / calm. 2024, wb1_t0_xn11abbur00.

Release selection (226 releases, E + F):
  ds/dx at t0 near zero: |ds/dx| <= -dsdx_max (default 0.02 g/kg/km); ds/dx is
      the forcing-stack daily series (pc_ew, 0-10 m), linearly interpolated to t0
  wind over the first -win days after t0 (default 2 d; median residence 1.4 d),
  from the ROMS cove-mean stress (Godin filtered):
      down-cove  mean tau_al <= -tal_th (default 0.01 Pa)
      up-cove    mean tau_al >= +tal_th
      calm       neither, and mean |tau| <= -calm (default 0.015 Pa)
  anything else (moderate or mostly cross-cove wind) is left out.
-dsdx_group (default all three):
  zero  |ds/dx| <= -dsdx_max                       -> retention_wind_<gtx>_2024.png
  max   top -q fraction of the 226 releases' ds/dx (default 0.2; ds/dx >= ~0.05,
        head much saltier)                         -> retention_wind_max_...png
  min   bottom -q fraction (ds/dx <= ~0, head fresher) -> retention_wind_min_...png
  neg   ds/dx < 0 (head fresher than the mouth)     -> retention_wind_neg_...png
  min overlaps zero for releases with -0.02 <= ds/dx <= ~0.
Retention curve, per release: volume fraction of the water starting inside
pc_lj that has NOT yet left (first exit across pc_lj), hourly, 0-14 d.
Particles that never leave stay in the curve (their volume = the release's mean
particle volume). Two panels: whole water column, bottom third (cs0 <= -2/3,
the residence time of the DO figure). Thin lines = releases, thick = class mean;
the legend gives n and the time the mean curve falls to 1/e.

Inputs (Mac):
  DM_outs/20261202_pc_lj_do_anom_ts/<gtx>/exits.p
  DM_outs/20261216_pc_forcing_stack/daily_<gtx>_2024.p
  DM_outs/20261112_pc_ind_var_ts/ind_var_ts.p
-metric never (default): the first-exit curves above, from exits.p.
-metric both: class means only, STILL INSIDE (solid; re-entry counts) and NEVER
  LEFT (dashed) from retention_curves_<gtx>_2024.p (20261217_pc_lj_retention_curves.py,
  apogee); the gap is water that left and came back. Outputs get _reentry.

Output: LO_output/DM_outs/20261217_pc_lj_retention_wind/
  retention_wind[_<group>][_reentry]_<gtx>_2024.png, releases_<gtx>_2024.csv (classification)

run 20261217_pc_lj_retention_wind.py
"""
import argparse
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-dsdx_max', type=float, default=0.02, help='|ds/dx| at t0 [g/kg/km]')
p.add_argument('-win', type=float, default=2.0, help='wind window after t0 [d]')
p.add_argument('-tal_th', type=float, default=0.01, help='along-cove event threshold [Pa]')
p.add_argument('-calm', type=float, default=0.015, help='calm: max mean |tau| [Pa]')
p.add_argument('-days', type=float, default=14.0)
p.add_argument('-dsdx_group', default='all', choices=['zero', 'max', 'min', 'neg', 'all'])
p.add_argument('-q', type=float, default=0.2, help='max/min: top/bottom fraction of releases by ds/dx')
p.add_argument('-metric', default='never', choices=['never', 'both'])
p.add_argument('-curves_fn', default='', help='override the retention_curves file (testing)')
args = p.parse_args()

YR = 2024
Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_retention_wind'
Lfun.make_dir(out_dir)

EX = pickle.load(open(Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_do_anom_ts' / args.gtx / 'exits.p', 'rb'))
ds = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261216_pc_forcing_stack' / ('daily_%s_%d.p' % (args.gtx, YR)))['dsdx']
iv = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    tal = pd.Series(zfun.lowpass(iv.tau_al.values, f='godin'), index=iv.index)
    tmag = pd.Series(zfun.lowpass(np.hypot(iv.tau_ew, iv.tau_ns).values, f='godin'), index=iv.index)

NH = int(round(args.days * 24))
th = np.arange(NH + 1)                                   # hours since release


def curve(t_exit, w, n_never, w_never):
    """volume fraction not yet exited at each hour"""
    tot = w.sum() + n_never * w_never
    left = np.array([w[t_exit <= h].sum() for h in th])
    return 1 - left / tot


rows, CUR = [], {'all': {}, 'bot': {}}
for tag, e in EX.items():
    t0 = e['t0']
    win = slice(t0, t0 + pd.Timedelta(days=args.win))
    d0 = float(np.interp(mdates.date2num(t0), mdates.date2num(ds.index), ds.values))
    a, m = float(tal[win].mean()), float(tmag[win].mean())
    if a <= -args.tal_th:
        cls = 'down-cove'
    elif a >= args.tal_th:
        cls = 'up-cove'
    elif m <= args.calm:
        cls = 'calm'
    else:
        cls = 'other'
    rows.append(dict(sub_tag=tag, t0=t0, dsdx0=d0, tal_win=a, tmag_win=m, cls=cls))
    if cls == 'other':
        continue
    t_exit = e['k'] + 0.5
    wm = e['w'].mean()
    CUR['all'][tag] = curve(t_exit, e['w'], e['n_start'] - len(t_exit), wm)
    b = e['cs0'] <= -2 / 3
    CUR['bot'][tag] = curve(t_exit[b], e['w'][b], e['n_start_bot'] - b.sum(), e['w'][b].mean())
REL = pd.DataFrame(rows)
lo_q, hi_q = REL.dsdx0.quantile(args.q), REL.dsdx0.quantile(1 - args.q)
GROUPS = {'zero': (REL.dsdx0.abs() <= args.dsdx_max, '|$\\partial S_A/\\partial x$| $\\leq$ %.2f' % args.dsdx_max, ''),
          'max': (REL.dsdx0 >= hi_q, '$\\partial S_A/\\partial x$ $\\geq$ %.3f (top %.0f%%)' % (hi_q, 100 * args.q), '_max'),
          'neg': (REL.dsdx0 < 0, '$\\partial S_A/\\partial x$ < 0', '_neg'),
          'min': (REL.dsdx0 <= lo_q, '$\\partial S_A/\\partial x$ $\\leq$ %.3f (bottom %.0f%%)' % (lo_q, 100 * args.q), '_min')}
for gname, (gm_, _, _) in GROUPS.items():
    REL['grp_' + gname] = gm_
REL.to_csv(out_dir / ('releases_%s_%d.csv' % (args.gtx, YR)), index=False, float_format='%.4g')

CLS = [('down-cove', '#4565e8'), ('up-cove', '#e04256'), ('calm', '#333333')]
FS = 13
if args.metric == 'both':
    cfn = args.curves_fn or (out_dir / ('retention_curves_%s_%d.p' % (args.gtx, YR)))
    RC = pickle.load(open(cfn, 'rb'))
    NC = min(len(v['never_all']) for v in RC.values())
    tc = np.arange(NC)


def one_over_e(t, c):
    return t[np.argmax(c <= np.exp(-1))] / 24 if (c <= np.exp(-1)).any() else np.nan


for gname in (['zero', 'max', 'min', 'neg'] if args.dsdx_group == 'all' else [args.dsdx_group]):
    gmask, gtxt, sfx = GROUPS[gname]
    print('\n%s: %d releases with %s; classes %s' % (gname, gmask.sum(), gtxt.replace('$', ''),
          REL.cls[gmask].value_counts().to_dict()))
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, layout='constrained')
    for ax, (lk, lname) in zip(axs, [('all', 'whole water column'), ('bot', 'bottom third')]):
        for cname, col in CLS:
            tags = REL.sub_tag[gmask & (REL.cls == cname)]
            if len(tags) == 0:
                continue
            if args.metric == 'both':
                Cs = np.array([RC[t]['still_' + lk][:NC] for t in tags])
                Cn = np.array([RC[t]['never_' + lk][:NC] for t in tags])
                ms, mn = Cs.mean(axis=0), Cn.mean(axis=0)
                ax.fill_between(tc / 24, mn, ms, color=col, alpha=0.12, lw=0)
                ax.plot(tc / 24, ms, '-', color=col, lw=2.6, label='%s (n = %d): still 1/e %.1f d, never %.1f d'
                        % (cname, len(tags), one_over_e(tc, ms), one_over_e(tc, mn)))
                ax.plot(tc / 24, mn, '--', color=col, lw=1.8)
                print('%-4s %-9s n=%2d  1/e still %.2f / never %.2f d; still-never at 1/3/7 d: %.2f/%.2f/%.2f'
                      % (lk, cname, len(tags), one_over_e(tc, ms), one_over_e(tc, mn),
                         *(ms - mn)[[24, 72, 168]]))
                continue
            C = np.array([CUR[lk][t] for t in tags])
            for c in C:
                ax.plot(th / 24, c, '-', color=col, lw=0.5, alpha=0.3)
            mc = C.mean(axis=0)
            te = th[np.argmax(mc <= np.exp(-1))] / 24 if (mc <= np.exp(-1)).any() else np.nan
            ax.plot(th / 24, mc, '-', color=col, lw=2.8,
                    label='%s (n = %d), 1/e at %.1f d' % (cname, len(C), te))
            print('%-4s %-9s n=%2d  1/e %.2f d  still inside at 1/3/7 d: %.2f/%.2f/%.2f'
                  % (lk, cname, len(C), te, mc[24], mc[72], mc[168]))
        ax.axhline(np.exp(-1), color='k', lw=0.6, ls=':')
        ax.set_xlim(0, args.days)
        ax.set_ylim(0, 1)
        ax.set_xlabel('days since release', fontsize=FS)
        ax.set_title(lname, fontsize=FS)
        ax.grid(color='lightgray', linestyle='--', alpha=0.5)
        ax.tick_params(labelsize=FS - 2)
        ax.legend(loc='upper right', fontsize=FS - 3, framealpha=0.9)
    if args.metric == 'both':
        axs[0].set_ylabel('fraction of starting volume\nsolid: inside pc_lj, dashed: never left', fontsize=FS)
    else:
        axs[0].set_ylabel('fraction not yet left pc_lj', fontsize=FS)
    fig.suptitle('%s %d: retention inside Lovejoy, releases starting with %s g kg$^{-1}$ km$^{-1}$\n'
                 'wind = mean over the first %.0f d: along-cove |$\\tau_{al}$| $\\geq$ %.2f Pa, '
                 'calm = |$\\tau$| $\\leq$ %.3f Pa' % (args.gtx, YR, gtxt, args.win, args.tal_th, args.calm),
                 fontsize=FS - 1)
    fn = out_dir / ('retention_wind%s%s_%s_%d.png' % (sfx, '_reentry' if args.metric == 'both' else '',
                                                     args.gtx, YR))
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)
