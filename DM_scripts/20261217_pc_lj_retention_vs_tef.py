"""
Particle residence times vs exchange-flow flushing times for LOVEJOY (pc_lj),
release by release -- the pc_lj version of 20261007_pcmap_retention_vs_tef.py.

Flushing time T = V / Qin, with
  V    volume landward of pc_lj (tef2 segments pc_cp_m + pc_cp_p, hourly; the same
       240 cells as the particle 'inside pc_lj' mask, cove cells with i <= 60),
       averaged over each release's first -win_days (+/- 12 h)
  Qin  inflow through pc_lj, daily, averaged over the same window, two ways:
         TEF   salinity-coordinate bulk collapsed to two layers
               (bulk_avg_*/pc_lj.nc, xfun.two_layer) -- a NET (sorted) exchange
         EUL   Eulerian per-cell sign split of the Godin-filtered section
               (extractions_avg_*, xfun.eulerian_bulk mode 'cell') -- a GROSS exchange

Particle measures per release (2024 pcsrc releases; water starting inside pc_lj),
from DM_outs/20261202_pc_lj_do_anom_ts/<gtx>/exits.p:
  never 1/e      time for the never-left (first-exit) curve to fall below 1/e
  mean resid.    volume-weighted mean time to first exit, censored at 14 d (the
                 residence time of 20261217_pc_lj_do_residence_ts.py)
each for the whole column ('all') and the bottom third (cs0 <= -2/3).
If DM_outs/20261217_pc_lj_retention_wind/retention_curves_<gtx>_2024.p exists
(20261217_pc_lj_retention_curves.py, apogee) the still-inside 1/e is added too.
For a well-mixed box flushed at a constant rate all of these equal V/Qin.

Outputs, to LO_output/DM_outs/20261217_pc_lj_retention_vs_tef/:
  pc_lj_retention_vs_tef_<gtx>_2024.csv   per release: V, Qin, T, particle measures, season
  pc_lj_retention_vs_tef_<gtx>_2024.png   scatters vs T_TEF and T_EUL (1:1 line, colour =
                                          season), time scales compared, time series

run 20261217_pc_lj_retention_vs_tef.py
"""
import argparse
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-ds0', default='2024.01.01')
p.add_argument('-ds1', default='2025.12.31')
p.add_argument('-win_days', type=float, default=3.0)
p.add_argument('-days', type=float, default=14.0, help='particle window / censoring time [d]')
p.add_argument('-year', type=int, default=2024)
args = p.parse_args()

_spec = importlib.util.spec_from_file_location('exchange_fun', Path(__file__).parent / '20260916_exchange_fun.py')
xfun = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xfun)

Ldir = Lfun.Lstart(gridname='wb1')
tef2 = Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
dates = args.ds0 + '_' + args.ds1
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_retention_vs_tef'
Lfun.make_dir(out_dir)
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
FS = 12
SEASON = {m: 'Dec-Mar' for m in [12, 1, 2, 3]}
SEASON.update({m: 'Apr-Jul' for m in [4, 5, 6, 7]})
SEASON.update({m: 'Aug-Nov' for m in [8, 9, 10, 11]})
SCOL = {'Dec-Mar': '#4565e8', 'Apr-Jul': '#45a85b', 'Aug-Nov': '#e8455e'}
NH = int(round(args.days * 24))
th = np.arange(NH + 1)

# ------------------------------------------------------------ V and Qin ---
sg = xr.open_dataset(tef2 / ('segments_%s_wb1_pc1_trapsN00.nc' % dates))
V = pd.Series(sg.volume.sel(seg=['pc_cp_m', 'pc_cp_p']).sum('seg').values,
              index=pd.to_datetime(sg.time.values))
sg.close()

ds = xr.open_dataset(tef2 / ('bulk_avg_' + dates) / 'pc_lj.nc')
two = xfun.two_layer(xfun.INFLOW_SIGN['pc_lj'] * ds.q.to_numpy(), ds.salt.to_numpy())
Q_tef = pd.Series(two['Qin'], index=pd.to_datetime(ds.time.to_numpy()))
ds.close()
print('loading the pc_lj extraction for the Eulerian split ...', flush=True)
S = xfun.load_section('pc_lj', args.gtx, args.ds0, args.ds1, Ldir=Ldir)
E = xfun.eulerian_bulk(S, mode='cell')
Q_eul = pd.Series(E['Qin'], index=pd.to_datetime(xfun.daily_time(S['time'])))
print('record means: V %.3e m3, Qin TEF %.1f, EUL %.1f m3/s; V/Qin TEF %.2f d, EUL %.2f d'
      % (V.mean(), Q_tef.mean(), Q_eul.mean(), V.mean() / Q_tef.mean() / 86400,
         V.mean() / Q_eul.mean() / 86400))


def wmean(s, t0):
    t1 = t0 + pd.Timedelta(days=args.win_days)
    seg = s[(s.index >= t0 - pd.Timedelta(hours=12)) & (s.index < t1 + pd.Timedelta(hours=12))]
    return seg.mean()


def efold(c):
    b = np.where(c < 1 / np.e)[0]
    return b[0] / 24 if len(b) else np.nan


# --------------------------------------------------------- particle side ---
EX = pickle.load(open(Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_do_anom_ts' / args.gtx / 'exits.p', 'rb'))
rc_fn = (Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_retention_wind'
         / ('retention_curves_%s_%d.p' % (args.gtx, args.year)))
RC = pickle.load(open(rc_fn, 'rb')) if rc_fn.exists() else {}
print('still-inside curves: %s' % ('%d releases' % len(RC) if RC else 'not on the Mac yet (never-left only)'))

rows = []
for tag, e in EX.items():
    t0 = pd.Timestamp(e['t0'])
    if t0.year != args.year:
        continue
    v_, qt, qe = wmean(V, t0), wmean(Q_tef, t0), wmean(Q_eul, t0)
    r = dict(sub_tag=tag, t0=t0, set=tag[0], season=SEASON[t0.month], V=v_, Qin_tef=qt, Qin_eul=qe,
             T_tef=v_ / qt / 86400, T_eul=v_ / qe / 86400)
    bot = e['cs0'] <= -2 / 3
    for lk, sel, n0 in [('all', np.ones(len(bot), bool), e['n_start']), ('bot', bot, e['n_start_bot'])]:
        t_h, w = e['k'][sel] + 0.5, e['w'][sel]          # exit between frames k and k+1
        n_c = n0 - sel.sum()                              # never left in the window
        wc = w.mean() if len(w) else np.nan
        tot = w.sum() + n_c * wc
        r['never_efold_' + lk] = efold(1 - np.array([w[t_h <= hh].sum() for hh in th]) / tot)
        r['mean_resid_' + lk] = (np.sum(w * t_h) + n_c * wc * NH) / tot / 24
        if tag in RC:
            r['still_efold_' + lk] = efold(RC[tag]['still_' + lk])
    rows.append(r)
R = pd.DataFrame(rows).sort_values('t0').reset_index(drop=True)
R.to_csv(out_dir / ('pc_lj_retention_vs_tef_%s_%d.csv' % (args.gtx, args.year)), index=False,
         float_format='%.4g')

PM = [(c, lab) for c, lab in [('still_efold', 'still-inside 1/e'), ('never_efold', 'never-left 1/e'),
                              ('mean_resid', 'mean residence')] if c + '_all' in R]
MK = {'still_efold': 'o', 'never_efold': '^', 'mean_resid': 's'}
PCOL = {'still_efold': '#e8455e', 'never_efold': '#4565e8', 'mean_resid': '#45a85b'}
print('\nrelease means [d] (n %d): T_TEF %.2f, T_EUL %.2f' % (len(R), R.T_tef.mean(), R.T_eul.mean()))
for lk in ['all', 'bot']:
    for c, lab in PM:
        col = c + '_' + lk
        print('  %-3s %-18s mean %.2f | r vs T_TEF %+.2f, vs T_EUL %+.2f | median ratio /T_TEF %.2f, /T_EUL %.2f'
              % (lk, lab, R[col].mean(), R[col].corr(R.T_tef), R[col].corr(R.T_eul),
                 (R[col] / R.T_tef).median(), (R[col] / R.T_eul).median()))
print('by season (means, d):')
print(R.groupby('season')[['T_tef', 'T_eul'] + [c + '_' + lk for lk in ['all', 'bot'] for c, _ in PM]]
      .mean().reindex(['Dec-Mar', 'Apr-Jul', 'Aug-Nov']).round(2).to_string())

# ----------------------------------------------------------------- figure ---
fig = plt.figure(figsize=(16, 15))
gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.1, 0.9], hspace=0.38, wspace=0.28)
pcols = [c + '_' + lk for lk in ['all', 'bot'] for c, _ in PM]
lim = [0, float(np.nanmax(R[['T_tef', 'T_eul'] + pcols].values)) * 1.05]
for r_i, (lk, llab) in enumerate([('all', 'whole column'), ('bot', 'bottom third')]):
    for c_i, (tcol, tlab) in enumerate([('T_tef', 'TEF (net)'), ('T_eul', 'Eulerian (gross)')]):
        ax = fig.add_subplot(gs[r_i, c_i])
        for c, _ in PM:
            for sn, col in SCOL.items():
                q = R[R.season == sn]
                ax.scatter(q[tcol], q[c + '_' + lk], s=16, marker=MK[c], color=col, alpha=0.6, edgecolor='none')
        ax.plot(lim, lim, color='k', lw=1, ls='--')
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_aspect('equal')
        ax.set_xlabel('V / Qin, %s [d]' % tlab, fontsize=FS)
        ax.set_ylabel('particle time scale, %s [d]' % llab, fontsize=FS)
        ax.set_title('%s vs %s\nr: %s' % (llab, tlab, ', '.join('%s %+.2f' % (lab.split()[0], R[c + '_' + lk].corr(R[tcol]))
                                                             for c, lab in PM)), fontsize=FS - 1)
        ax.grid(**GRID)
        if r_i == 0 and c_i == 0:
            hd = [Line2D([], [], ls='', marker='s', color=col, label=sn) for sn, col in SCOL.items()]
            hd += [Line2D([], [], ls='', marker=MK[c], color='0.4', label=lab) for c, lab in PM]
            ax.legend(handles=hd, fontsize=FS - 3, loc='upper left')
    # time scales compared
    ax = fig.add_subplot(gs[r_i, 2])
    labs = ['V/Qin TEF', 'V/Qin EUL'] + [lab for _, lab in PM]
    vals = [R.T_tef.mean(), R.T_eul.mean()] + [R[c + '_' + lk].mean() for c, _ in PM]
    cols = ['0.3', '0.55'] + [PCOL[c] for c, _ in PM]
    ax.barh(labs[::-1], np.nan_to_num(vals[::-1]), color=cols[::-1])
    for y, v in enumerate(vals[::-1]):
        ax.text(0 if np.isnan(v) else v, y, ' %.1f' % v if np.isfinite(v) else ' n/a', va='center', fontsize=FS - 2)
    ax.set_xlabel('days', fontsize=FS)
    ax.set_title('time scales compared (release means)\nparticles = %s' % llab, fontsize=FS - 1)
    ax.grid(axis='x', **GRID)
ax = fig.add_subplot(gs[2, :])
ax.plot(R.t0, R.T_tef, '-', color='0.3', lw=1.4, label='V/Qin, TEF (net)')
ax.plot(R.t0, R.T_eul, '-', color='0.6', lw=1.4, label='V/Qin, Eulerian (gross)')
for c, lab in PM:
    ax.plot(R.t0, R[c + '_bot'], MK[c], ms=3.5, color=PCOL[c], label='particles, bottom third: ' + lab)
    ax.plot(R.t0, R[c + '_all'], MK[c], ms=3.5, mfc='none', mec=PCOL[c], mew=0.8,
            label='particles, whole column: ' + lab)
ax.set_ylabel('days', fontsize=FS)
ax.set_title("per release: flushing time over each release's first %g d vs particle time scales" % args.win_days,
             fontsize=FS - 1)
ax.legend(fontsize=FS - 3, ncol=3, loc='upper left')
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax.set_xlim(pd.Timestamp('%d-01-01' % args.year), pd.Timestamp('%d-01-01' % (args.year + 1)))
ax.grid(**GRID)
fig.suptitle('%s Lovejoy: particle residence vs exchange-flow flushing time (pc_lj, volume landward of it)'
             % args.gtx, fontsize=FS + 1, y=0.92)
fn_out = out_dir / ('pc_lj_retention_vs_tef_%s_%d.png' % (args.gtx, args.year))
fig.savefig(fn_out, dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('wrote %s' % fn_out)
