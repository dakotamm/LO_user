"""
2024 time series, Penn Cove inside Lovejoy (pc_lj), wb1_t0_xn11abbur00:
  a  BOTTOM DO, lowpassed moorings cp_mid (inner cove) and M5 (Saratoga), as in
     the 20261216 forcing stack
  b  SOURCE-WATER DO ANOMALY per release: bottom-third inflow at pc_lj within
     7 d (upper-Saratoga starters), DO at origin minus the upper-Saratoga mean
     at the release hour (anom_in_tot)
  c  EXITING-WATER DO ANOMALY per release: the same water as d, DO at first
     exit minus the flux-weighted outflowing DO at pc_lj in its exit third over
     the release's 14 d (anom_out)
  d  RESIDENCE TIME per pcsrc release: water starting inside pc_lj in the
     bottom third (cs0 <= -2/3), volume-weighted mean time to its FIRST exit
     across pc_lj, censored at 14 d (particles that never leave count as 14 d)
     -- the 'first exit' of 20261202_pc_lj_residence_map.py, per release
c and d are the same particles, so the residence time is the one that goes
with the exiting-water anomaly. Points: open circles = ebb (E) releases,
squares = flood (F); the line joins all releases in time. The two picked
fortnights are shaded.

Inputs (Mac):
  DM_outs/20261202_pc_lj_do_anom_ts/<gtx>/do_anom_ts.csv   b, c
  DM_outs/20261202_pc_lj_do_anom_ts/<gtx>/exits.p          d (first-exit frames
      of every particle that left; n_start_bot counts all bottom starters, so
      the ones that never left are n_start_bot - exited)
  extract/<gtx>/moor/pc4/{cp_mid,M5}_*.nc                   a
  DM_outs/20261125_pc_seasonal_fortnights/fortnights.p
Output: LO_output/DM_outs/20261217_pc_lj_do_residence_ts/
  do_residence_ts_<gtx>_2024.png, residence_<gtx>_2024.csv

run 20261217_pc_lj_do_residence_ts.py
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from cmcrameri import cm as cmc

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-days_out', type=float, default=14.0, help='first-exit window = censoring time [d]')
args = p.parse_args()

YR = 2024
Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_do_anom_ts' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_do_residence_ts'
Lfun.make_dir(out_dir)

# ---------------------------------------------------------------- data ---
A = pd.read_csv(in_dir / 'do_anom_ts.csv')
A['t0'] = pd.to_datetime(A.t0, format='mixed')

EX = pickle.load(open(in_dir / 'exits.p', 'rb'))
TMAX = args.days_out * 24
rows = []
for tag, e in EX.items():
    bot = e['cs0'] <= -2 / 3
    t_h = e['k'][bot] + 0.5                                  # exit between frames k and k+1
    w = e['w'][bot]
    n_cens = e['n_start_bot'] - bot.sum()                    # never left within the window
    wc = w.mean() if len(w) else np.nan                      # their volume: mean of this release's
    tres = (np.sum(w * t_h) + n_cens * wc * TMAX) / (np.sum(w) + n_cens * wc) / 24
    rows.append(dict(sub_tag=tag, t0=e['t0'], n_start_bot=e['n_start_bot'], n_cens=n_cens,
                     frac_cens=n_cens / e['n_start_bot'], res_d=tres))
RES = pd.DataFrame(rows).sort_values('t0').reset_index(drop=True)
RES.to_csv(out_dir / ('residence_%s_%d.csv' % (args.gtx, YR)), index=False, float_format='%.4g')
print('residence (bottom third, first exit, censored at %.0f d): median %.2f d, range %.2f-%.2f; '
      'censored share median %.3f, max %.3f'
      % (args.days_out, RES.res_d.median(), RES.res_d.min(), RES.res_d.max(),
         RES.frac_cens.median(), RES.frac_cens.max()))
A = A.merge(RES[['sub_tag', 'res_d']], on='sub_tag', how='left').sort_values('t0')

DO = {}
for sn in ['cp_mid', 'M5']:
    ds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'moor' / 'pc4'
                         / ('%s_2024.01.02_2025.12.30.nc' % sn))
    s = pd.Series(ds.oxygen.values[:, 0] * 32 / 1000, index=pd.to_datetime(ds.ocean_time.values))
    DO[sn] = s[s.index.year == YR]
    ds.close()

_f = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261125_pc_seasonal_fortnights' / 'fortnights.p')
FORT = list(_f.loc[_f.t0.isin(pd.to_datetime(['2024-01-21 01:00', '2024-08-28 17:00'])),
                   ['t0', 't1']].itertuples(index=False, name=None))

# -------------------------------------------------------------- figure ---
FS = 13
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
C_CP = mcolors.to_hex(cmc.lajolla(0.05))
C_M5 = mcolors.to_hex(cmc.lajolla(0.97))
PE = [pe.Stroke(linewidth=3.0, foreground='#7a6a2a'), pe.Normal()]
C_RES, C_IN, C_OUT = '#333333', '#4565e8', '#e04256'


def series(ax, col, color):
    ax.plot(A.t0, A[col], '-', color=color, lw=1.0, alpha=0.8)
    e, f = A[A.sub_tag.str.startswith('E')], A[A.sub_tag.str.startswith('F')]
    ax.plot(e.t0, e[col], 'o', ms=4, mfc='none', mec=color, mew=1.1, label='ebb releases')
    ax.plot(f.t0, f[col], 's', ms=4, color=color, label='flood releases')


def p_do(ax):
    for thr, col in [(2.0, '#7f2704'), (3.0, '#d94801'), (5.0, '#fdae6b')]:
        ax.axhline(thr, color=col, lw=0.8, ls='--', zorder=1)
    ax.axhspan(0, 2.0, color='#f2ddd3', lw=0, zorder=0)
    ax.plot(DO['cp_mid'].index, DO['cp_mid'], color=C_CP, lw=1.6, zorder=3, label='cp_mid')
    ax.plot(DO['M5'].index, DO['M5'], color=C_M5, lw=1.6, zorder=3, path_effects=PE, label='M5')
    ax.set_ylabel('bottom DO\n[mg L$^{-1}$]', fontsize=FS)
    ax.set_ylim(0, max(10.5, float(max(DO['cp_mid'].max(), DO['M5'].max())) + 0.5))
    ax.legend(loc='upper right', fontsize=FS - 3, ncols=2, framealpha=0.9)


def p_res(ax):
    series(ax, 'res_d', C_RES)
    ax.set_ylim(0, float(A.res_d.max()) * 1.1)
    ax.set_ylabel('residence time\n[d]', fontsize=FS)


def p_in(ax):
    ax.axhline(0, color='k', lw=0.6)
    series(ax, 'anom_in_tot', C_IN)
    lo, hi = float(A.anom_in_tot.min()), float(A.anom_in_tot.max())
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.35 * (hi - lo))          # headroom for the legend
    ax.legend(loc='upper left', bbox_to_anchor=(0.03, 1.0), fontsize=FS - 4, ncols=2, framealpha=0.9)
    ax.set_ylabel('source-water\n$\\Delta$DO [mg L$^{-1}$]', fontsize=FS)


def p_out(ax):
    ax.axhline(0, color='k', lw=0.6)
    series(ax, 'anom_out', C_OUT)
    ax.set_ylabel('exiting-water\n$\\Delta$DO [mg L$^{-1}$]', fontsize=FS)


PANELS = [p_do, p_in, p_out, p_res]
fig, axes = plt.subplots(len(PANELS), 1, sharex=True, figsize=(11.5, 1.9 * len(PANELS) + 0.4))
for f, ax, lab in zip(PANELS, axes, 'abcd'):
    for s0, s1 in FORT:
        ax.axvspan(s0, s1, color='#c4c4c4', lw=0, zorder=-1)
    f(ax)
    ax.grid(**GRID)
    ax.tick_params(labelsize=FS - 2)
    ax.text(0.005, 0.93, lab, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold', va='top',
            path_effects=[pe.withStroke(linewidth=3, foreground='w')])
axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
axes[-1].set_xlim(pd.Timestamp('%d-01-01' % YR), pd.Timestamp('%d-01-01' % (YR + 1)))
fig.tight_layout(h_pad=0.4)
fig.align_ylabels(axes)
fn = out_dir / ('do_residence_ts_%s_%d.png' % (args.gtx, YR))
fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('wrote %s' % fn)
for c in ['res_d', 'anom_in_tot', 'anom_out']:
    print('%-12s mean %+.2f  median %+.2f  range %+.2f to %+.2f' % (c, A[c].mean(), A[c].median(), A[c].min(), A[c].max()))
