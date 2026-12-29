"""
Does the daily wind's lineup with the tide change the current at pc_lj? Step 3 of the S1 work.

Every 2024-25 flood / ebb from 20261229_pc_tide_clock_lineup.py (halfcycles.csv), restricted to
Apr-Sep (the months with a regular daily wind), split within each tide class (greater / lesser
flood / ebb x spring / neap) by its lineup: the daily-cycle part of the along-cove stress over
the half-cycle, signed with the tide, aligned > +0.005 Pa / neutral / opposed < -0.005 Pa.

CURRENT, width-mean u in 1 m bins of depth below the moving surface (+ = into the cove; from
20261228_pc_utide_baseline/pc_lj_hourly.npz), as the transport-weighted mean sum Q_b / sum A_b
  peak        over the class's peak hours (as 20261117_pc_every_flood_ebb.py)
  half-cycle  over every hour of each half-cycle in the class: the mean layered flow the tide
              leaves behind, i.e. what it carries in / out in each layer
A bin is drawn where wet in >= 90% of the hours averaged.

OUTPUT LO_output/DM_outs/20261229_pc_lineup_current/
  lineup_current_peak.png, lineup_current_halfcycle.png
      rows greater flood | lesser flood | greater ebb | lesser ebb, cols spring | neap;
      aligned / neutral / opposed profiles, n in the legend
  lineup_current.csv   per class x lineup: n, upper (0-8 m) and lower (10-23 m) layer means

run 20261229_pc_lineup_current.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun

MONTHS = [4, 5, 6, 7, 8, 9]
OFF = pd.Timedelta(hours=8)
WETF = 0.9
LCOL = {'aligned': '#D55E00', 'neutral': '0.55', 'opposed': '#0072B2'}
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
ROWS = [('flood', 'greater'), ('flood', 'lesser'), ('ebb', 'greater'), ('ebb', 'lesser')]

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_lineup_current'
out_dir.mkdir(parents=True, exist_ok=True)

C0 = np.load(DM / '20261228_pc_utide_baseline' / 'pc_lj_hourly.npz')
T = pd.DatetimeIndex(C0['T'])
Qb, Ab = C0['Qb'], C0['Ab']
WET = 0.5 * C0['dy'].mean()
zc = 0.5 * (C0['edges'][1:] + C0['edges'][:-1])
it = pd.Series(np.arange(len(T)), index=T)

D = pd.read_csv(DM / '20261229_pc_tide_clock_lineup' / 'halfcycles.csv',
                parse_dates=['t_peak_utc', 't_start_utc', 't_end_utc'])
D = D[(D.t_peak_utc - OFF).dt.month.isin(MONTHS)]


def prof(hrs):
    """transport-weighted mean u [cm/s] over hours hrs; NaN where wet < WETF of them"""
    q, a = Qb[hrs].sum(axis=0), Ab[hrs].sum(axis=0)
    wet = (Ab[hrs] >= WET).mean(axis=0) >= WETF
    return np.where(wet & (a > 0), 100 * q / np.maximum(a, 1e-12), np.nan)


def hours(g, mode):
    if mode == 'peak':
        return it[g.t_peak_utc].to_numpy()
    return np.concatenate([np.arange(it[a], it[b] + 1) for a, b in zip(g.t_start_utc, g.t_end_utc)])


up, lo = (zc < 8), (zc > 10)
rows = []
for mode in ['peak', 'halfcycle']:
    fig, axs = plt.subplots(4, 2, figsize=(9, 14), sharey=True)
    for i, (ph, gl) in enumerate(ROWS):
        for j, sn in enumerate(['spring', 'neap']):
            ax = axs[i, j]
            for lc in ['aligned', 'neutral', 'opposed']:
                g = D[(D.phase == ph) & (D.gl == gl) & (D.sn == sn) & (D.lineup == lc)]
                if len(g) < 5:
                    continue
                p = prof(hours(g, mode))
                ax.plot(p, zc, color=LCOL[lc], lw=2 if lc != 'neutral' else 1.2, label='%s (%d)' % (lc, len(g)))
                rows.append({'mode': mode, 'phase': ph, 'gl': gl, 'sn': sn, 'lineup': lc, 'n': len(g),
                             'peak_hour_pst_med': g.peak_hour_pst.median(),
                             'u_up': np.nanmean(p[up]), 'u_lo': np.nanmean(p[lo]),
                             'tau_with_d': g.tau_with_d.mean(), 'tau_with': g.tau_with.mean()})
            ax.axvline(0, color='k', lw=0.6)
            ax.grid(**GRID)
            ax.legend(fontsize=7, frameon=False, loc='lower left' if ph == 'flood' else 'lower right')
            ax.set_title('%s %s, %s' % (gl, ph, sn), fontsize=10, loc='left')
            if j == 0:
                ax.set_ylabel('depth below surface [m]')
            if i == 3:
                ax.set_xlabel('u [cm/s] (+ into the cove)')
    axs[0, 0].set_ylim(23, 0)
    fig.suptitle('pc_lj %s profile by daily-wind lineup, Apr-Sep 2024-25\n(aligned = daily-cycle along-cove stress pushes with the tide)'
                 % ('peak-hour' if mode == 'peak' else 'half-cycle mean'), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / ('lineup_current_%s.png' % mode), dpi=200, transparent=True)
    plt.close(fig)

R = pd.DataFrame(rows)
R.to_csv(out_dir / 'lineup_current.csv', index=False)
pd.set_option('display.width', 200)
print(R.round(3).to_string(index=False))
print('saved', out_dir)
