"""
The hydrologic seasons used in the 20261229 Saratoga-head / lobe scripts (fixed calendar months):
storm Nov-Feb, transition Mar-Apr, freshet May-Jul, low flow Aug-Oct.
Shown over the model river forcing (daily_flow.csv), 2024-2025, and the 0-20 m salinity at sp_mid / skagit_sp.

OUTPUT LO_output/DM_outs/20261229_hydro_seasons/hydro_seasons.png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_hydro_seasons'
out_dir.mkdir(parents=True, exist_ok=True)
SH = {'storm': [11, 12, 1, 2], 'transition': [3, 4], 'freshet': [5, 6, 7], 'low flow': [8, 9, 10]}
HC = {'storm': '#0072B2', 'transition': '#009E73', 'freshet': '#E69F00', 'low flow': '#D55E00'}
RV = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20260806_river_hydrographs' / 'daily_flow.csv', index_col=0, parse_dates=True)
RV = RV.loc['2024-01-01':'2025-12-31']
DD = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)


def light(c):                                             # opaque pale colour (transparent PNG safe)
    return 1 - 0.18 * (1 - np.array(matplotlib.colors.to_rgb(c)))


def season(m):
    return [k for k, v in SH.items() if m in v][0]


fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout='constrained')
for ax in axs:
    for d0 in pd.date_range('2024-01-01', '2025-12-01', freq='MS'):
        ax.axvspan(d0, d0 + pd.offsets.MonthBegin(1), color=light(HC[season(d0.month)]), lw=0, zorder=0)
    ax.grid(alpha=0.3)
ax = axs[0]
ax.plot(RV.index, RV[['skagit', 'stillaguamish', 'snohomish']].sum(1), c='0.35', lw=1, label='Skagit + Stillaguamish + Snohomish')
ax.plot(RV.index, RV['skagit'], c='k', lw=1.3, label='Skagit')
ax.set_ylabel('daily river flow [m3/s]')
ax.legend(fontsize=8, loc='upper left')
ax.set_title('Hydrologic seasons (fixed months): storm Nov-Feb, transition Mar-Apr, freshet May-Jul, low flow Aug-Oct', fontsize=10)
ax = axs[1]
M = RV[['skagit', 'stillaguamish', 'snohomish']].sum(1).resample('MS').mean()
MS = RV['skagit'].resample('MS').mean()
ax.bar(M.index + pd.Timedelta(days=15), M, width=25, color=[HC[season(m)] for m in M.index.month], edgecolor='k', lw=0.3)
ax.plot(MS.index + pd.Timedelta(days=15), MS, 'o-', c='k', ms=3, lw=1, label='Skagit')
ax.set_ylabel('monthly mean flow [m3/s]\n(bars = 3 rivers)')
ax.legend(fontsize=8, loc='upper left')
ax = axs[2]
ax.plot(DD.index, DD['Stop_sp_mid'], c='k', lw=1.2, label='sp_mid')
ax.plot(DD.index, DD['Stop_skagit_sp'], c='#CC79A7', lw=1.2, label='skagit_sp')
ax.set_ylabel('0-20 m salinity [g/kg]\n(Godin, daily)')
ax.legend(fontsize=8, loc='lower left')
h = [matplotlib.patches.Patch(color=HC[k], label=k) for k in SH]
axs[0].legend(handles=axs[0].get_legend_handles_labels()[0] + h, fontsize=8, loc='upper left', ncol=3)
axs[-1].set_xlim(pd.Timestamp(2024, 1, 1), pd.Timestamp(2026, 1, 1))
fig.savefig(out_dir / 'hydro_seasons.png', dpi=200, transparent=True)
plt.close(fig)
print('saved to', out_dir)

# ------------------------------------------------------------------ flow-threshold seasons (flow_seasons.py)
from flow_seasons import flow_seasons, FS_ORDER, FS_COL

FC, Q30, THR = flow_seasons()
fig, axs = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout='constrained')
for ax in axs:
    for d, cl in FC.items():
        ax.axvspan(d, d + pd.Timedelta(days=1), color=light(FS_COL[cl]), lw=0, zorder=0)
    ax.grid(alpha=0.3)
ax = axs[0]
ax.plot(RV.index, RV[['skagit', 'stillaguamish', 'snohomish']].sum(1), c='0.6', lw=0.8, label='3 rivers, daily')
ax.plot(Q30.index, Q30, c='k', lw=2, label='3 rivers, 30-day centred mean (classified)')
for t in THR:
    ax.axhline(t, c='k', ls='--', lw=0.9)
    ax.text(pd.Timestamp('2026-01-03'), t, '%.0f' % t, va='center', fontsize=8)
ax.set_ylabel('river flow [m3/s]')
ax.set_ylim(0, 3500)
h = [matplotlib.patches.Patch(color=FS_COL[k], label='%s (%d d)' % (k, (FC == k).sum())) for k in FS_ORDER]
ax.legend(handles=ax.get_legend_handles_labels()[0] + h, fontsize=8, loc='upper left', ncol=2)
ax.set_title('Flow-threshold seasons: Skagit + Stillaguamish + Snohomish, 30-day centred mean, split at its 2024-2025 terciles '
             '(dashed); daily peaks above 3500 clipped', fontsize=9)
ax = axs[1]
ax.plot(DD.index, DD['Stop_sp_mid'], c='k', lw=1.2, label='sp_mid')
ax.plot(DD.index, DD['Stop_skagit_sp'], c='#CC79A7', lw=1.2, label='skagit_sp')
ax.set_ylabel('0-20 m salinity [g/kg]\n(Godin, daily)')
ax.legend(fontsize=8, loc='lower left')
axs[-1].set_xlim(pd.Timestamp(2024, 1, 1), pd.Timestamp(2026, 1, 1))
fig.savefig(out_dir / 'hydro_seasons_flow.png', dpi=200, transparent=True)
plt.close(fig)
