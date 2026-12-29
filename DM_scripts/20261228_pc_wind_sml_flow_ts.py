"""
Penn Cove, wb1_t0_xn11abbur00: wind events, surface-mixed-layer depth and the flow structure at the
peak flood / ebb on one time axis, in the style of 20261228_pc_sml_drivers.py sml_drivers_ts.png.

PANELS (shared time axis)
  a  cove-mean stress ROMS applied (tau_cove.npz, 20261104_pc_forcing_states): along-cove (+ = up-cove,
     toward the head; hourly light, Godin dark) and cross-cove (+ = toward the north shore, Godin);
     dashed = +-TTH
     strip: daily wind class from the Godin stress at 12:00, as pc_forcing_states.py: up-cove = along >
     +TTH, down-cove = along < -TTH, calm = |along| and |cross| <= TTH, cross only = the rest
  b  mid-channel SML depth (AKs > 1e-4 connected to the top), Godin, daily 12:00, at pc_cp / pc_lj /
     pc_lp (sml_drivers_daily.csv of 20261228_pc_sml_drivers.py)
  c  layer pattern of the cross-channel averaged flow (surface down, i = in, o = out) at the peak flood
     and the peak ebb of every lunar day, each section (lunar_peak_layers.csv of
     20261228_pc_lunar_peak_layers.py); one cell per lunar day
  Days with SML depth > DEEP at any section are shaded in a and b (as sml_drivers_ts.png).

INPUT  LO_output/DM_outs/20261104_pc_forcing_states/tau_cove.npz
       LO_output/DM_outs/20261228_pc_sml_drivers/sml_drivers_daily.csv
       LO_output/DM_outs/20261228_pc_lunar_peak_layers/lunar_peak_layers.csv
OUTPUT LO_output/DM_outs/20261228_pc_wind_sml_flow_ts/wind_sml_flow_ts[_<t0>_<t1>].png

run 20261228_pc_wind_sml_flow_ts.py [-t0 2024.01.01 -t1 2024.04.15]     (no -t0 / -t1: whole record)
"""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pandas as pd

from lo_tools import Lfun, zfun

parser = argparse.ArgumentParser()
parser.add_argument('-t0', default=None, type=str)      # zoom window, YYYY.MM.DD
parser.add_argument('-t1', default=None, type=str)
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
NAME = {'pc_cp': 'pc_cp (Coupeville)', 'pc_lj': 'pc_lj (middle)', 'pc_lp': 'pc_lp (mouth)'}
CS = {'pc_cp': '#0072B2', 'pc_lj': '#009E73', 'pc_lp': '#D55E00'}          # as sml_drivers_ts.png
TTH = 0.01                                                                 # [Pa] pc_forcing_states.py
DEEP = 5.0                                                                 # [m] as 20261228_pc_sml_drivers.py
WCOL = {'up-cove': '#EE3377', 'down-cove': '#0077BB', 'calm': '#DDDDDD', 'cross only': '#999999'}
PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33', 'other': '0.5'}
PATLAB = {'i': 'i (all in)', 'o': 'o (all out)', 'io': 'io (in over out)', 'oi': 'oi (out over in)',
          'ioi': 'ioi', 'oio': 'oio', 'other': 'other'}
PCOL = {'flood': '#0077BB', 'ebb': '#CC3311'}

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261228_pc_wind_sml_flow_ts'
Lfun.make_dir(out_dir)

# ------------------------------------------------------------------ wind: hourly, Godin, daily class
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
T = pd.DatetimeIndex(zt['t'])
tal, tcr = zt['tau'].astype(float), zt['tau_cr'].astype(float)            # along (+ up-cove), cross (+ north)
gal, gcr = zfun.lowpass(tal, f='godin'), zfun.lowpass(tcr, f='godin')
i12 = T.hour == 12
W = pd.DataFrame({'al': gal[i12], 'cr': gcr[i12]}, index=T[i12]).dropna()
W['cls'] = 'cross only'
W.loc[W.al > TTH, 'cls'] = 'up-cove'
W.loc[W.al < -TTH, 'cls'] = 'down-cove'
W.loc[(W.al.abs() <= TTH) & (W.cr.abs() <= TTH), 'cls'] = 'calm'

# ------------------------------------------------------------------ SML (daily) and flow patterns (lunar days)
S = pd.read_csv(DM / '20261228_pc_sml_drivers' / 'sml_drivers_daily.csv', index_col=0, parse_dates=True)
deep = S.index[(S[['sml_' + sn for sn in SECTS]] > DEEP).any(axis=1)]
R = pd.read_csv(DM / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['day_t0', 'day_t1', 't_peak'])
R['pattern'] = R.pattern.fillna('')
R['pat'] = np.where(R.pattern.isin(list(PATCOL)[:-1]), R.pattern, 'other')
dy = R.drop_duplicates('day').sort_values('day')
xe = np.r_[dy.day_t0.to_numpy(), dy.day_t1.to_numpy()[-1:]]                # lunar-day edges

# ------------------------------------------------------------------ window
t0 = pd.Timestamp(args.t0.replace('.', '-')) if args.t0 else T[0]
t1 = pd.Timestamp(args.t1.replace('.', '-')) if args.t1 else T[-1]
tag = '' if (args.t0 is None and args.t1 is None) else '_%s_%s' % (t0.strftime('%Y.%m.%d'), t1.strftime('%Y.%m.%d'))
w = (W.index >= t0) & (W.index <= t1)
print('%s to %s: %d days; wind class %s; %d deep-SML days'
      % (t0.date(), t1.date(), w.sum(), ', '.join('%s %.0f%%' % (c, 100 * (W.cls[w] == c).mean()) for c in WCOL),
         ((deep >= t0) & (deep <= t1)).sum()))

# ------------------------------------------------------------------ figure
plt.rcParams.update({'font.size': 10})
ROWS = [(sn, ph) for sn in SECTS for ph in PCOL]
fig = plt.figure(figsize=(15, 12), layout='constrained')
gs = fig.add_gridspec(3 + len(ROWS), 1, height_ratios=[5, 0.6, 5] + [0.7] * len(ROWS))
axa = fig.add_subplot(gs[0])
axw = fig.add_subplot(gs[1], sharex=axa)
axb = fig.add_subplot(gs[2], sharex=axa)
axs = [fig.add_subplot(gs[3 + r], sharex=axa) for r in range(len(ROWS))]

for ax in [axa, axb]:
    for d in deep:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color='#F7DFB0', lw=0, zorder=0)
    ax.grid(True, color='0.85', lw=0.6)

# a: stress
axa.plot(T, tal, color='0.75', lw=0.3, rasterized=True)
axa.plot(T, gal, color='k', lw=1.4, label='along-cove, + up-cove (toward the head)')
axa.plot(T, gcr, color='#999933', lw=1.0, label='cross-cove, + toward the north shore')
for y in [-TTH, TTH]:
    axa.axhline(y, color='k', lw=0.6, ls='--')
axa.axhline(0, color='k', lw=0.6)
a_ = np.r_[gal[(T >= t0) & (T <= t1)], gcr[(T >= t0) & (T <= t1)]]
lim = 1.15 * np.nanmax(np.abs(a_))
axa.set_ylim(-lim, lim)
axa.set_ylabel('$\\tau$ [Pa]')
axa.set_title('a  cove-mean wind stress ROMS applied (light hourly along-cove, dark Godin); dashed $\\pm$%.2f Pa' % TTH,
              loc='left', fontsize=10)
axa.legend(ncol=2, fontsize=9, loc='upper right')

# wind class strip
WK = list(WCOL)
ed = np.r_[(W.index - pd.Timedelta(hours=12)).to_numpy(), (W.index[-1:] + pd.Timedelta(hours=12)).to_numpy()]
axw.pcolormesh(ed, [0, 1], W.cls.map(WK.index).to_numpy()[None, :], cmap=ListedColormap([WCOL[k] for k in WK]),
               norm=BoundaryNorm(np.arange(-0.5, len(WK)), len(WK)), shading='flat', rasterized=True)
axw.set_yticks([])
axw.set_ylabel('wind', rotation=0, ha='right', va='center')
axw.legend([plt.Rectangle((0, 0), 1, 1, color=WCOL[k]) for k in WK], WK, ncol=4, fontsize=9,
           loc='upper left', bbox_to_anchor=(0, -0.2), frameon=False)

# b: SML depth
for sn in SECTS:
    axb.plot(S.index, S['sml_' + sn], color=CS[sn], lw=1.4, label=NAME[sn])
axb.axhline(DEEP, color='k', lw=0.8, ls='--')
sw = S[(S.index >= t0) & (S.index <= t1)]
axb.set_ylim(1.05 * np.nanmax(sw[['sml_' + sn for sn in SECTS]].to_numpy()) + 0.2, 0)
axb.set_ylabel('SML depth [m]')
axb.set_title('b  mid-channel surface mixed layer (AKs > 1e-04 connected to the top), Godin; '
              'shaded: > %.0f m at any section' % DEEP, loc='left', fontsize=10)
axb.legend(ncol=3, fontsize=9, loc='lower left')

# c: pattern strips
PK = list(PATCOL)
cmapP = ListedColormap([PATCOL[p] for p in PK])
normP = BoundaryNorm(np.arange(-0.5, len(PK)), len(PK))
for ax, (sn, ph) in zip(axs, ROWS):
    g = R[(R.sect == sn) & (R.phase == ph)].sort_values('day')
    ax.pcolormesh(xe, [0, 1], g.pat.map(PK.index).to_numpy()[None, :], cmap=cmapP, norm=normP, shading='flat', rasterized=True)
    ax.set_yticks([])
    ax.set_ylabel('%s %s' % (sn, ph), rotation=0, ha='right', va='center', color=PCOL[ph], fontsize=9, fontweight='bold')
axs[0].set_title('c  layer pattern of the cross-channel averaged flow at the peak flood / ebb of each lunar day '
                 '(surface down, i = in, o = out)', loc='left', fontsize=10)
axs[-1].legend([plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PK], [PATLAB[p] for p in PK], ncol=7, fontsize=9,
               loc='upper left', bbox_to_anchor=(0, -0.9), frameon=False)

for ax in [axa, axw, axb] + axs[:-1]:
    ax.tick_params(labelbottom=False)
loc = mdates.AutoDateLocator()
axs[-1].xaxis.set_major_locator(loc)
axs[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
axa.set_xlim(t0, t1)
fig.suptitle('%s: wind events, surface mixed layer and flow structure at the Penn Cove sections' % GTAGEX, fontsize=12)
out_fn = out_dir / ('wind_sml_flow_ts%s.png' % tag)
fig.savefig(out_fn, dpi=150, transparent=True)
plt.close(fig)
print('saved %s' % out_fn)
