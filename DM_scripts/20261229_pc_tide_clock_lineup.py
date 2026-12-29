"""
The 'lineup calendar' at pc_lj, wb1_t0_xn11abbur00, 2024-2025: every flood and ebb, the clock
hour it peaks at, and the wind and heating it gets. The daily wind / heating cycle is locked to
the sun and the tide is not, so which tides get the sea breeze and the midday heating is set by
the astronomy (S2 is solar: spring floods always peak near the same clock hours; K1 drifts once a
year against the sun: the greater flood is afternoon in summer, night in winter).

TIDES (as 20261117_pc_every_flood_ebb.py STEP 2) from the pc_lj section Q (+ = flood) in
  20261228_pc_utide_baseline/pc_lj_hourly.npz: runs of one sign, runs < MIN_RUN h absorbed into the
  run before; peak = max |Q| hour. Lunar days = 4 consecutive half-cycles F E F E tiled from the
  baseline day's first flood (2024-08-31 05:00 UTC, picks.csv); the bigger flood (ebb) of each lunar
  day is greater, the other lesser.
TIDE CLASSES of each half-cycle at its peak hour:
  spring / neap, tropic / equatorial = top / bottom third, within each calendar month, of the
  hilbert envelope of the D2 (M2 S2 N2 K2) / D1 (K1 O1 P1 Q1) tidal Q reconstructed from the
  utide fit of pc_lj Q (20261228 fits.p; mean zeroed). Same rule as 20261117 STEP 6, but on the Q
  fit itself rather than the 20261112 ubar fits at the faces.
  season = month of the peak (DJF / MAM / JJA / SON, PST).
FORCING over each half-cycle (start to end, hourly), cove means as 20261229_pc_daily_forcing_ts.py:
  tau_with   mean along-cove stress signed WITH the tide (+ = up-cove on a flood, down-cove on
             an ebb) [Pa]: total, and its daily-cycle part (hourly minus Godin), the part whose
             timing the astronomy sets
  shflux     mean surface heat flux [W/m2] (+ = heating, i.e. the tide is mostly in daylight)
  LINEUP class from the daily-cycle part: aligned > +TH_D, opposed < -TH_D, else neutral;
  the same on the total with the house TTH (0.01 Pa) printed for reference.

FIGURES  LO_output/DM_outs/20261229_pc_tide_clock_lineup/
  lineup_calendar.png  peak clock hour (PST) of every flood | ebb through 2024-25; rows coloured
                       by daily-cycle tau_with, then by shflux; filled = greater, open = lesser
  lineup_shares.png    share aligned / neutral / opposed (daily-cycle wind) and mean shflux by
                       season x spring/neap x greater/lesser, floods | ebbs
  halfcycles.csv       one row per half-cycle (start / end = first / last hour of the run, UTC)

run 20261229_pc_tide_clock_lineup.py
"""
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import utide
from scipy.signal import hilbert

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
MIN_RUN = 3                           # [h] as 20261117
TH_D = 0.005                          # [Pa] dead band on the daily-cycle part of tau_with
TTH = 0.01                            # [Pa] house wind threshold, for the total
OFF = pd.Timedelta(hours=8)           # UTC -> PST
BAND = {'D2': ['M2', 'S2', 'N2', 'K2'], 'D1': ['K1', 'O1', 'P1', 'Q1']}
SEAS = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
        6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
LCOL = {'aligned': '#D55E00', 'neutral': '0.8', 'opposed': '#0072B2'}

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_tide_clock_lineup'
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ hourly series ---
C0 = np.load(DM / '20261228_pc_utide_baseline' / 'pc_lj_hourly.npz')
T = pd.DatetimeIndex(C0['T'])
Q = C0['Qb'].sum(axis=1)                                  # + = flood
FQ = pickle.load(open(DM / '20261228_pc_utide_baseline' / 'fits.p', 'rb'))['F']['Q']
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
assert np.array_equal(zt['t'], C0['T'])
tau = zt['tau'].astype(float)
tau_d = tau - zfun.lowpass(tau, f='godin')                # daily-cycle (and faster) part
m = xr.open_dataset(Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_mix_%s_%s.nc' % (DS0, DS1)))
assert np.array_equal(m.ocean_time.values, C0['T'])
cove = m.mask_rho.values == 1
cove[:, 31:] = False
shf = np.nanmean(m.shflux.values[:, cove], axis=1)
m.close()

# ------------------------------------------------------------ half-cycles, lunar days ---
def runs(x):
    k = np.flatnonzero(np.diff(x) != 0) + 1
    return list(zip(np.r_[0, k], np.r_[k, len(x)]))


sg = np.sign(Q)
for a, b in runs(sg):
    if b - a < MIN_RUN:
        sg[a:b] = 0
sg = pd.Series(sg).replace(0, np.nan).ffill().bfill().to_numpy()
HC = runs(sg)[1:-1]
hc_sign = np.array([sg[a] for a, b in HC])
hc_pk = np.array([a + np.argmax(np.abs(Q[a:b])) for a, b in HC])
picks = pd.read_csv(DM / '20261113_pc_candidate_days' / 'picks.csv', parse_dates=['t0', 't1']).set_index('case')
hc_t0 = T[[a for a, b in HC]]
ia = np.flatnonzero((hc_t0 == picks.loc['baseline', 't0']) & (hc_sign == 1))
assert len(ia) == 1
hc_day = (np.arange(len(HC)) - ia[0]) // 4
greater = np.zeros(len(HC), dtype=bool)
for sgn in [1, -1]:
    for dd in np.unique(hc_day):
        i = np.flatnonzero((hc_day == dd) & (hc_sign == sgn))
        if len(i):
            greater[i[np.argmax(np.abs(Q[hc_pk[i]]))]] = True

# ------------------------------------------------------------ tide classes ---
env = {}
for b, cons in BAND.items():
    c = pickle.loads(pickle.dumps(FQ))
    c['mean'] = 0.0
    env[b] = pd.Series(np.abs(hilbert(utide.reconstruct(T, c, constit=cons, verbose=False).h)), index=T)


def tercile(e, hi_lab, lo_lab):
    cl = pd.Series('mid', index=e.index)
    for _, g in e.groupby([e.index.year, e.index.month]):
        lo, hi = g.quantile([1 / 3, 2 / 3])
        cl[g.index[g >= hi]] = hi_lab
        cl[g.index[g <= lo]] = lo_lab
    return cl


SN = tercile(env['D2'], 'spring', 'neap')
TE = tercile(env['D1'], 'tropic', 'equatorial')

# ------------------------------------------------------------ per half-cycle table ---
rows = []
for n, (a, b) in enumerate(HC):
    pk = hc_pk[n]
    s = hc_sign[n]
    tp = T[pk] - OFF
    rows.append({'t_peak_utc': T[pk], 't_start_utc': T[a], 't_end_utc': T[b - 1], 'phase': 'flood' if s > 0 else 'ebb',
                 'gl': 'greater' if greater[n] else 'lesser', 'lunar_day': hc_day[n],
                 'peak_hour_pst': tp.hour, 'season': SEAS[tp.month], 'Q_peak': Q[pk], 'dur_h': b - a,
                 'sn': SN.iloc[pk], 'te': TE.iloc[pk],
                 'tau_with': s * np.mean(tau[a:b]), 'tau_with_d': s * np.nanmean(tau_d[a:b]),
                 'shflux': np.mean(shf[a:b])})
D = pd.DataFrame(rows)
D = D[np.isfinite(D['tau_with_d'])]                       # Godin edge hours
D['lineup'] = np.where(D['tau_with_d'] > TH_D, 'aligned', np.where(D['tau_with_d'] < -TH_D, 'opposed', 'neutral'))
D['lineup_tot'] = np.where(D['tau_with'] > TTH, 'aligned', np.where(D['tau_with'] < -TTH, 'opposed', 'neutral'))
D.to_csv(out_dir / 'halfcycles.csv', index=False)
print('%d half-cycles (%d floods, %d ebbs)' % (len(D), (D.phase == 'flood').sum(), (D.phase == 'ebb').sum()))

# ------------------------------------------------------------ numbers ---
SORD = ['DJF', 'MAM', 'JJA', 'SON']
print('\nmedian peak hour PST [IQR]; share aligned / opposed (daily-cycle wind, |%.3f| Pa); '
      'aligned / opposed on the total (|%.2f| Pa); mean shflux' % (TH_D, TTH))
for ph in ['flood', 'ebb']:
    for s in SORD:
        for sn in ['spring', 'neap']:
            for gl in ['greater', 'lesser']:
                g = D[(D.phase == ph) & (D.season == s) & (D.sn == sn) & (D.gl == gl)]
                if len(g) < 3:
                    continue
                q = np.percentile(g.peak_hour_pst, [25, 50, 75])
                print('  %-5s %s %-6s %-7s n %3d  hr %4.1f [%4.1f-%4.1f]  d: %3.0f%% / %3.0f%%  tot: %3.0f%% / %3.0f%%  shf %+5.0f'
                      % (ph, s, sn, gl, len(g), q[1], q[0], q[2], 100 * (g.lineup == 'aligned').mean(),
                         100 * (g.lineup == 'opposed').mean(), 100 * (g.lineup_tot == 'aligned').mean(),
                         100 * (g.lineup_tot == 'opposed').mean(), g.shflux.mean()))

# ------------------------------------------------------------ figure 1: calendar ---
fig, axs = plt.subplots(2, 2, figsize=(15, 9), sharex=True, sharey=True)
lim_t = np.nanpercentile(np.abs(D.tau_with_d), 95)
lim_q = np.nanpercentile(np.abs(D.shflux), 95)
for j, ph in enumerate(['flood', 'ebb']):
    for i, (var, cmap, lim, lab) in enumerate([('tau_with_d', 'RdBu_r', lim_t, r'daily-cycle $\tau$ with the tide [Pa]' + '\n(red = aligned, blue = opposed)'),
                                               ('shflux', 'RdBu_r', lim_q, 'shflux over the half-cycle [W m$^{-2}$]')]):
        ax = axs[i, j]
        for gl, mk in [('lesser', 'o'), ('greater', 'o')]:
            g = D[(D.phase == ph) & (D.gl == gl)]
            tt = (g.t_peak_utc - OFF).values
            if gl == 'greater':
                sc = ax.scatter(tt, g.peak_hour_pst, c=g[var], s=14, cmap=cmap, vmin=-lim, vmax=lim, lw=0, zorder=3)
            else:
                ax.scatter(tt, g.peak_hour_pst, s=14, facecolors='none', edgecolors=plt.get_cmap(cmap)((g[var] + lim) / (2 * lim)),
                           lw=0.8, zorder=2)
        ax.set_ylim(-0.5, 23.5)
        ax.set_yticks([0, 6, 12, 18])
        ax.grid(**GRID)
        if j == 0:
            ax.set_ylabel('peak hour [PST]')
        else:
            fig.colorbar(sc, ax=axs[i, :], pad=0.01, label=lab)
        ax.set_title('%ss: filled = greater, open = lesser' % ph, fontsize=10, loc='left')
for ax in axs[-1]:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
fig.suptitle('pc_lj: clock hour of every flood / ebb peak, and the wind / heating it gets, %s 2024-25' % GTAGEX)
fig.savefig(out_dir / 'lineup_calendar.png', dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------ figure 2: shares ---
CATS = [(s, sn, gl) for s in SORD for sn in ['spring', 'neap'] for gl in ['greater', 'lesser']]
xl = ['%s\n%s\n%s' % (s, sn[0].upper() + sn[1:], 'G' if gl == 'greater' else 'L') for s, sn, gl in CATS]
x = np.arange(len(CATS)) + np.repeat(np.arange(4), 4) * 0.6
fig, axs = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
for j, ph in enumerate(['flood', 'ebb']):
    ax, bx = axs[0, j], axs[1, j]
    bot = np.zeros(len(CATS))
    for lc in ['aligned', 'neutral', 'opposed']:
        sh = []
        for s, sn, gl in CATS:
            g = D[(D.phase == ph) & (D.season == s) & (D.sn == sn) & (D.gl == gl)]
            sh.append(100 * (g.lineup == lc).mean() if len(g) else np.nan)
        ax.bar(x, sh, 0.8, bottom=bot, color=LCOL[lc], label=lc)
        bot += np.nan_to_num(sh)
    ax.set_ylim(0, 100)
    ax.set_ylabel('share of %ss [%%]' % ph)
    ax.set_title('%ss: daily-cycle wind with the tide (|%.3f| Pa dead band)' % (ph, TH_D), fontsize=10, loc='left')
    ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper right')
    mq = [D[(D.phase == ph) & (D.season == s) & (D.sn == sn) & (D.gl == gl)].shflux.mean() for s, sn, gl in CATS]
    bx.bar(x, mq, 0.8, color=['#D55E00' if v > 0 else '#0072B2' for v in mq])
    bx.axhline(0, color='k', lw=0.6)
    bx.set_ylabel('mean shflux [W m$^{-2}$]')
    bx.set_title('%ss: heating over the half-cycle' % ph, fontsize=10, loc='left')
    bx.set_xticks(x)
    bx.set_xticklabels(xl, fontsize=7)
    for a in (ax, bx):
        a.grid(axis='y', **GRID)
fig.suptitle('pc_lj tides by season x spring/neap x greater (G) / lesser (L), 2024-25')
fig.tight_layout()
fig.savefig(out_dir / 'lineup_shares.png', dpi=200, transparent=True)
plt.close(fig)
print('saved', out_dir)
