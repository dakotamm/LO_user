"""
Does the lineup of the daily wind / heating with the tide go with residence time? Step 4 of
the S1 work.

RESIDENCE per release (releases at peak ebb E / peak flood F every 3rd lunar day):
  2024  pc_lj starters (pcsrc/pcmap 2024), 20261217_pc_lj_retention_vs_tef csv:
        mean_resid_all, mean_resid_bot (bottom third) [d]
  2025  whole cove landward of pc_lp (pcmap 2025), 20261007_pcmap_retention_vs_tef csv:
        mean_resid [d]
  seasons = the Penn Cove trimesters in the csvs (Dec-Mar, Apr-Jul, Aug-Nov)

LINEUP over the first WIN h after release (hourly; pc_lj model Q, + = flood; cove-mean
forcing as 20261229_pc_daily_forcing_ts.py; tau_d = along-cove stress minus its Godin):
  W_F   |Q|-weighted mean tau_d over the flood hours  [Pa]  (+ = up-cove breeze on the floods)
  W_E   |Q|-weighted mean -tau_d over the ebb hours   [Pa]  (+ = down-cove breeze on the ebbs)
        (aligned with the tide = + in both)
  H_FE  mean shflux over flood hours minus over ebb hours [W/m2] (+ = floods run in daylight)
CONTROLS over the same window: drho (sigma0 bottom - top at pc_lj, hourly) mean, Godin
  along-cove stress mean, tidal |Q| mean (the prism).
STATS per year x trimester: Pearson r of residence with each lineup metric, and the partial r
  with the three controls regressed out of both.

OUTPUT LO_output/DM_outs/20261229_pc_lineup_residence/
  lineup_residence.png   rows = residence metric, cols = W_F | W_E | H_FE; points coloured by
                         trimester, r / partial r per trimester in each panel
  lineup_residence.csv   per release metrics; stats.csv

run 20261229_pc_lineup_residence.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
WIN = 72                                   # [h] as the pcmap forcing covariates (first 3 d)
TRI = ['Dec-Mar', 'Apr-Jul', 'Aug-Nov']
TCOL = {'Dec-Mar': '#0072B2', 'Apr-Jul': '#009E73', 'Aug-Nov': '#D55E00'}
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_lineup_residence'
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ hourly series ---
C0 = np.load(DM / '20261228_pc_utide_baseline' / 'pc_lj_hourly.npz')
T = pd.DatetimeIndex(C0['T'])
Q = C0['Qb'].sum(axis=1)
drho = C0['drho']
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
assert np.array_equal(zt['t'], C0['T'])
tau = zt['tau'].astype(float)
tau_g = zfun.lowpass(tau, f='godin')
tau_d = tau - tau_g
m = xr.open_dataset(Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_mix_%s_%s.nc' % (DS0, DS1)))
assert np.array_equal(m.ocean_time.values, C0['T'])
cove = m.mask_rho.values == 1
cove[:, 31:] = False
shf = np.nanmean(m.shflux.values[:, cove], axis=1)
m.close()
it = pd.Series(np.arange(len(T)), index=T)

# ------------------------------------------------------------ releases ---
r24 = pd.read_csv(DM / '20261217_pc_lj_retention_vs_tef' / ('pc_lj_retention_vs_tef_%s_2024.csv' % GTAGEX), parse_dates=['t0'])
r25 = pd.read_csv(DM / '20261007_pcmap_retention_vs_tef' / 'pcmap_retention_vs_tef.csv', parse_dates=['t0'])
RES = [('2024', r24, 'mean_resid_all', '2024 pc_lj, all [d]'),
       ('2024', r24, 'mean_resid_bot', '2024 pc_lj, bottom third [d]'),
       ('2025', r25, 'mean_resid', '2025 whole cove (pcmap) [d]')]


def lineup(t0):
    i0 = it.get(pd.Timestamp(t0))
    if i0 is None or i0 + WIN > len(T):
        return None
    s = slice(i0, i0 + WIN)
    q, td, h = Q[s], tau_d[s], shf[s]
    f, e = q > 0, q < 0
    return {'W_F': np.sum(td[f] * q[f]) / np.sum(q[f]),
            'W_E': np.sum(-td[e] * -q[e]) / np.sum(-q[e]),
            'H_FE': h[f].mean() - h[e].mean(),
            'drho': drho[s].mean(), 'tau_godin': np.nanmean(tau_g[s]), 'absQ': np.abs(q).mean()}


L = {}
for yr, R, _, _ in RES:
    if yr in L:
        continue
    rows = []
    for _, r in R.iterrows():
        x = lineup(r.t0)
        if x is not None:
            rows.append({**r.to_dict(), **x})
    L[yr] = pd.DataFrame(rows)
pd.concat([L['2024'].assign(year=2024), L['2025'].assign(year=2025)]).to_csv(out_dir / 'lineup_residence.csv', index=False)


def partial_r(y, x, Z):
    A = np.column_stack([np.ones(len(y)), Z])
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    return np.corrcoef(ry, rx)[0, 1]


# ------------------------------------------------------------ stats + figure ---
MET = [('W_F', r'W$_F$: daily-cycle $\tau$ on floods [Pa]' + '\n(+ up-cove)'),
       ('W_E', r'W$_E$: daily-cycle $\tau$ on ebbs [Pa]' + '\n(+ down-cove)'),
       ('H_FE', 'H$_{FE}$: shflux floods - ebbs [W m$^{-2}$]')]
CTRL = ['drho', 'tau_godin', 'absQ']
stats = []
fig, axs = plt.subplots(len(RES), len(MET), figsize=(14, 12), sharex='col')
for i, (yr, _, ycol, ylab) in enumerate(RES):
    D = L[yr].dropna(subset=[ycol] + [k for k, _ in MET] + CTRL)
    for j, (xk, xlab) in enumerate(MET):
        ax = axs[i, j]
        txt = []
        for s in TRI:
            g = D[D.season == s]
            ax.scatter(g[xk], g[ycol], s=12, color=TCOL[s], alpha=0.7, lw=0, label=s)
            r = np.corrcoef(g[xk], g[ycol])[0, 1]
            pr = partial_r(g[ycol].values, g[xk].values, g[CTRL].values)
            stats.append({'residence': ycol, 'year': yr, 'season': s, 'metric': xk, 'n': len(g),
                          'r': r, 'partial_r': pr, 'metric_mean': g[xk].mean(), 'metric_std': g[xk].std()})
            txt.append('%s  r %+.2f  partial %+.2f' % (s, r, pr))
        ax.text(0.02, 0.98, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=7.5, family='monospace')
        ax.axvline(0, color='k', lw=0.5)
        ax.grid(**GRID)
        if j == 0:
            ax.set_ylabel(ylab)
        if i == len(RES) - 1:
            ax.set_xlabel(xlab)
axs[0, -1].legend(fontsize=8, frameon=False, loc='lower right')
fig.suptitle('Residence vs daily wind / heating lineup with the tide over the first %d h after release\n'
             '(partial r: drho, Godin along-cove stress and tidal |Q| over the same window removed)' % WIN, fontsize=11)
fig.tight_layout()
fig.savefig(out_dir / 'lineup_residence.png', dpi=200, transparent=True)
plt.close(fig)
S = pd.DataFrame(stats)
S.to_csv(out_dir / 'stats.csv', index=False)
pd.set_option('display.width', 200)
print(S.round(3).to_string(index=False))
print('saved', out_dir)
