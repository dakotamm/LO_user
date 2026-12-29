"""
Does the exchange INTO Penn Cove change between high / moderate / low river flow?  Eulerian and TEF Qin at
pc_lp (mouth) and pc_lj, by the flow-threshold seasons of flow_seasons.py.  Mac only, wb1_t0_xn11abbur00 2024-2025.

Qin, + INTO the cove
  Eulerian  Godin-filter q in every (z, p) cell of extractions_avg (hour-mean Huon), sample at 12:30, add up the
            cells whose residual is inflowing (the 20260921 'cell' sign split, a GROSS measure: it keeps the lateral
            lobe and the layered exchange, nothing cancels)
  TEF       bulk_avg (salinity-sorted Lorenz layers, 12:30 daily) collapsed to two layers (xfun.two_layer), a NET
            measure.  Caveat [[pc-tef-frozen-floor]]: at pc_lp a frozen field with zero true exchange still gives
            TEF Qin 316 of the real 358 m3/s (record mean), so read TEF class differences, not magnitudes.
Per flow class: mean, raw; after removing a daily regression on the Saratoga-head along / cross stress
  (rotated as 20261229_pc_lobe_wind.py); and calm days only (|tau| <= 0.01 Pa).  High - low tested with a t-test
  whose sample sizes are cut by the lag-1 autocorrelation (n_eff = n (1 - r1) / (1 + r1)).

OUTPUT LO_output/DM_outs/20261229_pc_Qin_flowclass/
run 20261229_pc_Qin_flowclass.py
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from lo_tools import Lfun, zfun
from flow_seasons import flow_seasons, FS_ORDER, FS_COL

_spec = importlib.util.spec_from_file_location('exchange_fun', Path(__file__).parent / '20260916_exchange_fun.py')
xfun = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xfun)

GTAGEX = 'wb1_t0_xn11abbur00'
Ldir = Lfun.Lstart(gridname='wb1')
tef_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_Qin_flowclass'
out_dir.mkdir(parents=True, exist_ok=True)
SECTS = ['pc_lp', 'pc_lj']

# ------------------------------------------------------------------ daily table
DD = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)
DF = pd.DataFrame(index=DD.index)
b = np.deg2rad(329.12)                                      # SP-head stress major axis (20261229_pc_lobe_wind.py)
DF['ta'] = DD.tau_ew * np.sin(b) + DD.tau_ns * np.cos(b)
DF['tx'] = DD.tau_ew * np.sin(b + np.pi / 2) + DD.tau_ns * np.cos(b + np.pi / 2)
FC, _, THR = flow_seasons()
DF['fc'] = FC.reindex(DF.index).to_numpy()
for sn in SECTS:
    X = xr.open_dataset(tef_dir / 'extractions_avg_2024.01.01_2025.12.31' / ('%s.nc' % sn))
    TH = pd.DatetimeIndex(X.time.values)
    q = xfun.INFLOW_SIGN[sn] * X.q.values
    q = zfun.lowpass(np.where(np.isfinite(q), q, 0.0), f='godin')
    s = pd.Series(np.where(q > 0, q, 0.0).sum((1, 2)), index=TH.normalize())[TH.hour == 12]
    DF[sn + '_Qin_eul'] = s.reindex(DF.index).to_numpy()
    B = xr.open_dataset(tef_dir / 'bulk_avg_2024.01.01_2025.12.31' / ('%s.nc' % sn))
    two = xfun.two_layer(xfun.INFLOW_SIGN[sn] * B.q.to_numpy(), B.salt.to_numpy())
    DF[sn + '_Qin_tef'] = pd.Series(two['Qin'], index=pd.DatetimeIndex(B.time.values).normalize()).reindex(DF.index).to_numpy()
DF.to_csv(out_dir / 'daily_Qin.csv')

# ------------------------------------------------------------------ class statistics
CALM = np.hypot(DF.ta, DF.tx) <= 0.01
VARS = [(sn + '_Qin_' + m, '%s %s Qin' % (sn, {'eul': 'Eulerian', 'tef': 'TEF'}[m])) for sn in SECTS for m in ['eul', 'tef']]
rows = []
for v, lab in VARS:
    ok = DF[v].notna()
    Xr = np.column_stack([DF.ta, DF.tx, np.ones(len(DF))])[ok]
    k = np.linalg.lstsq(Xr, DF[v][ok], rcond=None)[0]
    DF[v + '_w'] = np.nan
    DF.loc[ok, v + '_w'] = DF[v][ok] - Xr[:, :2] @ k[:2]
    for ver, col, sub in [('raw', v, np.ones(len(DF), bool)), ('wind removed', v + '_w', np.ones(len(DF), bool)), ('calm days', v, CALM.to_numpy())]:
        r1 = DF[col].autocorr(1)
        m = {}
        for cl in FS_ORDER:
            x = DF.loc[(DF.fc == cl).to_numpy() & sub, col].dropna()
            ne = len(x) * (1 - r1) / (1 + r1)
            m[cl] = (x.mean(), x.std() / np.sqrt(ne), ne, len(x))
        d = m['high flow'][0] - m['low flow'][0]
        se = np.hypot(m['high flow'][1], m['low flow'][1])
        p = 2 * stats.t.sf(abs(d / se), max(min(m['high flow'][2], m['low flow'][2]) - 1, 1))
        rows.append({'var': v, 'label': lab, 'version': ver, **{cl: m[cl][0] for cl in FS_ORDER},
                     **{'se_' + cl: m[cl][1] for cl in FS_ORDER}, **{'n_' + cl: m[cl][3] for cl in FS_ORDER},
                     'high_minus_low': d, 'pct_of_mean': 100 * d / DF[v].mean(), 'p': p})
ST = pd.DataFrame(rows)
ST.to_csv(out_dir / 'Qin_by_flowclass.csv', index=False)

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(16, 8), layout='constrained')
gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 1, 1])
for i, sn in enumerate(SECTS):
    ax = fig.add_subplot(gs[i, 0])
    for d, cl in DF.fc.items():
        ax.axvspan(d, d + pd.Timedelta(days=1), color=1 - 0.18 * (1 - np.array(matplotlib.colors.to_rgb(FS_COL[cl]))), lw=0, zorder=0)
    for m, c_, lab in [('eul', 'k', 'Eulerian (cell sign split)'), ('tef', '#CC79A7', 'TEF (salinity)')]:
        y = DF[sn + '_Qin_' + m]
        ax.plot(DF.index, y, c=c_, lw=0.5, alpha=0.5)
        ax.plot(DF.index, y.rolling(30, center=True, min_periods=10).mean(), c=c_, lw=2, label=lab + ', 30-d mean')
    ax.set_ylim(bottom=0)
    ax.set_ylabel('%s Qin, + into cove [m3/s]' % sn)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper left')
    ax.set_xlim(pd.Timestamp(2024, 1, 1), pd.Timestamp(2026, 1, 1))
    if i == 0:
        ax.set_title('shading = flow class (high blue, moderate green, low red; 3-river 30-d mean split at %.0f / %.0f m3/s)' % tuple(THR), fontsize=9)
    for j, m in enumerate(['eul', 'tef']):
        ax = fig.add_subplot(gs[i, 1 + j])
        v = sn + '_Qin_' + m
        for g, ver in enumerate(['raw', 'wind removed', 'calm days']):
            r = ST[(ST['var'] == v) & (ST.version == ver)].iloc[0]
            for k_, cl in enumerate(FS_ORDER):
                xx = g * 4 + k_
                ax.bar(xx, r[cl], 0.9, color=FS_COL[cl], edgecolor='k', lw=0.3, hatch='//' if ver == 'calm days' else None,
                       alpha=1 if ver == 'raw' else 0.7)
                ax.errorbar(xx, r[cl], 2 * r['se_' + cl], c='k', lw=0.8, capsize=2)
            ax.annotate('H-L %+.0f\n%s' % (r.high_minus_low, 'p<0.01' if r.p < 0.01 else 'p=%.2f' % r.p), (g * 4 + 1, 1.0), xycoords=('data', 'axes fraction'),
                        ha='center', va='top', fontsize=7.5, fontweight='bold' if r.p < 0.05 else 'normal')
        ax.set_xticks([1, 5, 9], ['raw', 'wind\nremoved', 'calm\ndays'], fontsize=8)
        lo_ = ST[ST['var'] == v][FS_ORDER].to_numpy()
        ax.set_ylim(0, np.nanmax(lo_) * 1.25)
        ax.grid(axis='y', alpha=0.3)
        ax.set_title('%s %s Qin (+-2 SE, n_eff)' % (sn, {'eul': 'Eulerian', 'tef': 'TEF'}[m]), fontsize=9)
fig.savefig(out_dir / 'Qin_by_flowclass.png', dpi=200, transparent=True)
plt.close(fig)

with pd.option_context('display.width', 250, 'display.precision', 2):
    print(ST[['label', 'version'] + FS_ORDER + ['high_minus_low', 'pct_of_mean', 'p']].to_string(index=False))
print('saved to', out_dir)
