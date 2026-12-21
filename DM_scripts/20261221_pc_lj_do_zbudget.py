"""
Penn Cove west of Lovejoy: DO budget of the water BELOW A FIXED DEPTH Z.
Terms from the apogee run 20261221_pc_lj_do_zbudget_terms.py (zterms_*.nc);
lateral flux through pc_lj below Z from extractions_avg (Mac).

    d/dt int_{z<-Z} DO dV = F_lat + photosynthesis + consumption(wc) + SOD + F_vert

  storage   O2 content below Z (hour means), centred difference onto the hh:30 clock
  F_lat     -sum q * f * oxygen at pc_lj, f = fraction of each face cell below -Z
            (face z_w from -h + cumsum DZ, hour means)
  bgc       fennel.h terms below Z; SOD where h > Z; air-sea = 0
  F_vert    residual: everything crossing z = -Z (vertical advection + mixing) plus
            this layer's share of the closure error
  volume    the layer below a fixed z hardly changes, so Q_lat is returned across z = -Z
            as W = dV/dt - Q_lat (+ = downward)

Also: layer-mean DO, DO above Z, and the DO of water entering below Z at pc_lj
(Eulerian sign split per face cell, Fin/Qin after Godin filtering).
Everything Godin filtered, sampled daily at 12:30; monthly = mean of daily samples.
A summary figure compares all Z.

OUTPUT DM_outs/20261221_pc_lj_do_zbudget/Z<Z>m/ and summary_allZ.png
run 20261221_pc_lj_do_zbudget.py -Z 10
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

parser = argparse.ArgumentParser()
parser.add_argument('-Z', type=float, default=10.0)
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
SGN = -1
DT = 3600.0
K = 86400 / 1e6
MGL = 32 / 1000
Ldir = Lfun.Lstart(gridname='wb1')
root = Ldir['LOo'] / 'DM_outs'
out_root = root / '20261221_pc_lj_do_zbudget'
COL = {'storage': 'k', 'lat': '#3b6fb6', 'photo': '#7a0f3a', 'cons_wc': '#f4a6c6',
       'SOD': '#c2185b', 'vert': '#e69f00', 'phys': '#2a9d8f'}
terms = ['storage', 'lat', 'photo', 'cons_wc', 'SOD', 'vert']


def lp(x):
    return zfun.lowpass(x, f='godin')


# ------------------------------------------------------------------ load
zt = xr.open_dataset(root / '20261221_pc_lj_do_zbudget_terms' / GTAGEX / ('zterms_' + DSTR + '.nc'))
th = pd.to_datetime(zt.time.values)
ZLIST = zt.Z.values
ex = xr.open_dataset(Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('extractions_avg_' + DSTR) / 'pc_lj.nc')
assert (pd.to_datetime(ex.time.values) == th).all(), 'extraction and zterms clocks differ'
q = SGN * ex.q.values                       # (t, z, p) into the cove
ox = ex.oxygen.values.astype(float)
DZ = ex.DZ.values
zw = -ex.h.values[None, None, :] + np.concatenate(
    [np.zeros((len(th), 1, DZ.shape[2])), np.cumsum(DZ, axis=1)], axis=1)   # (t, z+1, p)
ex.close()
d1 = pd.read_pickle(root / '20261218_pc_lj_do_budget' / 'daily_terms.p')
pos = pd.Series(np.arange(len(th)), index=th).reindex(d1.index).to_numpy().astype(int)


def budget(Z):
    """Daily (Godin, 12:30) budget below Z, kmol/d terms + DO in mg/L."""
    iz = int(np.argmin(np.abs(ZLIST - Z)))
    s = zt.isel(Z=iz)
    zcut = 1e9 if Z == 0 else -Z
    f = np.clip((zcut - zw[:, :-1, :]) / DZ, 0, 1)
    qf = q * f
    h = {'storage': np.gradient(s.O2.values, DT), 'dVdt': np.gradient(s.V.values, DT),
         'lat': np.nansum(qf * ox, axis=(1, 2)), 'Qlat': np.nansum(qf, axis=(1, 2)),
         'Fin': np.nansum(np.where(qf > 0, qf * ox, 0), axis=(1, 2)),
         'Qin': np.nansum(np.where(qf > 0, qf, 0), axis=(1, 2)),
         'photo': (s.P_new + s.P_reg).values, 'cons_wc': (s.Nit + s.Rem).values,
         'SOD': s.SOD.values, 'Air': s.Air.values, 'O2': s.O2.values, 'V': s.V.values,
         'O2_all': zt.O2.isel(Z=0).values, 'V_all': zt.V.isel(Z=0).values}
    d = pd.DataFrame({k: lp(v)[pos] for k, v in h.items()}, index=d1.index).dropna()
    d['vert'] = d.storage - d.lat - d.photo - d.cons_wc - d.SOD - d.Air
    d['phys'] = d.lat + d.vert
    d['W'] = d.dVdt - d.Qlat
    d['DO'] = d.O2 / d.V * MGL
    d['DO_above'] = (d.O2_all - d.O2) / (d.V_all - d.V) * MGL
    d['DO_in'] = d.Fin / d.Qin * MGL
    for c in terms + ['phys', 'Air']:
        d[c + '_k'] = d[c] * K
    return d


# ------------------------------------------------------------------ check Z = 0 against the whole-volume budget
d0 = budget(0.0)
dc = pd.read_csv(root / '20261221_pc_lj_do_budget_closure' / 'daily_terms.csv', index_col=0, parse_dates=True)
j = d0.index.intersection(dc.index)
print('Z = 0 vs whole-volume closure: lateral rms diff %.2f kmol/d, offline terms rms diff %.2f kmol/d'
      % (np.sqrt(((d0.loc[j, 'lat_k'] - dc.loc[j, 'exch'])**2).mean()),
         np.sqrt(((d0.loc[j, ['photo_k', 'cons_wc_k', 'SOD_k', 'Air_k']].sum(axis=1)
                   - dc.loc[j, 'bgc_sum'])**2).mean())))

# ------------------------------------------------------------------ the chosen Z
Z = args.Z
d = budget(Z)
out_dir = out_root / ('Z%02dm' % Z)
out_dir.mkdir(parents=True, exist_ok=True)
Vm = d.V.mean()
print('\nBELOW %g m: %.4f km3 (%.0f%% of the volume west of pc_lj)' % (Z, Vm / 1e9, 100 * Vm / d.V_all.mean()))
print('volume: dV/dt std %.2f m3/s; Q_lat mean %.2f std %.1f; W mean %.2f std %.1f m3/s'
      % (d.dVdt.std(), d.Qlat.mean(), d.Qlat.std(), d.W.mean(), d.W.std()))
print('corr(lat, vert) daily %.3f; std lat %.0f, vert %.0f, lat+vert %.0f kmol/d'
      % (np.corrcoef(d.lat, d.vert)[0, 1], d.lat_k.std(), d.vert_k.std(), d.phys_k.std()))
lab = {'storage': r'$\partial_t\int DO\,dV$', 'lat': 'lateral exchange (pc_lj)',
       'photo': 'photosynthesis', 'cons_wc': 'consumption: water column',
       'SOD': 'consumption: sediment', 'vert': 'vertical across z = -%g m (residual)' % Z,
       'phys': 'lateral + vertical'}
tk = [c + '_k' for c in terms]
tab = pd.DataFrame({'kmol/d': d[tk].mean().values,
                    'mmol m-3 d-1': (d[terms].mean() * 86400 / Vm).values,
                    'std kmol/d': d[tk].std().values}, index=terms)
print('\nRECORD MEANS below %g m (+ = gain)' % Z)
print(tab.to_string(float_format=lambda x: '%9.2f' % x))

mo = d[tk + ['phys_k']].resample('MS').mean()
mo.columns = terms + ['phys']
mo['DO'] = d.DO.resample('MS').mean()
mo['DO_above'] = d.DO_above.resample('MS').mean()
mo['DO_in'] = d.Fin.resample('MS').sum() / d.Qin.resample('MS').sum() * MGL
mo.index = mo.index.strftime('%Y-%m')
print('\nMONTHLY (terms kmol O2/d; DO mg/L)')
print(mo.to_string(float_format=lambda x: '%7.1f' % x))
print('monthly corr DO vs DO_in %.3f, vs DO_above %.3f'
      % (np.corrcoef(mo.DO, mo.DO_in)[0, 1], np.corrcoef(mo.DO, mo.DO_above)[0, 1]))
mo.to_csv(out_dir / 'monthly_terms.csv')
d.to_csv(out_dir / 'daily_terms.csv')
tab.to_csv(out_dir / 'record_means.csv')

# ------------------------------------------------------------------ fig 1: daily
fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1.6]})
a = axs[0]
a.plot(d.index, d.DO_above, color='0.6', lw=1, label='above %g m' % Z)
a.plot(d.index, d.DO, color='k', lw=1.3, label='below %g m' % Z)
a.plot(d.index, d.DO_in, color=COL['lat'], lw=0.9, label='inflow below %g m at pc_lj' % Z)
a.axhline(2, color='crimson', lw=0.8, ls='--')
a.set_ylabel('DO [mg/L], tidally averaged')
a.set_title('Penn Cove west of Lovejoy, water below %g m (%.0f%% of the volume)'
            % (Z, 100 * Vm / d.V_all.mean()))
a = axs[1]
show = ['storage', 'photo', 'cons_wc', 'SOD', 'phys'] if np.corrcoef(d.lat, d.vert)[0, 1] < -0.9 \
    else ['storage', 'lat', 'vert', 'photo', 'cons_wc', 'SOD']
for c in show:
    a.plot(d.index, d[c + '_k'].rolling(7, center=True).mean(), color=COL[c],
           lw=1.4 if c == 'storage' else 1, label=lab[c])
a.set_ylabel(r'kmol O$_2$ d$^{-1}$ (7-day mean)')
for a in axs:
    a.axhline(0, color='k', lw=0.5)
    a.legend(loc='upper left', fontsize=8, ncol=3)
    a.grid(True, alpha=0.3)
axs[-1].set_xlim(d.index[0], d.index[-1])
fig.tight_layout()
fig.savefig(out_dir / 'zbudget_timeseries.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 2: monthly
x = np.arange(len(mo))
w = 0.8 / len(terms)
fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1.8]})
a = axs[0]
a.plot(x, mo.DO_above, 'o-', color='0.6', label='above %g m' % Z)
a.plot(x, mo.DO, 'o-', color='k', label='below %g m' % Z)
a.plot(x, mo.DO_in, 's-', color=COL['lat'], ms=4, label='inflow below %g m at pc_lj' % Z)
a.axhline(2, color='crimson', lw=0.8, ls='--')
a.set_ylabel('DO [mg/L]')
a.legend(fontsize=8, ncol=3, loc='lower left')
a.set_title('Penn Cove west of Lovejoy: DO budget below %g m, monthly' % Z)
a = axs[1]
for n, c in enumerate(terms):
    a.bar(x + (n - (len(terms) - 1) / 2) * w, mo[c], w, color=COL[c], label=lab[c])
a.axhline(0, color='k', lw=0.6)
a.set_ylabel(r'kmol O$_2$ d$^{-1}$')
a.legend(fontsize=8, ncol=3, loc='upper left')
for a in axs:
    a.grid(True, axis='y', alpha=0.3)
axs[1].set_xticks(x)
axs[1].set_xticklabels(mo.index, rotation=90, fontsize=8)
fig.tight_layout()
fig.savefig(out_dir / 'zbudget_monthly.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 3: all Z, record means per unit volume
rows = []
for Zi in ZLIST[ZLIST > 0]:
    di = budget(Zi)
    Vi = di.V.mean()
    r = {c: di[c].mean() * 86400 / Vi for c in terms + ['phys']}
    r.update({'Z': Zi, 'Vfrac': Vi / di.V_all.mean(), 'DOmin_month': di.DO.resample('MS').mean().min(),
              'r_DO_DOin': np.corrcoef(di.DO, di.DO_in)[0, 1], 'r_lat_vert': np.corrcoef(di.lat, di.vert)[0, 1]})
    rows.append(r)
sz = pd.DataFrame(rows).set_index('Z')
print('\nALL Z (terms mmol m-3 d-1, record means)')
print(sz.to_string(float_format=lambda x: '%8.2f' % x))
sz.to_csv(out_root / 'summary_allZ.csv')
fig, ax = plt.subplots(figsize=(8, 4.5))
for c in ['photo', 'cons_wc', 'SOD', 'phys', 'lat', 'vert']:
    ax.plot(sz.index, sz[c], 'o-', color=COL[c], label=lab[c].replace(' across z = -%g m' % Z, ''))
ax.axhline(0, color='k', lw=0.5)
ax.set_xlabel('Z [m]: budget for water below this depth')
ax.set_ylabel(r'mmol O$_2$ m$^{-3}$ d$^{-1}$ (2024-25 mean)')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out_root / 'summary_allZ.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
