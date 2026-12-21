"""
Penn Cove west of Lovejoy: DO budget of the BOTTOM THIRD (s-levels 0-6).
Follows the whole-volume budget (20261218_pc_lj_do_budget.py, 20261218_pc_lj_do_bgc_terms.py,
20261221_pc_lj_do_budget_closure.py).

LAYER  s_rho 0..KB-1 with KB = 7. Its top surface (w-level 7) sits at 65-70% of the
local depth in every cove cell and the layer holds 33% of the volume. The same
s-levels at pc_lj give the lateral flux, so the control volume is one closed
s-coordinate box.

    d/dt int_bot DO dV = F_lat + photosynthesis + consumption(wc) + SOD + F_vert

  storage     from the step-2 hour-mean layer content O2_k (ocean_avg), centred
              difference onto the hh:30 flux clock
  F_lat       -sum_{k<KB} q*oxygen at pc_lj (extractions_avg, hour means)
  bgc terms   step-2 per-level sums for k<KB; SOD is all bottom; air-sea = 0
  F_vert      residual = everything crossing the layer's top surface (vertical
              advection + mixing from the upper two thirds), plus whatever closure
              error belongs to this layer (whole-volume error -12 kmol/d)
  volume      dV/dt = Q_lat + W, W = volume flux down across the layer top

Also: layer-mean DO, and the DO of the water entering the layer laterally
(Eulerian sign split per pc_lj cell, Fin/Qin after Godin filtering).

All terms are Godin filtered and sampled daily at 12:30.
OUTPUT DM_outs/20261221_pc_lj_do_bottom_budget/
run 20261221_pc_lj_do_bottom_budget.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
KB = 7                                     # bottom third = s_rho 0..6
SGN = -1                                   # + pc_lj transport leaves the cove
DT = 3600.0
K = 86400 / 1e6                            # mmol/s -> kmol/d
MGL = 32 / 1000                            # mmol/m3 -> mg/L

Ldir = Lfun.Lstart(gridname='wb1')
root = Ldir['LOo'] / 'DM_outs'
out_dir = root / '20261221_pc_lj_do_bottom_budget'
out_dir.mkdir(parents=True, exist_ok=True)
COL = {'storage': 'k', 'lat': '#3b6fb6', 'photo': '#7a0f3a', 'cons_wc': '#f4a6c6',
       'SOD': '#c2185b', 'vert': '#e69f00'}


def lp(x):
    return zfun.lowpass(x, f='godin')


# ------------------------------------------------------------------ load
bg = xr.open_dataset(root / '20261218_pc_lj_do_bgc_terms' / GTAGEX / ('bgc_terms_' + DSTR + '.nc'))
th = pd.to_datetime(bg.time.values)
Ok = bg.O2_k.values                        # (t, k) mmol, hour means
Vk = bg.V_k.values
bio = {n: bg[n + '_k'].values for n in ['P_new', 'P_reg', 'Nit', 'Rem']}
SOD_h = bg.SOD.values
bg.close()

ex = xr.open_dataset(Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('extractions_avg_' + DSTR) / 'pc_lj.nc')
assert (pd.to_datetime(ex.time.values) == th).all(), 'extraction and bgc clocks differ'
q = SGN * ex.q.values                      # (t, z, p) m3/s into the cove
ox = ex.oxygen.values.astype(float)
ex.close()

d1 = pd.read_pickle(root / '20261218_pc_lj_do_budget' / 'daily_terms.p')   # his-based, for a check
pos = pd.Series(np.arange(len(th)), index=th).reindex(d1.index).to_numpy().astype(int)


def ddt(x):
    """Rate on the hh:30 clock from hour-mean content (centred difference)."""
    return np.gradient(x, DT)


# ------------------------------------------------------------------ check the storage method on the whole column
chk = lp(ddt(Ok.sum(axis=1)))[pos]
ok = np.isfinite(chk) & np.isfinite(d1.dOdt.values)
print('storage from hour-mean content vs his snapshots (whole volume, daily): '
      'corr %.4f, rms diff %.1f kmol/d (std %.1f)'
      % (np.corrcoef(chk[ok], d1.dOdt.values[ok])[0, 1],
         np.sqrt(np.mean((chk[ok] - d1.dOdt.values[ok])**2)) * K, np.std(d1.dOdt.values[ok]) * K))

# ------------------------------------------------------------------ bottom-third hourly terms
Ob, Vb = Ok[:, :KB].sum(axis=1), Vk[:, :KB].sum(axis=1)
qb, ob = q[:, :KB, :], ox[:, :KB, :]
h = {'storage': ddt(Ob), 'dVdt': ddt(Vb),
     'lat': np.nansum(qb * ob, axis=(1, 2)), 'Qlat': np.nansum(qb, axis=(1, 2)),
     'Fin': np.nansum(np.where(qb > 0, qb * ob, 0), axis=(1, 2)),
     'Qin': np.nansum(np.where(qb > 0, qb, 0), axis=(1, 2)),
     'photo': (bio['P_new'] + bio['P_reg'])[:, :KB].sum(axis=1),
     'cons_wc': (bio['Nit'] + bio['Rem'])[:, :KB].sum(axis=1),
     'SOD': SOD_h, 'O2': Ob, 'V': Vb,
     'O2_top': Ok[:, KB:].sum(axis=1), 'V_top': Vk[:, KB:].sum(axis=1)}
d = pd.DataFrame({k: lp(v)[pos] for k, v in h.items()}, index=d1.index).dropna()
d['vert'] = d.storage - d.lat - d.photo - d.cons_wc - d.SOD
d['W'] = d.dVdt - d.Qlat
d['DO_bot'] = d.O2 / d.V * MGL
d['DO_top'] = d.O2_top / d.V_top * MGL
d['DO_in'] = d.Fin / d.Qin * MGL
Vm = d.V.mean()
print('bottom third: %.4f km3 (%.0f%% of the volume west of pc_lj)'
      % (Vm / 1e9, 100 * Vm / (d.V + d.V_top).mean()))
print('volume: W (down across the layer top) mean %.2f, std %.2f m3/s; Q_lat mean %.2f std %.2f'
      % (d.W.mean(), d.W.std(), d.Qlat.mean(), d.Qlat.std()))

terms = ['storage', 'lat', 'photo', 'cons_wc', 'SOD', 'vert']
lab = {'storage': r'$\partial_t\int_{bot} DO\,dV$', 'lat': 'lateral exchange (pc_lj)',
       'photo': 'photosynthesis', 'cons_wc': 'consumption: water column',
       'SOD': 'consumption: sediment', 'vert': 'vertical supply (residual)'}
dk = d[terms] * K
tab = pd.DataFrame({'kmol/d': dk.mean(), 'mmol m-3 d-1': d[terms].mean() * 86400 / Vm,
                    'std kmol/d': dk.std()})
print('corr(lat, vert) daily %.3f; std lat %.0f, vert %.0f, lat+vert %.0f kmol/d'
      % (np.corrcoef(d.lat, d.vert)[0, 1], dk.lat.std(), dk.vert.std(), (dk.lat + dk.vert).std()))
print('\nRECORD MEANS, bottom third (+ = gain)')
print(tab.to_string(float_format=lambda x: '%9.2f' % x))

mo = dk.resample('MS').mean()
mo['DO_bot'] = d.DO_bot.resample('MS').mean()
mo['DO_bot_min'] = d.DO_bot.resample('MS').min()
mo['DO_top'] = d.DO_top.resample('MS').mean()
mo['DO_in'] = (d.Fin.resample('MS').sum() / d.Qin.resample('MS').sum()) * MGL
mo['Qin'] = d.Qin.resample('MS').mean()
mo.index = mo.index.strftime('%Y-%m')
print('\nMONTHLY (terms kmol O2/d; DO mg/L; Qin m3/s)')
print(mo.to_string(float_format=lambda x: '%7.1f' % x))
mo.to_csv(out_dir / 'monthly_terms.csv')
d.to_csv(out_dir / 'daily_terms.csv')
tab.to_csv(out_dir / 'record_means.csv')

# ------------------------------------------------------------------ fig 1: daily
fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1.6]})
a = axs[0]
a.plot(d.index, d.DO_top, color='0.6', lw=1, label='upper two thirds, mean')
a.plot(d.index, d.DO_bot, color='k', lw=1.3, label='bottom third, mean')
a.plot(d.index, d.DO_in, color=COL['lat'], lw=0.9, label='bottom-third lateral inflow at pc_lj')
a.axhline(2, color='crimson', lw=0.8, ls='--')
a.set_ylabel('DO [mg/L]')
a.set_title('Penn Cove west of Lovejoy, bottom third (s-levels 0-6)')
a = axs[1]
# lateral and vertical are anti-correlated (s-surfaces heave with the tide), so the
# daily panel shows their sum, the net physical supply to the layer
dk_phys = (dk.lat + dk.vert).rolling(7, center=True).mean()
for c in ['storage', 'photo', 'cons_wc', 'SOD']:
    a.plot(dk.index, dk[c].rolling(7, center=True).mean(), color=COL[c],
           lw=1.4 if c == 'storage' else 1, label=lab[c])
a.plot(dk.index, dk_phys, color='#2a9d8f', lw=1.2, label='lateral + vertical (physical supply)')
a.set_ylabel(r'kmol O$_2$ d$^{-1}$ (7-day mean)')
for a in axs:
    a.axhline(0, color='k', lw=0.5)
    a.legend(loc='upper left', fontsize=8, ncol=3)
    a.grid(True, alpha=0.3)
axs[-1].set_xlim(d.index[0], d.index[-1])
fig.tight_layout()
fig.savefig(out_dir / 'bottom_budget_timeseries.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 2: monthly bars + DO
x = np.arange(len(mo))
w = 0.8 / len(terms)
fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1.8]})
a = axs[0]
a.plot(x, mo.DO_top, 'o-', color='0.6', label='upper two thirds')
a.plot(x, mo.DO_bot, 'o-', color='k', label='bottom third')
a.plot(x, mo.DO_bot_min, 'v', color='k', ms=4, label='bottom third, monthly min')
a.plot(x, mo.DO_in, 's-', color=COL['lat'], ms=4, label='bottom-third inflow at pc_lj')
a.axhline(2, color='crimson', lw=0.8, ls='--')
a.set_ylabel('DO [mg/L]')
a.legend(fontsize=8, ncol=4, loc='lower left')
a.set_title('Penn Cove west of Lovejoy: bottom-third DO budget, monthly')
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
fig.savefig(out_dir / 'bottom_budget_monthly.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 3: record-mean bars
v = dk.mean()
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(range(len(terms)), v[terms], color=[COL[c] for c in terms])
for n, c in enumerate(terms):
    ax.text(n, v[c], '%.0f' % v[c], ha='center', va='bottom' if v[c] >= 0 else 'top', fontsize=8)
ax.set_xticks(range(len(terms)))
ax.set_xticklabels([lab[c].replace(': ', ':\n').replace(' (', '\n(') for c in terms], fontsize=8)
ax.axhline(0, color='k', lw=0.6)
ax.grid(True, axis='y', alpha=0.3)
ax.set_ylabel(r'kmol O$_2$ d$^{-1}$')
ax.set_title('Bottom third, 2024-25 means (+ = gain), volume %.3f km$^3$' % (Vm / 1e9))
fig.tight_layout()
fig.savefig(out_dir / 'bottom_budget_record_mean.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
