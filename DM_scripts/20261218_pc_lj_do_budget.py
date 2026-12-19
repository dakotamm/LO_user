"""
Penn Cove west of Lovejoy (landward of pc_lj): volume and DO budgets.
wb1_t0_xn11abbur00, 2024-2025, hourly throughout.

STEP 1 (this version): close the volume budget, then build the DO budget with
every interior process lumped into one residual:

    d/dt int DO dV  =  F_exch  +  R
    F_exch = Q_in DO_in + Q_out DO_out   (net exchange through pc_lj)
    R      = photosynthesis + consumption (water column + sediment) + air-sea
             (+ rivers/WWTPs, = 0 here: LwSrc = F in t0)

CONTROL VOLUME  tef2 segments pc_cp_p + pc_cp_m (wb1_pc1, about 0.144 km3).
pc_lj is the only open boundary. pc_cp_p is on the MINUS side of pc_lj, so
positive pc_lj transport (west -> east) leaves the volume: sign = -1.

STORAGE  segment extraction (ocean_his snapshots on the hour):
    V(t) = sum_seg volume,  O(t) = sum_seg oxygen * volume  [mmol]
forward difference [X(n+1) - X(n)] / dt is the mean rate over hour n, which is
the same interval as the ocean_avg hour-mean flux (stamped hh:30).

EXCHANGE  two versions:
  direct  hourly sum over pc_lj cells of q * oxygen from extractions_avg
          (q = hour-mean Huon; oxygen = hour-mean). Misses only the
          within-hour q'O' covariance.
  TEF     bulk_avg (salinity-sorted, daily, Godin): Q_in DO_in from the
          inflowing layers, Q_out DO_out from the outflowing ones. Their sum
          should equal the low-passed direct flux; the split itself sits on
          the TEF numerical floor (pc_tef_frozen_floor), so treat it as a
          rough guide only.

UNITS  DO in mmol m-3; fluxes shown in kmol O2 d-1 and, divided by the volume,
mmol m-3 d-1. Positive = into the volume / gain.

OUTPUT LO_output/DM_outs/20261218_pc_lj_do_budget/
run 20261218_pc_lj_do_budget.py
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
SN = 'pc_lj'
SGN = -1                                  # + pc_lj transport = out of the volume
SEGS = ['pc_cp_p', 'pc_cp_m']
DT = 3600.0
K = 86400 / 1e6                           # mmol/s -> kmol/d

Ldir = Lfun.Lstart(gridname='wb1')
tdir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2'
dstr = DS0 + '_' + DS1
fns = tdir / ('segments_' + dstr + '_wb1_pc1_trapsN00.nc')
fne = tdir / ('extractions_avg_' + dstr) / (SN + '.nc')
fnb = tdir / ('bulk_avg_' + dstr) / (SN + '.nc')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_pc_lj_do_budget'
out_dir.mkdir(parents=True, exist_ok=True)


def lp(x):
    """Godin tidal low-pass on hourly data (NaN at the ends)."""
    return zfun.lowpass(x, f='godin')


# ------------------------------------------------------------------ load
sg = xr.open_dataset(fns).sel(seg=SEGS)
V_seg = sg.volume.to_numpy()
O_seg = (sg.oxygen * sg.volume).to_numpy()
tsnap = sg.time.to_numpy()
sg.close()

ex = xr.open_dataset(fne)
time = ex.time.to_numpy()                 # hh:30
q = ex.q.to_numpy()                       # (t, z, p) m3/s, + = west -> east
ox = ex.oxygen.to_numpy().astype(float)   # (t, z, p) mmol/m3
ex.close()
assert (tsnap[:-1] + np.timedelta64(30, 'm') == time).all(), \
    'segment snapshots do not bracket the flux hours'

# ------------------------------------------------------------------ hourly terms
Vs, Os = V_seg.sum(axis=1), O_seg.sum(axis=1)
dVdt_h = np.diff(Vs) / DT                 # m3/s
dOdt_h = np.diff(Os) / DT                 # mmol/s
Q_h = SGN * np.nansum(q, axis=(1, 2))     # m3/s into the volume
F_h = SGN * np.nansum(q * ox, axis=(1, 2))  # mmol/s into the volume
V_h = 0.5 * (Vs[1:] + Vs[:-1])

print('volume west of %s: %.4f km3 (mean)' % (SN, V_h.mean() / 1e9))
print('\nHOURLY (unfiltered) volume closure [m3/s]')
r = dVdt_h - Q_h
print('  std dV/dt %.1f  std Q %.1f  residual mean %.4f std %.4f  corr %.6f'
      % (dVdt_h.std(), Q_h.std(), r.mean(), r.std(), np.corrcoef(dVdt_h, Q_h)[0, 1]))

# ------------------------------------------------------------------ low-passed
dVdt, Q = lp(dVdt_h), lp(Q_h)
dOdt, F = lp(dOdt_h), lp(F_h)
V = lp(V_h)
R = dOdt - F                              # interior net source (bio + air-sea)
ok = np.isfinite(dVdt) & np.isfinite(dOdt)
r = (dVdt - Q)[ok]
print('LOW-PASSED volume closure [m3/s]: residual mean %.4f std %.4f (Q std %.2f)'
      % (r.mean(), r.std(), Q[ok].std()))

# ------------------------------------------------------------------ TEF split (daily)
bk = xr.open_dataset(fnb)
tb = bk.time.to_numpy()
qb = SGN * bk.q.to_numpy()                # (t, layer) m3/s into the volume
ob = bk.oxygen.to_numpy()
bk.close()
qo = qb * ob
inn = qb > 0
Qin = np.nansum(np.where(inn, qb, 0), axis=1)
Qout = np.nansum(np.where(~inn, qb, 0), axis=1)
Fin = np.nansum(np.where(inn, qo, 0), axis=1)    # Q_in DO_in
Fout = np.nansum(np.where(~inn, qo, 0), axis=1)  # Q_out DO_out
DOin, DOout = Fin / Qin, Fout / Qout

# daily samples of the hourly low-passed series on the TEF clock
hs = pd.Series(np.arange(len(time)), index=time)
ib = hs.reindex(tb).to_numpy()
assert np.isfinite(ib).all(), 'bulk_avg times not on the hourly clock'
ib = ib.astype(int)
d = pd.DataFrame({'dOdt': dOdt[ib], 'F': F[ib], 'R': R[ib], 'V': V[ib],
                  'Fin': Fin, 'Fout': Fout, 'Ftef': Fin + Fout,
                  'Qin': Qin, 'Qout': Qout, 'DOin': DOin, 'DOout': DOout,
                  'dVdt': dVdt[ib], 'Q': Q[ib]}, index=pd.to_datetime(tb))
d = d.dropna(subset=['dOdt', 'F'])

print('\nTEF net vs direct exchange (daily, kmol/d): corr %.4f, mean diff %.1f, rms diff %.1f'
      % (np.corrcoef(d.Ftef, d.F)[0, 1], (d.Ftef - d.F).mean() * K,
         np.sqrt(((d.Ftef - d.F)**2).mean()) * K))

# ------------------------------------------------------------------ summary tables
Vm = d.V.mean()
terms = {'storage dO/dt': d.dOdt, 'exchange (direct)': d.F,
         '  Q_in DO_in (TEF)': d.Fin, '  Q_out DO_out (TEF)': d.Fout,
         'residual R = bio + air-sea': d.R}
tab = pd.DataFrame({'kmol/d': {k: v.mean() * K for k, v in terms.items()},
                    'mmol m-3 d-1': {k: v.mean() * 86400 / Vm for k, v in terms.items()},
                    'std kmol/d': {k: v.std() * K for k, v in terms.items()}})
print('\nRECORD MEAN, %d days, + = gain' % len(d))
print(tab.to_string(float_format=lambda x: '%10.2f' % x))
print('  Q_in %.1f m3/s, DO_in %.1f, DO_out %.1f mmol/m3'
      % (d.Qin.mean(), (d.Fin.sum() / d.Qin.sum()), (d.Fout.sum() / d.Qout.sum())))

mo = d.resample('MS').mean()
mt = pd.DataFrame({'dO/dt': mo.dOdt * K, 'exch': mo.F * K, 'QinDOin': mo.Fin * K,
                   'QoutDOout': mo.Fout * K, 'R': mo.R * K,
                   'R mmol/m3/d': mo.R * 86400 / mo.V,
                   'Qin': mo.Qin, 'DOin': mo.Fin / mo.Qin, 'DOout': mo.Fout / mo.Qout})
mt.index = mt.index.strftime('%Y-%m')
print('\nMONTHLY MEANS (kmol O2/d unless noted)')
print(mt.to_string(float_format=lambda x: '%8.1f' % x))
mt.to_csv(out_dir / 'monthly_terms.csv')
d.to_pickle(out_dir / 'daily_terms.p')

# ------------------------------------------------------------------ plot: time series
fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
a = axs[0]
a.plot(time, dVdt, color='k', lw=1, label=r'$dV/dt$')
a.plot(time, Q, color='tab:red', lw=0.6, ls='--', label=r'$Q$ through pc_lj')
a.set_ylabel(r'volume [m$^3$ s$^{-1}$]')
a = axs[1]
a.plot(d.index, d.Fin * K, color='#0b2e6b', lw=0.8, label=r'$Q_{in}DO_{in}$ (TEF)')
a.plot(d.index, d.Fout * K, color='#7fb2e5', lw=0.8, label=r'$Q_{out}DO_{out}$ (TEF)')
a.set_ylabel(r'TEF terms [kmol O$_2$ d$^{-1}$]')
a = axs[2]
a.plot(d.index, d.dOdt * K, color='k', lw=1.2, label=r'$\partial_t\int DO\,dV$')
a.plot(d.index, d.F * K, color='tab:blue', lw=0.9, label='net exchange')
a.plot(d.index, d.R * K, color='tab:green', lw=0.9,
       label='residual = photosynthesis + consumption + air-sea')
a.set_ylabel(r'DO budget [kmol O$_2$ d$^{-1}$]')
for a in axs:
    a.axhline(0, color='k', lw=0.5)
    a.legend(loc='upper left', fontsize=8, ncol=3)
    a.grid(True, alpha=0.3)
axs[0].set_title('Penn Cove west of Lovejoy (pc_cp_p + pc_cp_m), tidally averaged')
axs[-1].set_xlim(d.index[0], d.index[-1])
fig.tight_layout()
fig.savefig(out_dir / 'budget_timeseries.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ plot: monthly bars
cols = [('dO/dt', 'k', r'$\partial_t\int DO\,dV$'),
        ('QinDOin', '#0b2e6b', r'$Q_{in}DO_{in}$'),
        ('QoutDOout', '#7fb2e5', r'$Q_{out}DO_{out}$'),
        ('R', 'tab:green', 'residual (bio + air-sea)')]
x = np.arange(len(mt))
w = 0.2
fig, ax = plt.subplots(figsize=(13, 4.5))
for i, (c, col, lab) in enumerate(cols):
    ax.bar(x + (i - 1.5) * w, mt[c], w, color=col, label=lab)
ax.axhline(0, color='k', lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels(mt.index, rotation=90, fontsize=8)
ax.set_ylabel(r'kmol O$_2$ d$^{-1}$')
ax.set_title('Penn Cove west of Lovejoy: monthly DO budget terms')
ax.legend(fontsize=8, ncol=4, loc='upper left')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(out_dir / 'budget_monthly.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
