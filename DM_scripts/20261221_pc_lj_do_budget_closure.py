"""
STEP 3 of the Penn Cove west-of-Lovejoy DO budget: put step 1 (storage + exchange,
20261218_pc_lj_do_budget.py) together with step 2 (offline fennel.h terms,
20261218_pc_lj_do_bgc_terms.py) and check closure.

    d/dt int DO dV = Q_in DO_in + Q_out DO_out + photosynthesis + consumption + air-sea
                     (+ rivers/WWTPs = 0 in t0)
    photosynthesis = P_new + P_reg
    consumption    = Nit + Rem (water column) + SOD (sediment)
    closure error  = storage - exchange - (photosynthesis + consumption + air-sea)
                   = step-1 residual R - offline sum

The step-2 hourly domain totals are Godin filtered and sampled on the step-1 daily
clock (12:30), so every term goes through the same filter.

INPUTS (Mac)
  DM_outs/20261218_pc_lj_do_budget/daily_terms.p
  DM_outs/20261218_pc_lj_do_bgc_terms/wb1_t0_xn11abbur00/bgc_terms_2024.01.01_2025.12.31.nc
OUTPUT DM_outs/20261221_pc_lj_do_budget_closure/
run 20261221_pc_lj_do_budget_closure.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
K = 86400 / 1e6                           # mmol/s -> kmol/d
Ldir = Lfun.Lstart(gridname='wb1')
root = Ldir['LOo'] / 'DM_outs'
out_dir = root / '20261221_pc_lj_do_budget_closure'
out_dir.mkdir(parents=True, exist_ok=True)

# schematic colours
COL = {'storage': 'k', 'QinDOin': '#0b2e6b', 'QoutDOout': '#7fb2e5', 'exch': '#3b6fb6',
       'photo': '#7a0f3a', 'cons_wc': '#f4a6c6', 'SOD': '#c2185b', 'Air': '#1b5e20',
       'riv': '#8bc34a', 'err': '0.55'}

# ------------------------------------------------------------------ load
d1 = pd.read_pickle(root / '20261218_pc_lj_do_budget' / 'daily_terms.p')
bg = xr.open_dataset(root / '20261218_pc_lj_do_bgc_terms' / GTAGEX /
                     'bgc_terms_2024.01.01_2025.12.31.nc')
th = pd.to_datetime(bg.time.values)
hourly = {n: bg[n].values for n in ['P_new', 'P_reg', 'Nit', 'Rem', 'SOD', 'Air']}
bg.close()
pos = pd.Series(np.arange(len(th)), index=th).reindex(d1.index).to_numpy()
assert np.isfinite(pos).all(), 'step-1 daily times not on the step-2 hourly clock'
pos = pos.astype(int)

d = pd.DataFrame(index=d1.index)
d['storage'] = d1.dOdt
d['QinDOin'] = d1.Fin
d['QoutDOout'] = d1.Fout
d['exch'] = d1.F
d['R'] = d1.R
for n, x in hourly.items():
    d[n] = zfun.lowpass(x, f='godin')[pos]
d['photo'] = d.P_new + d.P_reg
d['cons_wc'] = d.Nit + d.Rem
d['cons'] = d.cons_wc + d.SOD
d['bgc_sum'] = d.photo + d.cons + d.Air
d['err'] = d.R - d.bgc_sum
d['V'] = d1.V
d = d.dropna()
dk = d.drop(columns='V') * K               # kmol O2/d
Vm = d.V.mean()

# ------------------------------------------------------------------ numbers
print('%d days, %s to %s, volume %.4f km3' % (len(d), d.index[0].date(), d.index[-1].date(), Vm / 1e9))
rows = [('storage  d/dt int DO dV', 'storage'), ('Q_in DO_in', 'QinDOin'),
        ('Q_out DO_out', 'QoutDOout'), ('  net exchange', 'exch'),
        ('photosynthesis', 'photo'), ('  new (NO3)', 'P_new'), ('  regenerated (NH4)', 'P_reg'),
        ('consumption', 'cons'), ('  nitrification', 'Nit'), ('  remineralization', 'Rem'),
        ('  sediment (SOD)', 'SOD'), ('air-sea', 'Air'),
        ('step-1 residual R', 'R'), ('offline sum', 'bgc_sum'), ('closure error R - sum', 'err')]
tab = pd.DataFrame({'kmol/d': [dk[c].mean() for _, c in rows],
                    'mmol m-3 d-1': [d[c].mean() * 86400 / Vm for _, c in rows],
                    'std kmol/d': [dk[c].std() for _, c in rows]},
                   index=[r for r, _ in rows])
print('\nRECORD MEANS (+ = gain)')
print(tab.to_string(float_format=lambda x: '%9.2f' % x))
tab.to_csv(out_dir / 'record_means.csv')
r = np.corrcoef(d.R, d.bgc_sum)[0, 1]
print('\ndaily: corr(R, offline sum) %.3f, rms error %.1f kmol/d (R std %.1f)'
      % (r, np.sqrt((dk.err**2).mean()), dk.R.std()))

mo = dk.resample('MS').mean()
mo.index = mo.index.strftime('%Y-%m')
r_mo = np.corrcoef(mo.R, mo.bgc_sum)[0, 1]
print('monthly: corr(R, offline sum) %.3f, rms error %.1f kmol/d' % (r_mo, np.sqrt((mo.err**2).mean())))
print('\nMONTHLY [kmol O2/d]')
print(mo[['storage', 'exch', 'photo', 'cons_wc', 'SOD', 'Air', 'R', 'bgc_sum', 'err']]
      .to_string(float_format=lambda x: '%7.0f' % x))
mo.to_csv(out_dir / 'monthly_terms.csv')
dk.to_csv(out_dir / 'daily_terms.csv')

# ------------------------------------------------------------------ fig 1: closure
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
a = axs[0]
a.plot(dk.index, dk.R, color='k', lw=1, label='step-1 residual: storage - exchange')
a.plot(dk.index, dk.bgc_sum, color='tab:orange', lw=0.9,
       label='offline photosynthesis + consumption + air-sea')
a.set_ylabel(r'kmol O$_2$ d$^{-1}$')
a.set_title('Penn Cove west of Lovejoy: closure (daily r = %.2f, monthly r = %.2f)' % (r, r_mo))
a = axs[1]
a.plot(dk.index, dk.err, color=COL['err'], lw=0.9,
       label='closure error (mean %.0f, rms %.0f kmol/d)' % (dk.err.mean(), np.sqrt((dk.err**2).mean())))
a.set_ylabel(r'kmol O$_2$ d$^{-1}$')
for a in axs:
    a.axhline(0, color='k', lw=0.5)
    a.legend(loc='upper left', fontsize=8)
    a.grid(True, alpha=0.3)
axs[-1].set_xlim(dk.index[0], dk.index[-1])
fig.tight_layout()
fig.savefig(out_dir / 'closure_timeseries.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 2: monthly terms
terms = [('storage', r'$\partial_t\int DO\,dV$'), ('exch', 'net exchange'),
         ('photo', 'photosynthesis'), ('cons_wc', 'consumption: water column'),
         ('SOD', 'consumption: sediment'), ('Air', 'air-sea'), ('err', 'closure error')]
x = np.arange(len(mo))
w = 0.8 / len(terms)
fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                        gridspec_kw={'height_ratios': [1, 1.6]})
a = axs[0]
a.bar(x - w, mo.QinDOin, 2 * w, color=COL['QinDOin'], label=r'$Q_{in}DO_{in}$')
a.bar(x + w, mo.QoutDOout, 2 * w, color=COL['QoutDOout'], label=r'$Q_{out}DO_{out}$')
a.set_title('Penn Cove west of Lovejoy: monthly DO budget (TEF terms on top; their sum = net exchange below)')
a = axs[1]
for n, (c, lab) in enumerate(terms):
    a.bar(x + (n - (len(terms) - 1) / 2) * w, mo[c], w, color=COL[c], label=lab)
for a in axs:
    a.axhline(0, color='k', lw=0.6)
    a.set_ylabel(r'kmol O$_2$ d$^{-1}$')
    a.legend(fontsize=8, ncol=4, loc='upper left')
    a.grid(True, axis='y', alpha=0.3)
axs[1].set_xticks(x)
axs[1].set_xticklabels(mo.index, rotation=90, fontsize=8)
fig.tight_layout()
fig.savefig(out_dir / 'budget_monthly.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 3: record-mean bars
bars = [('storage', r'$\partial_t\int DO\,dV$'), ('QinDOin', r'$Q_{in}DO_{in}$'),
        ('QoutDOout', r'$Q_{out}DO_{out}$'), ('exch', 'net exchange'),
        ('photo', 'photosynthesis'), ('cons_wc', 'consumption:\nwater column'),
        ('SOD', 'consumption:\nsediment'), ('Air', 'air-sea'), ('riv', 'rivers &\nWWTPs'),
        ('err', 'closure\nerror')]
vals = [0.0 if c == 'riv' else dk[c].mean() for c, _ in bars]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1, 2.2]})
for a, sub in zip(axs, [bars[1:3], [b for b in bars if b[0] not in ('QinDOin', 'QoutDOout')]]):
    v = [vals[bars.index(b)] for b in sub]
    a.bar(range(len(sub)), v, color=[COL[c] for c, _ in sub])
    for n, vv in enumerate(v):
        a.text(n, vv, '%.0f' % vv, ha='center', va='bottom' if vv >= 0 else 'top', fontsize=8)
    a.set_xticks(range(len(sub)))
    a.set_xticklabels([lab for _, lab in sub], fontsize=8)
    a.axhline(0, color='k', lw=0.6)
    a.grid(True, axis='y', alpha=0.3)
    a.set_ylabel(r'kmol O$_2$ d$^{-1}$')
axs[0].set_title('TEF terms')
axs[1].set_title('2024-25 means (+ = gain), volume %.3f km$^3$' % (Vm / 1e9))
fig.tight_layout()
fig.savefig(out_dir / 'budget_record_mean.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
