"""
Is the S1 ('daily wind') current at pc_lj solar-day forcing, or the diurnal tide
whose strength changes through the year?

The diurnal lines sit exactly 1 cycle/yr (Sa) apart:  P1 = K1-2Sa, S1 = K1-Sa, K1,
PSI1 = K1+Sa, PHI1 = K1+2Sa.
  - a K1 current modulated ANNUALLY (stratification) puts equal sidebands at S1 and PSI1;
    modulated semiannually -> P1 and PHI1
  - a daily (S1) wind / heating cycle modulated annually puts sidebands at P1 and K1,
    and nothing at PSI1
So the PSI1 current is the discriminator: PSI1 ~ S1 -> the 'daily wind' current is
mostly modulated tide; PSI1 << S1 -> it is solar-day forcing. The forcing itself
(tau_al, tau_cr, shflux) is fitted the same way as a control (it should have no PSI1),
and the tidal transport Q as the barotropic reference (equilibrium PSI1/K1 ~ 1%).

FITS  utide, OLS, nodal, no trend, 2024-2025 hourly (Rayleigh 1/yr resolves every pair):
      the 11 tides + S1 (as 20261228_pc_utide_baseline) and + PSI1, PHI1;
      the S1 amplitude with and without PSI1/PHI1 in the fit is compared.
SERIES pc_lj width-mean u in 1 m bins (wet >= 99% of hours), per-face depth averages,
       Q (from 20261228_pc_utide_baseline/pc_lj_hourly.npz, + = into the cove);
       cove-mean tau_al, tau_cr (tau_cove.npz) and shflux (pc_cove_mix box)

OUTPUT LO_output/DM_outs/20261229_pc_psi1_test/
  psi1_profile.png  amplitude vs depth of O1, P1, S1, K1, PSI1, PHI1 (+ S1 from the fit
                    without PSI1/PHI1); forcing amplitudes relative to their S1
  amps.csv

run 20261229_pc_psi1_test.py
"""
import os
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(_v, '1')
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import utide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

warnings.filterwarnings('ignore')
GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
LAT = 48.23
BASE = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1', 'M4', 'MS4', 'M6', 'S1']
CONS = BASE + ['PSI1', 'PHI1']
SHOW = ['O1', 'P1', 'S1', 'K1', 'PSI1', 'PHI1']
COL = {'O1': '#E69F00', 'P1': '#CC79A7', 'S1': '#009E73', 'K1': '#D55E00', 'PSI1': '#0072B2', 'PHI1': '#56B4E9'}
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_psi1_test'
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ series ---
C0 = np.load(DM / '20261228_pc_utide_baseline' / 'pc_lj_hourly.npz')
T = C0['T']
Ab, Qb = C0['Ab'], C0['Qb']
Ub = np.where(Ab >= 0.5 * C0['dy'].mean(), Qb / np.maximum(Ab, 1e-12), np.nan)
Uf = C0['UDZ'] / C0['H']
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
assert np.array_equal(zt['t'], T)
m = xr.open_dataset(Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_mix_%s_%s.nc' % (DS0, DS1)))
assert np.array_equal(m.ocean_time.values, T)
cove = m.mask_rho.values == 1
cove[:, 31:] = False
shf = np.nanmean(m.shflux.values[:, cove], axis=1)
m.close()


def fit(x, cons):
    """{constituent: amplitude} or None if < 99% of hours valid"""
    ok = np.isfinite(x)
    if ok.mean() < 0.99:
        return None
    c = utide.solve(T[ok], x[ok], lat=LAT, method='ols', conf_int='linear', constit=cons,
                    nodal=True, trend=False, verbose=False)
    return dict(zip(c.name, c.A))


rows = []
SER = {'Q [m3/s]': C0['Qb'].sum(axis=1), 'tau_al [Pa]': zt['tau'].astype(float),
       'tau_cr [Pa]': zt['tau_cr'].astype(float), 'shflux [W/m2]': shf}
SER.update({'face %d [cm/s]' % p: 100 * Uf[:, p] for p in range(Uf.shape[1])})
SER.update({'bin %02d-%02d m [cm/s]' % (b, b + 1): 100 * Ub[:, b] for b in range(Ub.shape[1])})
for name, x in SER.items():
    a = fit(x, CONS)
    if a is None:
        continue
    a0 = fit(x, BASE)
    rows.append({'series': name, **{k: a[k] for k in SHOW}, 'S1 (no PSI1/PHI1)': a0['S1']})
    print('%-22s ' % name + '  '.join('%s %.3g' % (k, a[k]) for k in SHOW)
          + '   | S1 w/o %.3g   PSI1/S1 %.2f' % (a0['S1'], a['PSI1'] / a['S1']), flush=True)
A = pd.DataFrame(rows).set_index('series')
A.to_csv(out_dir / 'amps.csv')

# ------------------------------------------------------------ figure ---
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw=dict(width_ratios=[1.3, 1]))
B = A[A.index.str.startswith('bin')]
z = np.array([int(s.split()[1].split('-')[0]) + 0.5 for s in B.index])
for k in SHOW:
    ax.plot(B[k], z, '-o', ms=3, color=COL[k], label=k)
ax.plot(B['S1 (no PSI1/PHI1)'], z, '--', color=COL['S1'], lw=1, label='S1, fit w/o PSI1/PHI1')
ax.invert_yaxis()
ax.set_xlabel('amplitude [cm/s]')
ax.set_ylabel('depth below surface [m]')
ax.set_title('pc_lj width-mean u (+ in), 2024-25', fontsize=10, loc='left')
ax.set_xlim(left=0)
ax.legend(fontsize=8, frameon=False)
ax.grid(**GRID)

F = A.loc[['Q [m3/s]', 'tau_al [Pa]', 'tau_cr [Pa]', 'shflux [W/m2]']]
xk = np.arange(len(SHOW))
wd = 0.2
for i, (name, r) in enumerate(F.iterrows()):
    ref = r['K1'] if name.startswith('Q') else r['S1']
    bx.bar(xk + (i - 1.5) * wd, [r[k] / ref for k in SHOW], wd, label=name.split()[0] + (' / K1' if name.startswith('Q') else ' / S1'))
bx.set_xticks(xk)
bx.set_xticklabels(SHOW)
bx.set_yscale('log')
bx.set_ylabel('amplitude relative to K1 (Q) or S1 (forcing)')
bx.set_title('controls', fontsize=10, loc='left')
bx.legend(fontsize=8, frameon=False)
bx.grid(**GRID)
fig.tight_layout()
fig.savefig(out_dir / 'psi1_profile.png', dpi=200, transparent=True)
plt.close(fig)
print('saved', out_dir)
