"""
DO budget BELOW FIXED DEPTHS for each segment of the Penn Cove source-particle
release area, built like the pc_lj budget (20261221_pc_lj_do_zbudget.py) but for
every segment, so the cove and upper Saratoga can be compared at the same depths.

    d/dt int_{z<-Z} DO dV = F_lat + F_riv + photosynthesis + consumption(wc) + SOD
                            + Air (Z = 0 only) + F_vert

  segments  pc_cp_m (inner cove), pc_cp_p (mid cove), pc_lp_m (outer cove),
            pc_lp_p (upper Saratoga = the pcsrc 'spu' region)
  storage   O2 content below Z (hour means), centred difference onto the hh:30 clock
  F_lat     O2 flux into the segment below Z through its bounding sections
            (seg_info_dict sns_list: on the _p side of a section, + q is inward;
            on the _m side, - q), from extractions_avg; f = fraction of each face
            cell below -Z, face z_w = -h + cumsum(DZ)
  F_riv     Whidbey east (pc_lp_p only), flow and DO from the tiny-river
            climatology on the Mac (LO_output/pre/traps/tiny_rivers, day of year),
            held constant through each day; spread evenly over the source column
            (river_Vshape = 1/N), so the part below Z is max(h - Z, 0)/h. The
            forcing used a slightly different climatology (July: Q 1.09 vs 1.0 m3/s
            here), so F_riv is approximate; it is ~1% of the pc_lp_p terms.
            OAK HARBOR / PENN COVE / COUPEVILLE WWTPs never entered (LwSrc = F).
  bgc       hourly segment totals below Z from 20261228_do_zbudget_segments_terms.py
            (apogee; same fennel.h code as the pc_lj step-2 terms)
  F_vert    residual = storage - everything else: what crosses z = -Z (vertical
            advection + mixing) plus the closure error. At Z = 0 there is no
            vertical boundary, so the residual IS the closure error.

FILTER  every hourly term is Godin filtered (24-24-25 h) and sampled daily at 12:30,
as in the pc_lj budget; the first and last ~1.5 days are lost to the filter.

VOLUME CHECK at Z = 0: dV/dt vs Q_lat + Q_riv (E - P is ~0 and carries no O2).

OUTPUT  LO_output/DM_outs/20261228_do_zbudget_segments/
    daily_<seg>.p     dict Z -> DataFrame of daily terms [mmol O2 s-1], V, O2, DO
    record_means.csv  per segment and Z, kmol/d and mmol m-3 d-1
    closure_Z0.png    Z = 0 closure per segment (storage vs sum of terms)

RUN on the Mac (after copying segterms_<ds0>_<ds1>.nc from apogee):
    python 20261228_do_zbudget_segments.py
"""

import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
SLAB = {'pc_cp_m': 'inner cove', 'pc_cp_p': 'mid cove', 'pc_lp_m': 'outer cove',
        'pc_lp_p': 'upper Saratoga'}
RIVERS = {'pc_lp_p': ['Whidbey east']}   # tiny rivers that enter (LuvSrc); WWTPs do not
DT = 3600.0
K = 86400 / 1e6                          # mmol/s -> kmol/d
MGL = 32 / 1000                          # mmol/m3 -> mg/L

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments'
out_dir.mkdir(parents=True, exist_ok=True)
ex_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('extractions_avg_' + DSTR)


def lp(x):
    return zfun.lowpass(np.asarray(x, dtype=float), f='godin')


# ------------------------------------------------------------------ hourly segment terms (apogee)
st = xr.open_dataset(Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments_terms' / GTAGEX
                     / ('segterms_' + DSTR + '.nc'))
th = pd.to_datetime(st.time.values)
Z = st.Z.values
nZ = len(Z)
nt = len(th)
assert (np.diff(th) == pd.Timedelta(hours=1)).all() and th[0].minute == 30, 'segterms clock'
pos = np.nonzero((th.hour == 12) & (th.minute == 30))[0]    # daily samples at 12:30
tday = th[pos]
print('hourly segment terms: %d hours (%s to %s), Z = %s' % (nt, th[0], th[-1], Z))


# ------------------------------------------------------------------ section fluxes below Z, hourly
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))
sect_cache = {}


def section_flux(sect):
    """hourly (nt, nZ) O2 flux [mmol/s] and volume flux [m3/s] below each Z, + = in the + q direction"""
    if sect in sect_cache:
        return sect_cache[sect]
    ex = xr.open_dataset(ex_dir / (sect + '.nc'))
    assert (pd.to_datetime(ex.time.values) == th).all(), sect + ': extraction and segterms clocks differ'
    q = ex.q.values.astype(float)                          # (t, z, p) m3/s
    ox = ex.oxygen.values.astype(float)
    DZ = ex.DZ.values.astype(float)
    zw = -ex.h.values[None, None, :] + np.concatenate(
        [np.zeros((nt, 1, DZ.shape[2])), np.cumsum(DZ, axis=1)], axis=1)
    ex.close()
    F = np.empty((nt, nZ))
    Q = np.empty((nt, nZ))
    for kz, z in enumerate(Z):
        zcut = 1e9 if z == 0 else -z
        f = np.clip((zcut - zw[:, :-1, :]) / DZ, 0, 1)
        F[:, kz] = np.nansum(q * f * ox, axis=(1, 2))
        Q[:, kz] = np.nansum(q * f, axis=(1, 2))
    sect_cache[sect] = (F, Q)
    print('  section %-10s read (%d faces)' % (sect, q.shape[2]))
    return sect_cache[sect]


# ------------------------------------------------------------------ river (climatology, hourly)
clim = Ldir['LOo'] / 'pre' / 'traps' / 'tiny_rivers' / 'Data_historical'
Cq = pd.read_pickle(clim / 'CLIM_flow_1999_2017.p')
Co = pd.read_pickle(clim / 'CLIM_DO_1999_2017.p')
yd = th.dayofyear.values - 1
yd = yd + ((~th.is_leap_year) & (th.month > 2))            # as LO trapsfun.py
gri = pd.read_csv(Ldir['data'] / 'grids' / 'wb1' / 'moh20_triv_info.csv', index_col='rname')
grd = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')


def river_flux(sg):
    """hourly (nt, nZ) O2 [mmol/s] and volume [m3/s] entering below each Z"""
    F = np.zeros((nt, nZ))
    Q = np.zeros((nt, nZ))
    for rn in RIVERS.get(sg, []):
        hr = float(grd.h.values[int(gri.loc[rn, 'row_py']), int(gri.loc[rn, 'col_py'])])
        frac = np.clip((hr - Z) / hr, 0, 1)
        frac[Z == 0] = 1.0
        qd = Cq.loc[yd, rn].values
        F += (qd * Co.loc[yd, rn].values)[:, None] * frac[None, :]
        Q += qd[:, None] * frac[None, :]
        print('  river %s: h %.1f m, mean Q %.2f m3/s, DO %.0f mmol/m3'
              % (rn, hr, qd.mean(), Co.loc[yd, rn].values.mean()))
    return F, Q


# ------------------------------------------------------------------ budgets
TERMS = ['storage', 'lat', 'riv', 'photo', 'cons_wc', 'SOD', 'Air', 'vert']
B = {}
rows = []
for sg in SEGS:
    print('\n' + sg + ' (' + SLAB[sg] + ')')
    s = st.sel(seg=sg)
    O2 = s.O2.values                                        # (nt, nZ) mmol
    V = s.V.values                                          # (nt, nZ) m3
    Flat = np.zeros((nt, nZ))
    Qlat = np.zeros((nt, nZ))
    for sn in sid[sg]['sns_list']:
        sect, side = sn[:-2], sn[-1]
        F, Q = section_flux(sect)
        sgn = 1.0 if side == 'p' else -1.0
        Flat += sgn * F
        Qlat += sgn * Q
    Fr, Qr = river_flux(sg)
    hourly = {'storage': np.gradient(O2, DT, axis=0), 'lat': Flat, 'riv': Fr,
              'photo': (s.P_new + s.P_reg).values, 'cons_wc': (s.Nit + s.Rem).values,
              'SOD': s.SOD.values, 'Air': s.Air.values,
              'V': V, 'O2': O2, 'dVdt': np.gradient(V, DT, axis=0), 'Qlat': Qlat, 'Qriv': Qr}
    daily = {k: lp(v)[pos] for k, v in hourly.items()}     # (nday, nZ)
    B[sg] = {}
    for kz, z in enumerate(Z):
        d = pd.DataFrame({k: v[:, kz] for k, v in daily.items()}, index=tday).dropna()
        d['vert'] = d.storage - d[['lat', 'riv', 'photo', 'cons_wc', 'SOD', 'Air']].sum(axis=1)
        d['DO'] = d.O2 / d.V * MGL
        d['W'] = d.dVdt - d.Qlat - d.Qriv                   # + = downward across z = -Z
        B[sg][z] = d[TERMS + ['V', 'O2', 'DO', 'dVdt', 'Qlat', 'Qriv', 'W']]
        Vm = d.V.mean()
        if Vm > 0:
            r = {'seg': sg, 'Z': z, 'V_km3': Vm / 1e9, 'DO_mgL': d.DO.mean()}
            for c in TERMS:
                r[c + '_kmol'] = d[c].mean() * K
                r[c + '_m3'] = d[c].mean() * 86400 / Vm
            rows.append(r)
    d0 = B[sg][0.0]
    print('  Z=0 volume: dV/dt vs Q_lat + Q_riv  r %.6f, rms diff %.2f m3/s (std dV/dt %.1f); mean Q_riv %.2f'
          % (np.corrcoef(d0.dVdt, d0.Qlat + d0.Qriv)[0, 1], np.sqrt((d0.W**2).mean()), d0.dVdt.std(),
             d0.Qriv.mean()))
    print('  Z=0 O2: closure error (residual) mean %.1f rms %.1f kmol/d; std storage %.1f, std lat %.1f'
          % (d0.vert.mean() * K, np.sqrt((d0.vert**2).mean()) * K, d0.storage.std() * K, d0.lat.std() * K))
    with open(out_dir / ('daily_' + sg + '.p'), 'wb') as f:
        pickle.dump(B[sg], f)

# pc_cp_m + pc_cp_p at Z = 0 must look like the pc_lj whole-volume budget (step 3)
cv = B['pc_cp_m'][0.0][TERMS].add(B['pc_cp_p'][0.0][TERMS])
print('\npc_cp_m + pc_cp_p, Z = 0, 2024-25 means [kmol/d] (pc_lj step 3: exchange -192, '
      'photo +809, wc -88, SOD -369, air -148, error -12):')
print((cv.mean() * K).round(1).to_string())

tab = pd.DataFrame(rows).set_index(['seg', 'Z'])
tab.to_csv(out_dir / 'record_means.csv')
print('\nRECORD MEANS per m3 below Z [mmol O2 m-3 d-1] (+ = gain)')
show = ['V_km3', 'DO_mgL'] + [c + '_m3' for c in TERMS]
print(tab[show].to_string(float_format=lambda x: '%8.2f' % x))

# ------------------------------------------------------------------ fig: Z = 0 closure
fig, axs = plt.subplots(len(SEGS), 1, figsize=(11, 10), sharex=True, layout='constrained')
for ax, sg in zip(axs, SEGS):
    d = B[sg][0.0] * K
    rhs = d[['lat', 'riv', 'photo', 'cons_wc', 'SOD', 'Air']].sum(axis=1)
    ax.plot(d.index, d.storage, color='k', lw=1.2, label='storage')
    ax.plot(d.index, rhs, color='#d6336c', lw=0.9, label='exchange + river + bgc + air')
    ax.plot(d.index, d.vert, color='#1c7ed6', lw=0.9, label='error (residual)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title('%s (%s): r %.3f, error mean %.0f, rms %.0f kmol/d, std storage %.0f'
                 % (sg, SLAB[sg], np.corrcoef(d.storage, rhs)[0, 1], d.vert.mean(),
                    np.sqrt((d.vert**2).mean()), d.storage.std()), fontsize=10)
    ax.set_ylabel(r'kmol O$_2$ d$^{-1}$')
    ax.grid(True, alpha=0.3)
axs[0].legend(fontsize=8, ncol=3, loc='upper left')
axs[-1].set_xlim(d.index[0], d.index[-1])
fig.suptitle('Whole-segment (Z = 0) DO budget closure, Godin filtered, daily (' + GTAGEX + ')')
fig.savefig(out_dir / 'closure_Z0.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
