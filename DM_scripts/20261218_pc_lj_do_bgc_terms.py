"""
STEP 2 of the Penn Cove west-of-Lovejoy DO budget (step 1 = 20261218_pc_lj_do_budget.py).

Splits the step-1 residual (interior net source) into the fennel.h oxygen terms,
recomputed offline from the hourly ocean_avg files, because the t0 executable
has DIAGNOSTICS_BIO undefined:

    photosynthesis   P_new + P_reg   new (NO3) and regenerated (NH4) production
    consumption      Nit + Rem + SOD nitrification, water-column remineralization,
                                     sediment oxygen demand
    air-sea          Air             surface O2 gas exchange
    rivers/WWTPs     0 (LwSrc = F in t0)

CONTROL VOLUME  pc_cp_p + pc_cp_m from seg_info_dict_wb1_pc1_trapsN00.p (west of pc_lj).

FORMULAS  copied from LO_roms_user/xn11abbur00/fennel.h (rates in mmol O2 m-3 d-1):
  Bio = max(field, 0); temp <= 35; salt >= 0                 (as fennel.h does)
  light, per column, only where PARsur = PARfrac*swrad > 0:
    Att = (AttSW_region + AttChl*Chl - 0.0065*(S - 32)) * Hz, AttSW_region = 3*AttSW
          inside the Salish Sea box (INCREASE_ATTSW)
    PAR at cell centre = Itop*(1 - exp(-Att))/Att, then Itop *= exp(-Att) going down
    Vp = 1.7 d-1 (PM edit, NOT temperature dependent); Epp = Vp/sqrt(Vp^2 + (PhyIS*PAR)^2)
    t_PPmax = Epp*PhyIS*PAR
  P_new = rOxNO3 * t_PPmax*K_NO3*inhNH4/(1 + c2 + 2 sqrt(c2)) * Phy * NO3,  c2 = K_NO3*NO3
  P_reg = rOxNH4 * t_PPmax*K_NH4/(1 + c1 + 2 sqrt(c1)) * Phy * NH4,       c1 = K_NH4*NH4
  Nit   = 2 * NitriR * NH4 * [O2/(3 + O2) in light columns, 1 in dark columns]
  Rem   = rOxNH4 * (SDeRRN*SDeN + LDeRRN*LDeN)         (no O2 dependence in fennel.h)
  zooplankton respiration = 0 (ZooBM and ZooER are zeroed in fennel.h)
  per m2, bottom cell only:
  SOD   = rOxNH4 * (1 - bury) * (wSDet*SDeN_1 + wLDet*LDeN_1),  bury = 0 (xn11abbur00)
          each detritus pool dropped where fennel.h sends it to denitrification instead,
          i.e. where dt*w*C*(1-bury)/Hz_1 * rOxNH4 > O2_1 with the model step dt
  Air   = 0.31*24/100 * (Uwind^2 + Vwind^2) * sqrt(660/Sc) * (O2sat - O2_top)
          Wanninkhof (1992) Sc, Garcia & Gordon (1992) O2sat, BULK_FLUXES winds
  All parameters are read from the avg file (the values ROMS ran with).

APPROXIMATIONS
  rates are evaluated from hour-mean fields, not every 20 s step (nonlinear terms,
  day/night switch at dawn/dusk); the sinking flux uses the bottom-cell mean, not the
  PPM face value. The step-3 closure (storage - exchange - sum of terms) measures
  how much all of this costs.
  WET_DRY: ocean_avg writes dry cell-hours as 0 for every variable (wb1_avg_dry_zeros);
  those columns are dropped (surface temp == 0), otherwise Air would see O2 = 0.

OUTPUT  LO_output/DM_outs/20261218_pc_lj_do_bgc_terms/<gtagex>/
  bgc_terms_<ds0>_<ds1>.nc   hourly domain sums per s-level [mmol O2 s-1] for the
                             volume terms, hourly domain sums for SOD and Air, and
                             daily per-cell maps [mmol O2 m-2 d-1]
  bgc_terms_daily_<ds0>_<ds1>.csv   daily domain totals [kmol O2 d-1]
  bgc_terms_daily.png

RUN on apogee (-ro 2 = /dat2/dakotamm/LO_roms):
  nohup python 20261218_pc_lj_do_bgc_terms.py -gtx wb1_t0_xn11abbur00 -ro 2 -0 2024.01.01 -1 2025.12.31 > pc_lj_do_bgc_terms.log 2>&1 &
  check with: tail pc_lj_do_bgc_terms.log
RESUME  each finished day is written to days_partial/<date>.npz; rerun the same command
  and finished days are skipped. The partial folder is removed after the final files
  are written.
TEST on the Mac (one local day of wb1_t0_xn11ab, 50% burial run, mechanics only):
  python 20261218_pc_lj_do_bgc_terms.py -gtx wb1_t0_xn11ab -ro 0 -0 2024.03.01 -1 2024.03.01 -bury 0.5 -test True
"""

import argparse
import shutil
import sys
from datetime import datetime, timedelta
from time import time as Time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun, zrfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', type=str, default='wb1_t0_xn11abbur00')
parser.add_argument('-ro', '--roms_out_num', type=int, default=2)   # 2 = Ldir['roms_out2']
parser.add_argument('-0', '--ds0', type=str, default='2024.01.01')
parser.add_argument('-1', '--ds1', type=str, default='2025.12.31')
parser.add_argument('-bury', type=float, default=0.0)               # xn11abbur00: 0
parser.add_argument('-test', type=zfun.boolean_string, default=False)
args = parser.parse_args()

gridname, tag, ex_name = args.gtagex.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
if args.roms_out_num > 0:
    Ldir['roms_out'] = Ldir['roms_out' + str(args.roms_out_num)]
in_dir = Ldir['roms_out'] / args.gtagex

SEGS = ['pc_cp_p', 'pc_cp_m']
TERMS3 = ['P_new', 'P_reg', 'Nit', 'Rem']     # volume terms, + = O2 gain
TERMS2 = ['SOD', 'Air']                       # area terms, + = O2 gain
rOxNO3, rOxNH4 = 138 / 16, 106 / 16
L2MOL = 1000.0 / 22.3916
A_O2, B_O2, C_O2, D_O2, E_O2 = 1953.4, 128.0, 3.9918, 0.050091, 0.0
OA = [2.00907, 3.22014, 4.05010, 4.94457, -0.256847, 3.88767]
OB = [-0.00624523, -0.00737614, -0.0103410, -0.00817083]
OC0 = -0.000000488682
VP = 1.7                                      # fennel.h PM edit
K_KMOLD = 86400 / 1e6                         # mmol/s -> kmol/d

out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_pc_lj_do_bgc_terms' / args.gtagex
part_dir = out_dir / 'days_partial'
out_dir.mkdir(parents=True, exist_ok=True)
part_dir.mkdir(exist_ok=True)
tag_out = args.ds0 + '_' + args.ds1

# ------------------------------------------------------------------ domain
sid = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p')
ji = np.array([ji for sk in SEGS for ji in sid[sk]['ji_list']])
jj, ii = ji[:, 0], ji[:, 1]
j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
jl, il = jj - j0, ii - i0                     # indices inside the sub-box
ncell = len(jj)
print('domain %s: %d cells, box j %d:%d i %d:%d' % ('+'.join(SEGS), ncell, j0, j1, i0, i1))

dt0 = datetime.strptime(args.ds0, Lfun.ds_fmt)
dt1 = datetime.strptime(args.ds1, Lfun.ds_fmt)
days = [dt0 + timedelta(days=n) for n in range((dt1 - dt0).days + 1)]


def avg_fn(day, nh):
    return in_dir / ('f' + day.strftime(Lfun.ds_fmt)) / ('ocean_avg_%04d.nc' % nh)


# ------------------------------------------------------------------ constants from the first file
fn_first = next((avg_fn(d, 1) for d in days if avg_fn(d, 1).exists()), None)
if fn_first is None:
    print('*** no avg files under ' + str(in_dir))
    sys.exit()
G, S, T = zrfun.get_basic_info(fn_first)
N = S['N']
with nc.Dataset(fn_first) as ds:
    P = {vn: float(np.squeeze(ds[vn][:])) for vn in
         ['AttSW', 'AttChl', 'PARfrac', 'PhyIS', 'K_NO3', 'K_NH4', 'NitriR',
          'SDeRRN', 'LDeRRN', 'wSDet', 'wLDet', 'dt', 'BioIter']}
    h = ds['h'][j0:j1, i0:i1].data
    lon = ds['lon_rho'][j0:j1, i0:i1].data
    lat = ds['lat_rho'][j0:j1, i0:i1].data
    area = 1 / (ds['pm'][j0:j1, i0:i1].data * ds['pn'][j0:j1, i0:i1].data)
print('parameters from ' + fn_first.name + ': ' +
      ', '.join('%s %g' % (k, v) for k, v in P.items()))
salish = (((lon > -123.89) & (lat < 50.29) & (lat > 47.02)) |
          ((lon > -125.31) & (lon < -123.89) & (lat < 51.02) & (lat > 49.13)))
AttSW = np.where(salish, 3.0 * P['AttSW'], P['AttSW'])
dtd_model = P['dt'] / P['BioIter'] / 86400    # bio step [d], for the SOD switch
print('AttSW_region in domain: %s; bury %.2f' % (np.unique(AttSW[jl, il]), args.bury))
hD = h[jl, il]
aD = area[jl, il]


# ------------------------------------------------------------------ one hour
def one_hour(fn):
    """Return dict of domain sums per k [mmol/s], area-term sums [mmol/s], per-cell
    vertical integrals [mmol m-2 d-1], and bookkeeping."""
    with nc.Dataset(fn) as ds:
        g = lambda vn: ds[vn][0, ..., j0:j1, i0:i1].data
        t = float(ds['ocean_time'][0])
        zeta, swrad = g('zeta'), g('swrad')
        uw, vw = g('Uwind'), g('Vwind')
        temp, salt = g('temp'), g('salt')
        NO3, NH4 = g('NO3'), g('NH4')
        chl, phy = g('chlorophyll'), g('phytoplankton')
        SDeN, LDeN, O2 = g('SdetritusN'), g('LdetritusN'), g('oxygen')
    # restrict to the domain cells: arrays (N, ncell) / (ncell,)
    sel = lambda a: a[..., jl, il]
    zeta, swrad = sel(zeta), sel(swrad)
    u2 = sel(uw)**2 + sel(vw)**2
    temp, salt = sel(temp), sel(salt)
    wet = temp[-1] != 0                       # dry cell-hours are written as 0
    temp = np.minimum(temp, 35.0)
    salt = np.maximum(salt, 0.0)
    NO3, NH4, chl, phy, SDeN, LDeN, O2 = [np.maximum(sel(a), 0.0) for a in
                                          (NO3, NH4, chl, phy, SDeN, LDeN, O2)]
    zw = zrfun.get_z(hD, zeta, S, only_w=True)   # (N+1, ncell)
    Hz = np.diff(zw, axis=0)
    vol = Hz * aD

    # light and production, surface to bottom
    PARsur = P['PARfrac'] * swrad
    day = PARsur > 0
    Itop = PARsur.copy()
    Pn = np.zeros_like(Hz)
    Pr = np.zeros_like(Hz)
    c1 = NH4 * P['K_NH4']
    c2 = NO3 * P['K_NO3']
    inhNH4 = 1.0 / (1.0 + c1)
    for k in range(N - 1, -1, -1):
        Att = (AttSW[jl, il] + P['AttChl'] * chl[k] - 0.0065 * (salt[k] - 32.0)) * Hz[k]
        PAR = Itop * (1 - np.exp(-Att)) / Att
        fac1 = PAR * P['PhyIS']
        tPP = VP / np.sqrt(VP * VP + fac1 * fac1) * fac1
        Pn[k] = rOxNO3 * tPP * P['K_NO3'] * inhNH4[k] / (1 + c2[k] + 2 * np.sqrt(c2[k])) * phy[k] * NO3[k]
        Pr[k] = rOxNH4 * tPP * P['K_NH4'] / (1 + c1[k] + 2 * np.sqrt(c1[k])) * phy[k] * NH4[k]
        Itop = Itop * np.exp(-Att)
    Pn[:, ~day] = 0.0
    Pr[:, ~day] = 0.0
    fO2 = np.where(day, O2 / (3.0 + O2), 1.0)
    Nit = -2.0 * P['NitriR'] * NH4 * fO2
    Rem = -rOxNH4 * (P['SDeRRN'] * SDeN + P['LDeRRN'] * LDeN)

    # sediment oxygen demand [mmol m-2 d-1]
    keep = 1 - args.bury
    sod = np.zeros(ncell)
    for w, C in ((P['wSDet'], SDeN[0]), (P['wLDet'], LDeN[0])):
        aerobic = dtd_model * w * C * keep / Hz[0] * rOxNH4 <= O2[0]
        sod -= np.where(aerobic, rOxNH4 * keep * w * C, 0.0)

    # air-sea [mmol m-2 d-1]
    Ts, Ss = temp[-1], salt[-1]
    Sc = A_O2 - Ts * (B_O2 - Ts * (C_O2 - Ts * (D_O2 - Ts * E_O2)))
    kw = 0.31 * 24.0 / 100.0 * u2 * np.sqrt(660.0 / Sc)          # m/d
    TS = np.log((298.15 - Ts) / (273.15 + Ts))
    AA = (OA[0] + TS * (OA[1] + TS * (OA[2] + TS * (OA[3] + TS * (OA[4] + TS * OA[5]))))
          + Ss * (OB[0] + TS * (OB[1] + TS * (OB[2] + TS * OB[3]))) + OC0 * Ss * Ss)
    air = kw * (L2MOL * np.exp(AA) - O2[-1])

    out = {'time': t, 'ndry': int((~wet).sum()), 'V_k': (vol * wet).sum(axis=1),
           'O2_k': (O2 * vol * wet).sum(axis=1)}
    for name, r in zip(TERMS3, (Pn, Pr, Nit, Rem)):
        r = r * wet
        out[name + '_k'] = (r * vol).sum(axis=1) / 86400          # mmol/s per level
        out[name + '_map'] = (r * Hz).sum(axis=0)                 # mmol m-2 d-1
    for name, r in zip(TERMS2, (sod, air)):
        r = r * wet
        out[name] = (r * aD).sum() / 86400                        # mmol/s
        out[name + '_map'] = r
    return out


# ------------------------------------------------------------------ loop over days (resumable)
tt0 = Time()
nmiss = 0
for dd, day in enumerate(days):
    dstr = day.strftime(Lfun.ds_fmt)
    pfn = part_dir / (dstr + '.npz')
    if pfn.exists() and not args.test:
        continue
    fns = [avg_fn(day, nh) for nh in range(1, 25)]
    if not all(f.exists() for f in fns):
        nmiss += 1
        print('  missing avg files for ' + dstr + ', skipped')
        continue
    hrs = [one_hour(f) for f in fns]
    rec = {'time': np.array([o['time'] for o in hrs]),
           'ndry': np.array([o['ndry'] for o in hrs])}
    for key in ['V_k', 'O2_k'] + [n + '_k' for n in TERMS3]:
        rec[key] = np.stack([o[key] for o in hrs])                # (24, N)
    for n in TERMS2:
        rec[n] = np.array([o[n] for o in hrs])                    # (24,)
    for n in TERMS3 + TERMS2:
        rec[n + '_map'] = np.mean([o[n + '_map'] for o in hrs], axis=0)   # (ncell,)
    if args.test:
        Vm = rec['V_k'].sum(axis=1).mean()
        print('\nTEST day %s, %d dry cell-hours, volume %.4f km3' % (dstr, rec['ndry'].sum(), Vm / 1e9))
        for n in TERMS3:
            x = rec[n + '_k'].sum(axis=1).mean()
            print('  %-6s %9.1f kmol/d  %7.2f mmol m-3 d-1' % (n, x * K_KMOLD, x * 86400 / Vm))
        for n in TERMS2:
            x = rec[n].mean()
            print('  %-6s %9.1f kmol/d  %7.2f mmol m-3 d-1' % (n, x * K_KMOLD, x * 86400 / Vm))
        tot = sum(rec[n + '_k'].sum(axis=1).mean() for n in TERMS3) + sum(rec[n].mean() for n in TERMS2)
        print('  %-6s %9.1f kmol/d' % ('sum', tot * K_KMOLD))
        print('  hourly PARsur>0 hours: P_new+P_reg nonzero in %d of 24'
              % (rec['P_new_k'].sum(axis=1) > 0).sum())
        print('  time per day %.1f s' % (Time() - tt0))
        sys.exit()
    tmp = part_dir / (dstr + '_tmp.npz')
    np.savez(tmp, **rec)
    tmp.rename(pfn)                           # a killed run never leaves a half-written day
    if dd % 10 == 0:
        print('%s done (%d/%d), %.1f min elapsed' % (dstr, dd + 1, len(days), (Time() - tt0) / 60))
        sys.stdout.flush()
print('loop finished, %d days missing, %.1f min' % (nmiss, (Time() - tt0) / 60))

# ------------------------------------------------------------------ combine
pfns = sorted(part_dir.glob('????.??.??.npz'))
R = [dict(np.load(f)) for f in pfns]
cat = lambda key: np.concatenate([r[key] for r in R], axis=0)
time = pd.to_datetime(cat('time'), unit='s')
dvec = pd.to_datetime([f.stem for f in pfns], format='%Y.%m.%d')
dsx = xr.Dataset(coords={'time': time, 's_rho': np.arange(N), 'day': dvec,
                         'cell': np.arange(ncell)})
dsx['j'] = ('cell', jj)
dsx['i'] = ('cell', ii)
dsx['V_k'] = (('time', 's_rho'), cat('V_k'))
dsx['O2_k'] = (('time', 's_rho'), cat('O2_k'))
dsx['ndry'] = ('time', cat('ndry'))
for n in TERMS3:
    dsx[n + '_k'] = (('time', 's_rho'), cat(n + '_k'))
    dsx[n] = dsx[n + '_k'].sum('s_rho')
for n in TERMS2:
    dsx[n] = ('time', cat(n))
for n in TERMS3 + TERMS2:
    dsx[n + '_map'] = (('day', 'cell'), np.stack([r[n + '_map'] for r in R]))
dsx.attrs = {'domain': '+'.join(SEGS) + ' (west of pc_lj)', 'gtagex': args.gtagex,
             'bury': args.bury, 'sign': '+ = O2 gain',
             'units': '*_k and SOD/Air/P_new/...: mmol O2 s-1 (hour means, time = hh:30); '
                      '*_map: mmol O2 m-2 d-1 (daily means); V_k m3; O2_k mmol',
             'source': '20261218_pc_lj_do_bgc_terms.py, fennel.h (xn11abbur00) recomputed offline'}
nc_out = out_dir / ('bgc_terms_' + tag_out + '.nc')
dsx.to_netcdf(nc_out)

ts = pd.DataFrame({n: dsx[n].values for n in TERMS3 + TERMS2}, index=time)
daily = ts.resample('D').mean() * K_KMOLD
daily['photosynthesis'] = daily.P_new + daily.P_reg
daily['consumption'] = daily.Nit + daily.Rem + daily.SOD
daily['sum'] = daily.photosynthesis + daily.consumption + daily.Air
daily.to_csv(out_dir / ('bgc_terms_daily_' + tag_out + '.csv'))
print('\nRECORD MEAN [kmol O2/d]')
print(daily.mean().to_string(float_format=lambda x: '%9.1f' % x))

fig, ax = plt.subplots(figsize=(11, 4.5))
for c, col in [('photosynthesis', '#7a0f3a'), ('consumption', '#f4a6c6'),
               ('Air', '#1b5e20'), ('sum', 'k')]:
    ax.plot(daily.index, daily[c], color=col, lw=1.2 if c == 'sum' else 0.9, label=c)
ax.axhline(0, color='k', lw=0.5)
ax.set_ylabel(r'kmol O$_2$ d$^{-1}$')
ax.set_title('Penn Cove west of Lovejoy: offline fennel.h O$_2$ terms (' + args.gtagex + ')')
ax.legend(fontsize=8, ncol=4, loc='upper left')
ax.grid(True, alpha=0.3)
ax.set_xlim(daily.index[0], daily.index[-1])
fig.tight_layout()
fig.savefig(out_dir / 'bgc_terms_daily.png', dpi=200, transparent=True)
plt.close(fig)

if len(pfns) == len(days):
    shutil.rmtree(part_dir)
    print('all days present: removed ' + str(part_dir))
else:
    print('%d of %d days present: kept %s (rerun to fill the gaps)' % (len(pfns), len(days), part_dir))
print('saved ' + str(nc_out))
