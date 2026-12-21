"""
Penn Cove west of Lovejoy: oxygen terms BELOW FIXED DEPTHS, for a DO budget of the
water deeper than Z m (the s-level "bottom third" is 2-7 m deep at the head of the
cove but 12-25 m deep at pc_lj, so it mixes very different water).

Same fennel.h terms as 20261218_pc_lj_do_bgc_terms.py (see its docstring for the
formulas; identical code here), integrated only over the water below z = -Z, for
several Z in one pass:

    ZLIST = 0 (= whole column incl. water above z = 0; must reproduce step 2), 5, 8, 10, 12, 15, 20 m

FIXED-DEPTH CUT  z = -Z is a geopotential surface (it does not move with the tide).
Each s-cell contributes the fraction of its thickness below -Z:
    f_k = clip((-Z - z_w[k]) / Hz_k, 0, 1)
assuming the tracer and rate are uniform inside the cell. SOD counts only where the
bottom is deeper than Z (h > Z). Air-sea is zero below any Z > 0.

STORED per hour (hour means, hh:30), for every Z:
    V      volume below Z [m3]
    O2     O2 content below Z [mmol]        -> storage (centred difference, Mac)
    P_new, P_reg, Nit, Rem, SOD, Air        [mmol O2 s-1], + = gain
The lateral flux through pc_lj below Z and the vertical-flux residual are done on
the Mac (20261221_pc_lj_do_zbudget.py) from extractions_avg.

OUTPUT  LO_output/DM_outs/20261221_pc_lj_do_zbudget_terms/<gtagex>/zterms_<ds0>_<ds1>.nc

RUN on apogee:
  nohup python 20261221_pc_lj_do_zbudget_terms.py -gtx wb1_t0_xn11abbur00 -ro 2 -0 2024.01.01 -1 2025.12.31 > pc_lj_do_zbudget_terms.log 2>&1 &
  check with: tail pc_lj_do_zbudget_terms.log
RESUME  finished days go to days_partial/<date>.npz; rerun the same command to continue.
TEST on the Mac (one local day; Z = 0 must match the step-2 test numbers):
  python 20261221_pc_lj_do_zbudget_terms.py -gtx wb1_t0_xn11ab -ro 0 -0 2024.03.01 -1 2024.03.01 -bury 0.5 -test True
"""

import argparse
import shutil
import sys
from datetime import datetime, timedelta
from time import time as Time

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun, zrfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', type=str, default='wb1_t0_xn11abbur00')
parser.add_argument('-ro', '--roms_out_num', type=int, default=2)
parser.add_argument('-0', '--ds0', type=str, default='2024.01.01')
parser.add_argument('-1', '--ds1', type=str, default='2025.12.31')
parser.add_argument('-bury', type=float, default=0.0)
parser.add_argument('-test', type=zfun.boolean_string, default=False)
args = parser.parse_args()

gridname, tag, ex_name = args.gtagex.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
if args.roms_out_num > 0:
    Ldir['roms_out'] = Ldir['roms_out' + str(args.roms_out_num)]
in_dir = Ldir['roms_out'] / args.gtagex

ZLIST = np.array([0, 5, 8, 10, 12, 15, 20], dtype=float)
SEGS = ['pc_cp_p', 'pc_cp_m']
TERMS = ['P_new', 'P_reg', 'Nit', 'Rem', 'SOD', 'Air']
rOxNO3, rOxNH4 = 138 / 16, 106 / 16
L2MOL = 1000.0 / 22.3916
A_O2, B_O2, C_O2, D_O2, E_O2 = 1953.4, 128.0, 3.9918, 0.050091, 0.0
OA = [2.00907, 3.22014, 4.05010, 4.94457, -0.256847, 3.88767]
OB = [-0.00624523, -0.00737614, -0.0103410, -0.00817083]
OC0 = -0.000000488682
VP = 1.7
K_KMOLD = 86400 / 1e6

out_dir = Ldir['LOo'] / 'DM_outs' / '20261221_pc_lj_do_zbudget_terms' / args.gtagex
part_dir = out_dir / 'days_partial'
tag_out = args.ds0 + '_' + args.ds1

# ------------------------------------------------------------------ domain
sid = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p')
ji = np.array([ji for sk in SEGS for ji in sid[sk]['ji_list']])
jj, ii = ji[:, 0], ji[:, 1]
j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
jl, il = jj - j0, ii - i0
ncell = len(jj)
print('domain %s: %d cells; Z = %s m' % ('+'.join(SEGS), ncell, ZLIST))

dt0 = datetime.strptime(args.ds0, Lfun.ds_fmt)
dt1 = datetime.strptime(args.ds1, Lfun.ds_fmt)
days = [dt0 + timedelta(days=n) for n in range((dt1 - dt0).days + 1)]


def avg_fn(day, nh):
    return in_dir / ('f' + day.strftime(Lfun.ds_fmt)) / ('ocean_avg_%04d.nc' % nh)


fn_first = next((avg_fn(d, 1) for d in days if avg_fn(d, 1).exists()), None)
if fn_first is None:
    print('*** no avg files under ' + str(in_dir))
    sys.exit()
if not args.test:
    part_dir.mkdir(parents=True, exist_ok=True)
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
salish = (((lon > -123.89) & (lat < 50.29) & (lat > 47.02)) |
          ((lon > -125.31) & (lon < -123.89) & (lat < 51.02) & (lat > 49.13)))
AttSW = np.where(salish, 3.0 * P['AttSW'], P['AttSW'])[jl, il]
dtd_model = P['dt'] / P['BioIter'] / 86400
hD, aD = h[jl, il], area[jl, il]
ZCUT = np.where(ZLIST == 0, 1e9, -ZLIST)      # Z = 0 means the whole column (incl. water above z = 0)
deepZ = hD[None, :] > ZLIST[:, None]          # (nZ, ncell): bottom below Z -> SOD counts


# ------------------------------------------------------------------ one hour
def one_hour(fn):
    with nc.Dataset(fn) as ds:
        g = lambda vn: ds[vn][0, ..., j0:j1, i0:i1].data[..., jl, il]
        t = float(ds['ocean_time'][0])
        zeta, swrad = g('zeta'), g('swrad')
        u2 = g('Uwind')**2 + g('Vwind')**2
        temp, salt = g('temp'), g('salt')
        NO3, NH4, chl, phy, SDeN, LDeN, O2 = [np.maximum(g(v), 0.0) for v in
            ('NO3', 'NH4', 'chlorophyll', 'phytoplankton', 'SdetritusN', 'LdetritusN', 'oxygen')]
    wet = temp[-1] != 0                       # dry cell-hours are written as 0
    temp = np.minimum(temp, 35.0)
    salt = np.maximum(salt, 0.0)
    zw = zrfun.get_z(hD, zeta, S, only_w=True)
    Hz = np.diff(zw, axis=0)
    vol = Hz * aD

    # ---- fennel.h rates [mmol O2 m-3 d-1], identical to step 2
    PARsur = P['PARfrac'] * swrad
    day = PARsur > 0
    Itop = PARsur.copy()
    Pn, Pr = np.zeros_like(Hz), np.zeros_like(Hz)
    c1, c2 = NH4 * P['K_NH4'], NO3 * P['K_NO3']
    inhNH4 = 1.0 / (1.0 + c1)
    for k in range(N - 1, -1, -1):
        Att = (AttSW + P['AttChl'] * chl[k] - 0.0065 * (salt[k] - 32.0)) * Hz[k]
        PAR = Itop * (1 - np.exp(-Att)) / Att
        fac1 = PAR * P['PhyIS']
        tPP = VP / np.sqrt(VP * VP + fac1 * fac1) * fac1
        Pn[k] = rOxNO3 * tPP * P['K_NO3'] * inhNH4[k] / (1 + c2[k] + 2 * np.sqrt(c2[k])) * phy[k] * NO3[k]
        Pr[k] = rOxNH4 * tPP * P['K_NH4'] / (1 + c1[k] + 2 * np.sqrt(c1[k])) * phy[k] * NH4[k]
        Itop = Itop * np.exp(-Att)
    Pn[:, ~day] = 0.0
    Pr[:, ~day] = 0.0
    Nit = -2.0 * P['NitriR'] * NH4 * np.where(day, O2 / (3.0 + O2), 1.0)
    Rem = -rOxNH4 * (P['SDeRRN'] * SDeN + P['LDeRRN'] * LDeN)
    keep = 1 - args.bury
    sod = np.zeros(ncell)                     # mmol m-2 d-1
    for w, C in ((P['wSDet'], SDeN[0]), (P['wLDet'], LDeN[0])):
        aerobic = dtd_model * w * C * keep / Hz[0] * rOxNH4 <= O2[0]
        sod -= np.where(aerobic, rOxNH4 * keep * w * C, 0.0)
    Ts, Ss = temp[-1], salt[-1]
    Sc = A_O2 - Ts * (B_O2 - Ts * (C_O2 - Ts * (D_O2 - Ts * E_O2)))
    TS = np.log((298.15 - Ts) / (273.15 + Ts))
    AA = (OA[0] + TS * (OA[1] + TS * (OA[2] + TS * (OA[3] + TS * (OA[4] + TS * OA[5]))))
          + Ss * (OB[0] + TS * (OB[1] + TS * (OB[2] + TS * OB[3]))) + OC0 * Ss * Ss)
    air = 0.31 * 24.0 / 100.0 * u2 * np.sqrt(660.0 / Sc) * (L2MOL * np.exp(AA) - O2[-1])

    # ---- fraction of each s-cell below z = -Z: (nZ, N, ncell)
    f = np.clip((ZCUT[:, None, None] - zw[None, :-1, :]) / Hz[None], 0.0, 1.0)
    fv = f * (vol * wet)[None]                # m3 below Z per cell
    out = {'time': t, 'ndry': int((~wet).sum()),
           'V': fv.sum(axis=(1, 2)), 'O2': (fv * O2[None]).sum(axis=(1, 2))}
    for name, r in zip(['P_new', 'P_reg', 'Nit', 'Rem'], (Pn, Pr, Nit, Rem)):
        out[name] = (fv * r[None]).sum(axis=(1, 2)) / 86400
    out['SOD'] = ((deepZ * (sod * wet * aD)[None]).sum(axis=1)) / 86400
    out['Air'] = np.where(ZLIST == 0, (air * wet * aD).sum() / 86400, 0.0)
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
    hrs = [one_hour(fn) for fn in fns]
    rec = {'time': np.array([o['time'] for o in hrs]), 'ndry': np.array([o['ndry'] for o in hrs])}
    for key in ['V', 'O2'] + TERMS:
        rec[key] = np.stack([o[key] for o in hrs])          # (24, nZ)
    if args.test:
        print('\nTEST day %s (%.1f s)' % (dstr, Time() - tt0))
        tab = pd.DataFrame({key: rec[key].mean(axis=0) * K_KMOLD for key in TERMS}, index=ZLIST)
        tab['V km3'] = rec['V'].mean(axis=0) / 1e9
        tab['DO mg/L'] = (rec['O2'] / rec['V']).mean(axis=0) * 32 / 1000
        tab.index.name = 'Z [m]'
        print('terms in kmol O2/d')
        print(tab.to_string(float_format=lambda x: '%8.2f' % x))
        sys.exit()
    tmp = part_dir / (dstr + '_tmp.npz')
    np.savez(tmp, **rec)
    tmp.rename(pfn)
    if dd % 10 == 0:
        print('%s done (%d/%d), %.1f min elapsed' % (dstr, dd + 1, len(days), (Time() - tt0) / 60))
        sys.stdout.flush()
print('loop finished, %d days missing, %.1f min' % (nmiss, (Time() - tt0) / 60))

# ------------------------------------------------------------------ combine
pfns = sorted(part_dir.glob('????.??.??.npz'))
R = [dict(np.load(f)) for f in pfns]
cat = lambda key: np.concatenate([r[key] for r in R], axis=0)
dsx = xr.Dataset(coords={'time': pd.to_datetime(cat('time'), unit='s'), 'Z': ZLIST})
dsx['ndry'] = ('time', cat('ndry'))
for key in ['V', 'O2'] + TERMS:
    dsx[key] = (('time', 'Z'), cat(key))
dsx.attrs = {'domain': '+'.join(SEGS) + ' (west of pc_lj), water below z = -Z',
             'gtagex': args.gtagex, 'bury': args.bury, 'sign': '+ = O2 gain',
             'units': 'V m3; O2 mmol; terms mmol O2 s-1; hour means at hh:30',
             'source': '20261221_pc_lj_do_zbudget_terms.py'}
out_fn = out_dir / ('zterms_' + tag_out + '.nc')
dsx.to_netcdf(out_fn)
if len(pfns) == len(days):
    shutil.rmtree(part_dir)
    print('all days present: removed ' + str(part_dir))
else:
    print('%d of %d days present: kept %s (rerun to fill the gaps)' % (len(pfns), len(days), part_dir))
print('saved ' + str(out_fn))
