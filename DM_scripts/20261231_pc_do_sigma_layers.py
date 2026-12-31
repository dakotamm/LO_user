"""
HOURLY DO budget terms BELOW DENSITY SURFACES (sigma0 classes) for each Penn Cove / upper
Saratoga segment: item 1 of the supply-split review. Below a fixed depth, wind-driven up/down
displacement of the oxycline counts as vertical advection; below a density surface it only changes
the layer's volume, so what is left crossing the surface is real transfer (mixing-driven).

LAYER for class sigma_c, per water column: the water attached to the bottom with sigma0 >= sigma_c.
  Going up from the bottom, the surface z_c is the first crossing to sigma0 < sigma_c, linear in z
  between rho points (dense water sitting above a lighter layer is not counted).
    bottom rho point already lighter  -> no layer in this column (z_c = -h)
    whole column at least sigma_c     -> layer reaches the surface (outcrop: z_c = zeta)
  f_k = clip((z_c - z_w[k]) / Hz_k, 0, 1) is the fraction of s-cell k in the layer (as the fixed-Z
  scripts, with z_c per column in place of -Z).
sigma0 from gsw (SA from SP at each cell's lon/lat and depth, CT from potential temperature).
CLASSES sigma0 = 18.0, 18.1, ... 24.5 (2024 bottom water at pc_cp/pc_lp: 1st-99th pctl 21.0-23.8).

PART 1, ocean_avg (hour means, hh:30), the same fennel.h code as 20261228_do_zbudget_segments_terms.py:
    V, O2                  layer volume [m3], O2 content [mmol]
    P_new, P_reg, Nit, Rem [mmol O2 s-1] in the layer
    SOD                    where the column has a layer;  Air  where the layer outcrops
    (river water is fresh and enters at the surface, so it is not counted below any class)
PART 2, ocean_his (snapshots, hh:00), at the surface z_c in columns where it is inside the water
column (layer present, not outcropping), linear in z between w levels as 20261230_pc_do_vert_flux.py:
    A   = sum a                interface area [m2]
    Da  = sum a AKs dO2/dz     [mmol/s, + down = into the layer], ROMS stencil
    Oa  = sum a O2             -> area-mean O2 on the surface = Oa / A
    Ka  = sum a AKs            -> area-mean AKs = Ka / A
    Za  = sum a z_c            -> area-mean surface height = Za / A  [m, negative down]
The Mac script (20261231_pc_do_sigma_split.py) adds the lateral flux below each class from the
tef2 sections and gets the cross-surface volume flux as dV/dt - Q_lat.

OUTPUT  LO_output/DM_outs/20261231_pc_do_sigma_layers/<gtagex>/sigma_<ds0>_<ds1>.nc

RUN on apogee:
  nohup python 20261231_pc_do_sigma_layers.py -gtx wb1_t0_xn11abbur00 -ro 2 -0 2024.01.01 -1 2024.12.31 > do_sigma_layers.log 2>&1 &
  check with: tail do_sigma_layers.log
RESUME  finished days go to days_partial/<date>.npz; rerun the same command.
TEST on the Mac (one local day, 50% burial, so bio terms differ from bur00):
  python 20261231_pc_do_sigma_layers.py -gtx wb1_t0_xn11ab -ro 0 -0 2024.03.01 -1 2024.03.01 -bury 0.5 -test True
COPY to the Mac:
  scp apogee:LO_output/DM_outs/20261231_pc_do_sigma_layers/wb1_t0_xn11abbur00/sigma_2024.01.01_2024.12.31.nc ~/LO_output/DM_outs/20261231_pc_do_sigma_layers/wb1_t0_xn11abbur00/
"""

import argparse
import shutil
import sys
from datetime import datetime, timedelta
from time import time as Time

import gsw
import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun, zrfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', type=str, default='wb1_t0_xn11abbur00')
parser.add_argument('-ro', '--roms_out_num', type=int, default=2)
parser.add_argument('-0', '--ds0', type=str, default='2024.01.01')
parser.add_argument('-1', '--ds1', type=str, default='2024.12.31')
parser.add_argument('-bury', type=float, default=0.0)
parser.add_argument('-test', type=zfun.boolean_string, default=False)
args = parser.parse_args()

gridname, tag, ex_name = args.gtagex.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
if args.roms_out_num > 0:
    Ldir['roms_out'] = Ldir['roms_out' + str(args.roms_out_num)]
in_dir = Ldir['roms_out'] / args.gtagex

SIG = np.round(np.arange(18.0, 24.5001, 0.1), 2)
NC = len(SIG)
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
TERMS = ['P_new', 'P_reg', 'Nit', 'Rem', 'SOD', 'Air']
KEYS_A = ['V', 'O2'] + TERMS
KEYS_H = ['A', 'Da', 'Oa', 'Ka', 'Za']
rOxNO3, rOxNH4 = 138 / 16, 106 / 16
L2MOL = 1000.0 / 22.3916
A_O2, B_O2, C_O2, D_O2, E_O2 = 1953.4, 128.0, 3.9918, 0.050091, 0.0
OA = [2.00907, 3.22014, 4.05010, 4.94457, -0.256847, 3.88767]
OB = [-0.00624523, -0.00737614, -0.0103410, -0.00817083]
OC0 = -0.000000488682
VP = 1.7
K_KMOLD = 86400 / 1e6

out_dir = Ldir['LOo'] / 'DM_outs' / '20261231_pc_do_sigma_layers' / args.gtagex
part_dir = out_dir / 'days_partial'
tag_out = args.ds0 + '_' + args.ds1

# ------------------------------------------------------------------ domain: cells of the 4 segments
sid = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p')
ji = np.array([ji for sk in SEGS for ji in sid[sk]['ji_list']])
sidx = np.concatenate([np.full(len(sid[sk]['ji_list']), n) for n, sk in enumerate(SEGS)])
jj, ii = ji[:, 0], ji[:, 1]
j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
jl, il = jj - j0, ii - i0
ncell = len(jj)
SM = np.stack([sidx == n for n in range(len(SEGS))]).astype(float)   # (nseg, ncell)
print('domain: %d cells; %d sigma0 classes %.1f-%.1f' % (ncell, NC, SIG[0], SIG[-1]))

dt0 = datetime.strptime(args.ds0, Lfun.ds_fmt)
dt1 = datetime.strptime(args.ds1, Lfun.ds_fmt)
days = [dt0 + timedelta(days=n) for n in range((dt1 - dt0).days + 1)]


def avg_fn(day, nh):
    return in_dir / ('f' + day.strftime(Lfun.ds_fmt)) / ('ocean_avg_%04d.nc' % nh)


def his_fn(day, nh):
    return in_dir / ('f' + day.strftime(Lfun.ds_fmt)) / ('ocean_his_%04d.nc' % nh)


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
    mask = ds['mask_rho'][j0:j1, i0:i1].data
assert (mask[jl, il] == 1).all(), 'a segment cell is land in the run mask'
salish = (((lon > -123.89) & (lat < 50.29) & (lat > 47.02)) |
          ((lon > -125.31) & (lon < -123.89) & (lat < 51.02) & (lat > 49.13)))
AttSW = np.where(salish, 3.0 * P['AttSW'], P['AttSW'])[jl, il]
dtd_model = P['dt'] / P['BioIter'] / 86400
hD, aD = h[jl, il], area[jl, il]
lonD, latD = lon[jl, il], lat[jl, il]
cols = np.arange(ncell)


def sigma0(salt, temp, zr):
    SA = gsw.SA_from_SP(np.maximum(salt, 0.0), -zr, lonD[None, :], latD[None, :])
    CT = gsw.CT_from_pt(SA, temp)
    return gsw.sigma0(SA, CT)


def surface(sg, zr, zeta):
    """Per class and column: z_c, and flags (layer present, outcrop). sg, zr (N, ncell)."""
    dense = sg[None, :, :] >= SIG[:, None, None]                    # (NC, N, ncell)
    allden = dense.all(axis=1)
    kk = np.where(allden, N, np.argmin(dense, axis=1))             # first lighter rho point from the bottom
    have = kk > 0
    out = allden
    k1 = np.clip(kk, 1, N - 1)
    s_lo, s_hi = sg[k1 - 1, cols], sg[k1, cols]                    # dense below, light above
    z_lo, z_hi = zr[k1 - 1, cols], zr[k1, cols]
    fr = np.clip((SIG[:, None] - s_lo) / np.where(s_hi != s_lo, s_hi - s_lo, -1e-12), 0, 1)
    zc = z_lo + fr * (z_hi - z_lo)
    zc = np.where(out, zeta[None, :], np.where(have, zc, -hD[None, :]))
    return zc, have, out


# ------------------------------------------------------------------ part 1: one avg hour
def one_avg(fn):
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
    zr, zw = zrfun.get_z(hD, zeta, S)
    Hz = np.diff(zw, axis=0)
    vol = Hz * aD

    # ---- fennel.h rates [mmol O2 m-3 d-1], identical to 20261228_do_zbudget_segments_terms.py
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

    # ---- layer below each class
    zc, have, out = surface(sigma0(salt, temp, zr), zr, zeta)
    f = np.clip((zc[:, None, :] - zw[None, :-1, :]) / Hz[None], 0.0, 1.0)     # (NC, N, ncell)
    vw = vol * wet
    seg = lambda x: x @ SM.T                                                   # (NC, ncell) -> (NC, nseg)
    res = {'time': t, 'V': seg(np.einsum('ckn,kn->cn', f, vw))}
    for name, r in zip(['O2', 'P_new', 'P_reg', 'Nit', 'Rem'], (O2, Pn, Pr, Nit, Rem)):
        res[name] = seg(np.einsum('ckn,kn->cn', f, vw * r))
    for name in ['P_new', 'P_reg', 'Nit', 'Rem']:
        res[name] = res[name] / 86400
    res['SOD'] = seg(have * (sod * wet * aD)[None]) / 86400
    res['Air'] = seg(out * (air * wet * aD)[None]) / 86400
    return res


# ------------------------------------------------------------------ part 2: one his hour
def one_his(fn):
    with nc.Dataset(fn) as ds:
        g = lambda vn: ds[vn][0, ..., j0:j1, i0:i1].data[..., jl, il]
        t = float(ds['ocean_time'][0])
        zeta, AKs = g('zeta'), g('AKs')
        temp, salt = np.minimum(g('temp'), 35.0), np.maximum(g('salt'), 0.0)
        O2 = np.maximum(g('oxygen'), 0.0)
    zr, zw = zrfun.get_z(hD, zeta, S)
    Ow = np.empty((N + 1, ncell))
    Ow[0], Ow[N] = O2[0], O2[N - 1]
    fr = (zw[1:N] - zr[:-1]) / (zr[1:] - zr[:-1])
    Ow[1:N] = O2[:-1] * (1 - fr) + O2[1:] * fr
    Fd = np.zeros((N + 1, ncell))
    Fd[1:N] = AKs[1:N] * (O2[1:] - O2[:-1]) / (zr[1:] - zr[:-1])
    zc, have, out = surface(sigma0(salt, temp, zr), zr, zeta)
    inside = have & ~out                                                       # (NC, ncell)
    k = np.clip((zw[None, :, :] <= zc[:, None, :]).sum(axis=1) - 1, 0, N - 1)  # (NC, ncell)
    fz = np.clip((zc - zw[k, cols]) / (zw[k + 1, cols] - zw[k, cols]), 0, 1)
    at = lambda X: X[k, cols] * (1 - fz) + X[k + 1, cols] * fz
    a = aD[None, :] * inside
    res = {'time': t}
    for key, x in [('A', 1.0), ('Da', at(Fd)), ('Oa', at(Ow)), ('Ka', at(AKs)), ('Za', zc)]:
        res[key] = (a * x) @ SM.T
    return res


# ------------------------------------------------------------------ loop over days (resumable)
tt0 = Time()
nmiss = 0
for dd, day in enumerate(days):
    dstr = day.strftime(Lfun.ds_fmt)
    pfn = part_dir / (dstr + '.npz')
    if pfn.exists() and not args.test:
        continue
    fa = [avg_fn(day, nh) for nh in range(1, 25)]
    fh = [his_fn(day, nh) for nh in range(1, 25)]          # 00:00 ... 23:00 of the day
    if not all(f.exists() for f in fa + fh):
        nmiss += 1
        print('  missing avg/his files for ' + dstr + ', skipped')
        continue
    ha = [one_avg(fn) for fn in fa]
    hh = [one_his(fn) for fn in fh]
    rec = {'time_avg': np.array([o['time'] for o in ha]), 'time_his': np.array([o['time'] for o in hh])}
    for key in KEYS_A:
        rec[key] = np.stack([o[key] for o in ha])            # (24, NC, nseg)
    for key in KEYS_H:
        rec[key] = np.stack([o[key] for o in hh])
    if args.test:
        print('\nTEST day %s (%.1f s)' % (dstr, Time() - tt0))
        for n, sk in enumerate(SEGS):
            V = rec['V'][:, :, n].mean(axis=0)
            A = rec['A'][:, :, n].mean(axis=0)
            tab = pd.DataFrame({'V km3': V / 1e9,
                                'DO mg/L': rec['O2'][:, :, n].mean(axis=0) / np.maximum(V, 1) * 32 / 1000,
                                'A km2': A / 1e6,
                                'z_c m': rec['Za'][:, :, n].mean(axis=0) / np.maximum(A, 1),
                                'DO_c mg/L': rec['Oa'][:, :, n].mean(axis=0) / np.maximum(A, 1) * 32 / 1000,
                                'AKs': rec['Ka'][:, :, n].mean(axis=0) / np.maximum(A, 1),
                                'mix kmol/d': rec['Da'][:, :, n].mean(axis=0) * K_KMOLD,
                                'SOD kmol/d': rec['SOD'][:, :, n].mean(axis=0) * K_KMOLD}, index=SIG)
            tab = tab[(tab['V km3'] > 0) & (tab['V km3'] < tab['V km3'].max() * 0.9999)]
            print('\n' + sk + ' (day means; classes with a partial layer)')
            print(tab.iloc[::3].to_string(float_format=lambda x: '%9.3g' % x))
            assert (np.diff(rec['V'][:, :, n], axis=1) <= 1e-6 * rec['V'][:, 0, n].max()).all(), 'V not monotone'
        print('\nV decreases with sigma_c in every hour and segment: OK')
        # compare with the fixed-Z budget volume below 10 m (bur00 extraction, same physics)
        stf = (Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments_terms' / 'wb1_t0_xn11abbur00' /
               'segterms_2024.01.01_2025.12.31.nc')
        if stf.exists():
            st = xr.open_dataset(stf).sel(time=slice(dstr.replace('.', '-'), dstr.replace('.', '-')), Z=10.0)
            n = SEGS.index('pc_cp_m')
            V10 = st.V.sel(seg='pc_cp_m').values.mean()
            Vc = rec['V'][:, :, n].mean(axis=0)
            c = np.argmin(np.abs(Vc - V10))
            print('pc_cp_m: volume below 10 m %.4f km3 (DO %.2f mg/L) ~ class sigma0 %.1f: %.4f km3 (DO %.2f mg/L),'
                  ' mean surface depth %.1f m'
                  % (V10 / 1e9, st.O2.sel(seg='pc_cp_m').values.mean() / V10 * 32 / 1000, SIG[c], Vc[c] / 1e9,
                     rec['O2'][:, c, n].mean() / Vc[c] * 32 / 1000,
                     -rec['Za'][:, c, n].mean() / rec['A'][:, c, n].mean()))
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
dsx = xr.Dataset(coords={'time_avg': pd.to_datetime(cat('time_avg'), unit='s'),
                         'time_his': pd.to_datetime(cat('time_his'), unit='s'), 'sig': SIG, 'seg': SEGS})
for key in KEYS_A:
    dsx[key] = (('time_avg', 'sig', 'seg'), cat(key))
for key in KEYS_H:
    dsx[key] = (('time_his', 'sig', 'seg'), cat(key))
dsx.attrs = {'domain': 'tef2 wb1_pc1 segments, bottom-attached water with sigma0 >= sig',
             'gtagex': args.gtagex, 'bury': args.bury, 'sign': '+ = O2 gain; Da + down (into the layer)',
             'units': 'V m3; O2 mmol; bio terms mmol O2 s-1 (avg, hh:30); A m2; Da mmol/s; Oa mmol/m3*m2; '
                      'Ka m4/s; Za m3 (his, hh:00)',
             'source': '20261231_pc_do_sigma_layers.py'}
out_dir.mkdir(parents=True, exist_ok=True)
out_fn = out_dir / ('sigma_' + tag_out + '.nc')
dsx.to_netcdf(out_fn)
if len(pfns) == len(days):
    shutil.rmtree(part_dir)
    print('all days present: removed ' + str(part_dir))
else:
    print('%d of %d days present: kept %s (rerun to fill the gaps)' % (len(pfns), len(days), part_dir))
print('saved ' + str(out_fn))
