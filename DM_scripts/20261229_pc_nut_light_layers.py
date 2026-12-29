"""
HOURLY near-surface nutrients and underwater light for each Penn Cove / upper Saratoga segment,
for the DO-consumption terciles (20261229_pc_do_consumption_terciles.py). The tef2 segments file
only has whole-column means, which hide surface nitrate drawdown.

segments  pc_cp_m, pc_cp_p, pc_lp_m, pc_lp_p (cells from seg_info_dict ji_list)
layers    surf  = top s-level
          up    = water above z = -ZU (default 10 m, incl. water above z = 0)
          all   = whole column
          f_up  = 1 - clip((-ZU - z_w[k]) / Hz_k, 0, 1), as in the zbudget scripts

STORED per hour (hour means, hh:30), per layer and segment:
    V                     wet volume of the layer [m3]
    NO3, NH4, chl, phy, temp, salt
                          volume-weighted means [mmol m-3, mg m-3, C, g/kg]
    PAR                   volume-weighted mean underwater PAR [W m-2], fennel.h attenuation:
                          (AttSW (x3 in the Salish box) + AttChl*Chl - 0.0065 (S - 32)) * Hz,
                          layer-mean light in each s-cell, PARsur = PARfrac * swrad
    fI                    light limitation tPP / Vp = fac1 / sqrt(Vp^2 + fac1^2), fac1 = PAR * PhyIS
                          (0 at night), volume-weighted mean
    LNO3, LNH4            nutrient limitation, the same forms the growth terms use:
                          LNO3 = c2 inhNH4 / (1 + c2 + 2 sqrt c2), LNH4 = c1 / (1 + c1 + 2 sqrt c1),
                          c1 = K_NH4 NH4, c2 = K_NO3 NO3, inhNH4 = 1 / (1 + c1)
    PARsur                area-weighted surface PAR per segment [W m-2] (layer-independent)
    dry cell-hours (written as 0 in ocean_avg) are dropped from every mean

OUTPUT  LO_output/DM_outs/20261229_pc_nut_light_layers/<gtagex>/nutlight_<ds0>_<ds1>.nc

RUN on apogee:
  nohup python 20261229_pc_nut_light_layers.py -gtx wb1_t0_xn11abbur00 -ro 2 -0 2024.01.01 -1 2024.12.31 > nut_light_layers.log 2>&1 &
  check with: tail nut_light_layers.log
RESUME  finished days go to days_partial/<date>.npz; rerun the same command.
TEST on the Mac (one local day):
  python 20261229_pc_nut_light_layers.py -gtx wb1_t0_xn11ab -ro 0 -0 2024.03.01 -1 2024.03.01 -test True
COPY to the Mac:
  scp apogee:LO_output/DM_outs/20261229_pc_nut_light_layers/wb1_t0_xn11abbur00/nutlight_2024.01.01_2024.12.31.nc ~/LO_output/DM_outs/20261229_pc_nut_light_layers/wb1_t0_xn11abbur00/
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
parser.add_argument('-1', '--ds1', type=str, default='2024.12.31')
parser.add_argument('-zu', type=float, default=10.0, help='upper-layer depth [m]')
parser.add_argument('-test', type=zfun.boolean_string, default=False)
args = parser.parse_args()

gridname, tag, ex_name = args.gtagex.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
if args.roms_out_num > 0:
    Ldir['roms_out'] = Ldir['roms_out' + str(args.roms_out_num)]
in_dir = Ldir['roms_out'] / args.gtagex

SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
LAYS = ['surf', 'up', 'all']
MVARS = ['NO3', 'NH4', 'chl', 'phy', 'temp', 'salt', 'PAR', 'fI', 'LNO3', 'LNH4']
VP = 1.7

out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_nut_light_layers' / args.gtagex
part_dir = out_dir / ('days_partial_zu%g' % args.zu)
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
print('domain: %d cells (%s); upper layer above %g m'
      % (ncell, ', '.join('%s %d' % (sk, len(sid[sk]['ji_list'])) for sk in SEGS), args.zu))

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
    P = {vn: float(np.squeeze(ds[vn][:])) for vn in ['AttSW', 'AttChl', 'PARfrac', 'PhyIS', 'K_NO3', 'K_NH4']}
    h = ds['h'][j0:j1, i0:i1].data
    lon = ds['lon_rho'][j0:j1, i0:i1].data
    lat = ds['lat_rho'][j0:j1, i0:i1].data
    area = 1 / (ds['pm'][j0:j1, i0:i1].data * ds['pn'][j0:j1, i0:i1].data)
    mask = ds['mask_rho'][j0:j1, i0:i1].data
assert (mask[jl, il] == 1).all(), 'a segment cell is land in the run mask'
salish = (((lon > -123.89) & (lat < 50.29) & (lat > 47.02)) |
          ((lon > -125.31) & (lon < -123.89) & (lat < 51.02) & (lat > 49.13)))
AttSW = np.where(salish, 3.0 * P['AttSW'], P['AttSW'])[jl, il]
hD, aD = h[jl, il], area[jl, il]


# ------------------------------------------------------------------ one hour
def one_hour(fn):
    with nc.Dataset(fn) as ds:
        g = lambda vn: ds[vn][0, ..., j0:j1, i0:i1].data[..., jl, il]
        t = float(ds['ocean_time'][0])
        zeta, swrad = g('zeta'), g('swrad')
        temp, salt = g('temp'), g('salt')
        NO3, NH4, chl, phy = [np.maximum(g(v), 0.0) for v in ('NO3', 'NH4', 'chlorophyll', 'phytoplankton')]
    wet = temp[-1] != 0                       # dry cell-hours are written as 0
    salt = np.maximum(salt, 0.0)
    zw = zrfun.get_z(hD, zeta, S, only_w=True)
    Hz = np.diff(zw, axis=0)
    vol = Hz * aD * wet[None, :]

    # ---- light, as fennel.h
    PARsur = P['PARfrac'] * swrad
    Itop = PARsur.copy()
    PAR = np.zeros_like(Hz)
    for k in range(N - 1, -1, -1):
        Att = (AttSW + P['AttChl'] * chl[k] - 0.0065 * (salt[k] - 32.0)) * Hz[k]
        PAR[k] = Itop * (1 - np.exp(-Att)) / Att
        Itop = Itop * np.exp(-Att)
    fac1 = PAR * P['PhyIS']
    fI = np.where(PARsur[None, :] > 0, fac1 / np.sqrt(VP * VP + fac1 * fac1), 0.0)
    c1, c2 = NH4 * P['K_NH4'], NO3 * P['K_NO3']
    LNO3 = c2 / (1 + c1) / (1 + c2 + 2 * np.sqrt(c2))
    LNH4 = c1 / (1 + c1 + 2 * np.sqrt(c1))
    fld = {'NO3': NO3, 'NH4': NH4, 'chl': chl, 'phy': phy, 'temp': temp, 'salt': salt,
           'PAR': PAR, 'fI': fI, 'LNO3': LNO3, 'LNH4': LNH4}

    # ---- layer weights (nlay, N, ncell)
    f_up = 1 - np.clip((-args.zu - zw[:-1]) / Hz, 0.0, 1.0)
    w_surf = np.zeros_like(Hz)
    w_surf[-1] = 1.0
    W = np.stack([w_surf, f_up, np.ones_like(Hz)]) * vol[None]
    seg = lambda x: x @ SM.T                                   # (nlay, ncell) -> (nlay, nseg)
    V = seg(W.sum(axis=1))
    out = {'time': t, 'V': V, 'PARsur': SM @ (PARsur * wet * aD) / np.maximum(SM @ (wet * aD), 1)}
    for name, x in fld.items():
        out[name] = seg((W * x[None]).sum(axis=1)) / np.maximum(V, 1e-9)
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
    rec = {'time': np.array([o['time'] for o in hrs]), 'PARsur': np.stack([o['PARsur'] for o in hrs])}
    for key in ['V'] + MVARS:
        rec[key] = np.stack([o[key] for o in hrs])          # (24, nlay, nseg)
    if args.test:
        print('\nTEST day %s (%.1f s)' % (dstr, Time() - tt0))
        for n, sk in enumerate(SEGS):
            tab = pd.DataFrame({key: rec[key][:, :, n].mean(axis=0) for key in ['V'] + MVARS}, index=LAYS)
            tab['V'] = tab['V'] / 1e9
            print('\n%s (day means; V km3), PARsur %.1f W m-2' % (sk, rec['PARsur'][:, n].mean()))
            print(tab.to_string(float_format=lambda x: '%8.3f' % x))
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
dsx = xr.Dataset(coords={'time': pd.to_datetime(cat('time'), unit='s'), 'layer': LAYS, 'seg': SEGS})
dsx['PARsur'] = (('time', 'seg'), cat('PARsur'))
for key in ['V'] + MVARS:
    dsx[key] = (('time', 'layer', 'seg'), cat(key))
dsx.attrs = {'domain': 'tef2 wb1_pc1 segments; layers surf = top s-level, up = above z = -%g m, all = column' % args.zu,
             'gtagex': args.gtagex, 'zu': args.zu,
             'units': 'V m3; NO3 NH4 phy mmol m-3; chl mg m-3; PAR PARsur W m-2; fI LNO3 LNH4 0-1; hour means at hh:30',
             'source': '20261229_pc_nut_light_layers.py'}
out_dir.mkdir(parents=True, exist_ok=True)
out_fn = out_dir / ('nutlight_' + tag_out + '.nc')
dsx.to_netcdf(out_fn)
if len(pfns) == len(days):
    shutil.rmtree(part_dir)
    print('all days present: removed ' + str(part_dir))
else:
    print('%d of %d days present: kept %s (rerun to fill the gaps)' % (len(pfns), len(days), part_dir))
print('saved ' + str(out_fn))
