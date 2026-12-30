"""
HOURLY vertical O2 fluxes across fixed depths z = -Z for each Penn Cove / upper Saratoga segment,
to split the vertical' term of 20261230_pc_do_supply_split.py into advection and mixing.
AKs is written only to ocean_his (not ocean_avg), so this reads the his files (hourly snapshots).

At z = -Z, in every segment cell deeper than Z (h > Z), interpolated linearly in z between the
bracketing s_w levels:
    w       vertical velocity [m/s, + up] (his 'w', s_w)
    AKs     tracer diffusivity [m2/s] (s_w; ROMS uses AKs for salt and every passive/bio tracer)
    O2      O2 at the w levels (linear between rho levels; bottom/top w = bottom/top rho value)
    Fd      diffusive O2 flux INTO the water below -Z = + AKs dO2/dz [mmol m-2 s-1], built on the
            w levels as ROMS does: AKs_k (O2_k - O2_k-1) / (z_r,k - z_r,k-1)
STORED per hour, per Z and segment (sums over the cells, a = cell area):
    A    = sum a                       interface area [m2]
    Wa   = sum a w                     [m3/s, + up]   (check: -Wa = W = -Q_lat below Z)
    WOa  = sum a w O2                  [mmol/s, + up]
    Da   = sum a Fd                    [mmol/s, + down = into the layer]
    Oa   = sum a O2                    [mmol m-3 * m2]  -> area-mean interface O2 = Oa / A
    Ka   = sum a AKs                   [m4/s]           -> area-mean AKs = Ka / A
On the Mac, the advective part of vertical' (relative to the layer-mean DO_b) is
    -(WOa - Wa DO_b), and the mixing part is Da.

OUTPUT  LO_output/DM_outs/20261230_pc_do_vert_flux/<gtagex>/vflux_<ds0>_<ds1>.nc

RUN on apogee:
  nohup python 20261230_pc_do_vert_flux.py -gtx wb1_t0_xn11abbur00 -ro 2 -0 2024.01.01 -1 2024.12.31 > do_vert_flux.log 2>&1 &
  check with: tail do_vert_flux.log
RESUME  finished days go to days_partial/<date>.npz; rerun the same command.
TEST on the Mac (one local day; checks -Wa against Q_lat below 10 m through pc_cp from the
bur00 tef2 extraction, same physics):
  python 20261230_pc_do_vert_flux.py -gtx wb1_t0_xn11ab -ro 0 -0 2024.03.01 -1 2024.03.01 -test True
COPY to the Mac:
  scp apogee:LO_output/DM_outs/20261230_pc_do_vert_flux/wb1_t0_xn11abbur00/vflux_2024.01.01_2024.12.31.nc ~/LO_output/DM_outs/20261230_pc_do_vert_flux/wb1_t0_xn11abbur00/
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
parser.add_argument('-test', type=zfun.boolean_string, default=False)
args = parser.parse_args()

gridname, tag, ex_name = args.gtagex.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
if args.roms_out_num > 0:
    Ldir['roms_out'] = Ldir['roms_out' + str(args.roms_out_num)]
in_dir = Ldir['roms_out'] / args.gtagex

ZLIST = np.array([5, 10, 15, 20], dtype=float)
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
KEYS = ['A', 'Wa', 'WOa', 'Da', 'Oa', 'Ka']

out_dir = Ldir['LOo'] / 'DM_outs' / '20261230_pc_do_vert_flux' / args.gtagex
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

dt0 = datetime.strptime(args.ds0, Lfun.ds_fmt)
dt1 = datetime.strptime(args.ds1, Lfun.ds_fmt)
days = [dt0 + timedelta(days=n) for n in range((dt1 - dt0).days + 1)]


def his_fn(day, nh):
    return in_dir / ('f' + day.strftime(Lfun.ds_fmt)) / ('ocean_his_%04d.nc' % nh)


fn_first = next((his_fn(d, 1) for d in days if his_fn(d, 1).exists()), None)
if fn_first is None:
    print('*** no his files under ' + str(in_dir))
    sys.exit()
if not args.test:
    part_dir.mkdir(parents=True, exist_ok=True)
G, S, T = zrfun.get_basic_info(fn_first)
N = S['N']
with nc.Dataset(fn_first) as ds:
    h = ds['h'][j0:j1, i0:i1].data
    area = 1 / (ds['pm'][j0:j1, i0:i1].data * ds['pn'][j0:j1, i0:i1].data)
    mask = ds['mask_rho'][j0:j1, i0:i1].data
assert (mask[jl, il] == 1).all(), 'a segment cell is land in the run mask'
hD, aD = h[jl, il], area[jl, il]
deep = hD[None, :] > ZLIST[:, None]                     # (nZ, ncell): the interface exists
print('domain: %d cells; Z = %s m; cells deeper than Z per segment:' % (ncell, ZLIST))
for kz, z in enumerate(ZLIST):
    print('  Z %2g: ' % z + ', '.join('%s %d' % (sk, (deep[kz] & (sidx == n)).sum()) for n, sk in enumerate(SEGS)))
cols = np.arange(ncell)


# ------------------------------------------------------------------ one hour
def one_hour(fn):
    with nc.Dataset(fn) as ds:
        g = lambda vn: ds[vn][0, ..., j0:j1, i0:i1].data[..., jl, il]
        t = float(ds['ocean_time'][0])
        zeta, w, AKs = g('zeta'), g('w'), g('AKs')
        O2 = np.maximum(g('oxygen'), 0.0)
    zr, zw = zrfun.get_z(hD, zeta, S)                     # (N, ncell), (N+1, ncell)
    # O2 on the w levels (linear in z between rho levels)
    Ow = np.empty((N + 1, ncell))
    Ow[0], Ow[N] = O2[0], O2[N - 1]
    fr = (zw[1:N] - zr[:-1]) / (zr[1:] - zr[:-1])
    Ow[1:N] = O2[:-1] * (1 - fr) + O2[1:] * fr
    # diffusive flux into the water below each w level (+ down), ROMS stencil
    Fd = np.zeros((N + 1, ncell))
    Fd[1:N] = AKs[1:N] * (O2[1:] - O2[:-1]) / (zr[1:] - zr[:-1])
    out = {k: np.zeros((len(ZLIST), len(SEGS))) for k in KEYS}
    out['time'] = t
    for kz, z in enumerate(ZLIST):
        # rho cell k with zw[k] <= -Z < zw[k+1]
        k = np.clip((zw <= -z).sum(axis=0) - 1, 0, N - 1)
        f = np.clip((-z - zw[k, cols]) / (zw[k + 1, cols] - zw[k, cols]), 0, 1)
        at = lambda X: X[k, cols] * (1 - f) + X[k + 1, cols] * f
        a = aD * deep[kz]
        wi, Oi, Ki, Fi = at(w), at(Ow), at(AKs), at(Fd)
        for key, x in [('A', 1.0), ('Wa', wi), ('WOa', wi * Oi), ('Da', Fi), ('Oa', Oi), ('Ka', Ki)]:
            out[key][kz] = SM @ (a * x)
    return out


# ------------------------------------------------------------------ loop over days (resumable)
tt0 = Time()
nmiss = 0
for dd, day in enumerate(days):
    dstr = day.strftime(Lfun.ds_fmt)
    pfn = part_dir / (dstr + '.npz')
    if pfn.exists() and not args.test:
        continue
    fns = [his_fn(day, nh) for nh in range(1, 25)]       # 00:00 ... 23:00 of the day
    if not all(f.exists() for f in fns):
        nmiss += 1
        print('  missing his files for ' + dstr + ', skipped')
        continue
    hrs = [one_hour(fn) for fn in fns]
    rec = {'time': np.array([o['time'] for o in hrs])}
    for key in KEYS:
        rec[key] = np.stack([o[key] for o in hrs])           # (24, nZ, nseg)
    if args.test:
        print('\nTEST day %s (%.1f s)' % (dstr, Time() - tt0))
        kz = list(ZLIST).index(10.0)
        n = SEGS.index('pc_cp_m')
        A = rec['A'][:, kz, n]
        print('pc_cp_m, Z = 10: interface area %.3f km2' % (A[0] / 1e6))
        print('  day means: w %.2e m/s, interface DO %.2f mg/L, AKs %.2e m2/s'
              % ((rec['Wa'][:, kz, n] / A).mean(), (rec['Oa'][:, kz, n] / A).mean() * 32 / 1000,
                 (rec['Ka'][:, kz, n] / A).mean()))
        print('  day means [kmol O2/d]: advective down -WOa %.1f, mixing down Da %.1f'
              % (-rec['WOa'][:, kz, n].mean() * 86400 / 1e6, rec['Da'][:, kz, n].mean() * 86400 / 1e6))
        # volume check against the bur00 tef2 face fluxes through pc_cp below 10 m
        exf = (Ldir['LOo'] / 'extract' / 'wb1_t0_xn11abbur00' / 'tef2' /
               'extractions_avg_2024.01.01_2025.12.31' / 'pc_cp.nc')
        if exf.exists():
            ex = xr.open_dataset(exf).sel(time=slice(dstr.replace('.', '-'), dstr.replace('.', '-')))
            DZ = ex.DZ.values
            zwx = -ex.h.values[None, None, :] + np.concatenate([np.zeros((DZ.shape[0], 1, DZ.shape[2])),
                                                                np.cumsum(DZ, axis=1)], axis=1)
            Qout = np.nansum(ex.q.values * np.clip((-10 - zwx[:, :-1, :]) / DZ, 0, 1), axis=(1, 2))
            print('  volume check (hourly, his hh:00 vs avg hh:30): downward flux across 10 m (-sum a w) vs'
                  ' net lateral OUTflow below 10 m through pc_cp: r %.3f, day means %.1f vs %.1f m3/s'
                  % (np.corrcoef(-rec['Wa'][:, kz, n], Qout)[0, 1], -rec['Wa'][:, kz, n].mean(), Qout.mean()))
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
dsx = xr.Dataset(coords={'time': pd.to_datetime(cat('time'), unit='s'), 'Z': ZLIST, 'seg': SEGS})
for key in KEYS:
    dsx[key] = (('time', 'Z', 'seg'), cat(key))
dsx.attrs = {'domain': 'tef2 wb1_pc1 segments, interface z = -Z in cells with h > Z',
             'gtagex': args.gtagex, 'source': '20261230_pc_do_vert_flux.py (ocean_his snapshots, hh:00)',
             'units': 'A m2; Wa m3/s (+ up); WOa mmol/s (+ up); Da mmol/s (+ down, into the layer); '
                      'Oa mmol/m3*m2; Ka m4/s'}
out_dir.mkdir(parents=True, exist_ok=True)
out_fn = out_dir / ('vflux_' + tag_out + '.nc')
dsx.to_netcdf(out_fn)
if len(pfns) == len(days):
    shutil.rmtree(part_dir)
    print('all days present: removed ' + str(part_dir))
else:
    print('%d of %d days present: kept %s (rerun to fill the gaps)' % (len(pfns), len(days), part_dir))
print('saved ' + str(out_fn))
