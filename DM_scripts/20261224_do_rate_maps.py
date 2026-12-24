"""
Per-cell maps of the fennel.h OXYGEN terms below fixed depths, for any set of the
pcsrc regions (default = the Penn Cove source-particle release area: the cove +
upper Saratoga). Question: is the DO consumption rate similar across the area?

Same offline fennel.h terms as 20261218_pc_lj_do_bgc_terms.py (formulas in its
docstring; the code below is identical), and the same fixed-depth cut as
20261221_pc_lj_do_zbudget_terms.py. Instead of summing over a control volume, every
water column is kept.

DOMAIN  cells of the pcsrc regions named by -regions (pcsrc_regions.py):
    cove   pc_cp_m + pc_cp_p + pc_lp_m (tef2 wb1_pc1 segments)
    spu    upper Saratoga = sp_head minus the cove
    skb    Skagit Bay;  south = lower Saratoga + Port Susan + Possession
  Each cell is labelled with its region, and cove cells with their segment.

FIXED-DEPTH CUT  z = -Z (geopotential, does not move with the tide), for every Z in
-Z (default 0,5,10,15,20,30,50). Z = 0 means the whole column, including water
above z = 0. Each s-cell counts the fraction of its thickness below -Z,
    f_k = clip((-Z - z_w[k]) / Hz_k, 0, 1).
Any layer between two cuts is a difference (e.g. top 5 m = Z0 - Z5).
SOD counts below Z only where h > Z. Air-sea is stored for the whole column only.

STORED  daily means of the hourly avg files, per cell [day, Z, cell]:
    P_new, P_reg, Nit, Rem   mmol O2 m-2 d-1 below Z   (+ = O2 gain)
    thick                    m of water below Z        (-> per-m3 rates on the Mac)
    O2, NO3, NH4, chl        content below Z, per m2   (-> layer-mean concentrations)
  and per [day, cell]:
    SOD, Air                 mmol O2 m-2 d-1
    O2_bot                   bottom-cell O2, mmol m-3 (mean over wet hours)
    nwet                     wet hours of 24
  Dry cell-hours (ocean_avg writes them as 0) contribute zero, so divide contents by
  thick (not by h) to get concentrations.

OUTPUT  LO_output/DM_outs/20261224_do_rate_maps/<gtagex>/do_rate_maps_<regions>_<ds0>_<ds1>.nc

RUN on apogee (-ro 2 = /dat2/dakotamm/LO_roms):
  nohup python 20261224_do_rate_maps.py -gtx wb1_t0_xn11abbur00 -ro 2 -0 2024.01.01 -1 2025.12.31 > do_rate_maps.log 2>&1 &
  check with: tail do_rate_maps.log
RESUME  finished days go to days_partial_<regions>/<date>.npz; rerun the same command.
TEST on the Mac (one local day of wb1_t0_xn11ab, 50% burial). The pc_cp_m + pc_cp_p
whole-column sum must match the 20261218 step-2 test (+485 kmol/d on 2024.03.01):
  python 20261224_do_rate_maps.py -gtx wb1_t0_xn11ab -ro 0 -0 2024.03.01 -1 2024.03.01 -bury 0.5 -test True
"""

import argparse
import pickle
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
parser.add_argument('-ro', '--roms_out_num', type=int, default=2)   # 2 = Ldir['roms_out2']
parser.add_argument('-0', '--ds0', type=str, default='2024.01.01')
parser.add_argument('-1', '--ds1', type=str, default='2025.12.31')
parser.add_argument('-regions', type=str, default='cove,spu')
parser.add_argument('-Z', type=str, default='0,5,10,15,20,30,50')
parser.add_argument('-bury', type=float, default=0.0)               # xn11abbur00: 0
parser.add_argument('-test', type=zfun.boolean_string, default=False)
args = parser.parse_args()

gridname, tag, ex_name = args.gtagex.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
if args.roms_out_num > 0:
    Ldir['roms_out'] = Ldir['roms_out' + str(args.roms_out_num)]
in_dir = Ldir['roms_out'] / args.gtagex
sys.path.append(str(Ldir['LOu'] / 'DM_scripts'))
import pcsrc_regions as pr

RLIST = args.regions.split(',')
ZLIST = np.array([float(z) for z in args.Z.split(',')])
assert ZLIST[0] == 0, 'the first Z must be 0 (whole column)'
VTERMS = ['P_new', 'P_reg', 'Nit', 'Rem']     # volume terms, + = O2 gain
CONTENTS = ['O2', 'NO3', 'NH4', 'chl']
rOxNO3, rOxNH4 = 138 / 16, 106 / 16
L2MOL = 1000.0 / 22.3916
A_O2, B_O2, C_O2, D_O2, E_O2 = 1953.4, 128.0, 3.9918, 0.050091, 0.0
OA = [2.00907, 3.22014, 4.05010, 4.94457, -0.256847, 3.88767]
OB = [-0.00624523, -0.00737614, -0.0103410, -0.00817083]
OC0 = -0.000000488682
VP = 1.7                                      # fennel.h PM edit
K_KMOLD = 86400 / 1e6                         # mmol/s -> kmol/d

rtag = '-'.join(RLIST)
tag_out = rtag + '_' + args.ds0 + '_' + args.ds1
out_dir = Ldir['LOo'] / 'DM_outs' / '20261224_do_rate_maps' / args.gtagex
part_dir = out_dir / ('days_partial_' + rtag)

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

# ------------------------------------------------------------------ domain (grid from the run output)
G, S, T = zrfun.get_basic_info(fn_first)
N = S['N']
wet_grid = G['mask_rho'] == 1
R = pr.regions(Ldir, G['lon_rho'], G['lat_rho'], wet_grid)
dom = np.zeros(wet_grid.shape, dtype=bool)
for rn in RLIST:
    dom |= R[rn]
jj, ii = np.nonzero(dom)
j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
jl, il = jj - j0, ii - i0                     # indices inside the sub-box
ncell = len(jj)
region = np.array(pr.RNAMES)[R['REGID'][jj, ii]]
seg = np.full(ncell, '', dtype=object)        # cove segment of each cove cell
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))
cell_of = {(j, i): n for n, (j, i) in enumerate(zip(jj, ii))}
for sk in pr.COVE_SEGS:
    for j, i in sid[sk]['ji_list']:
        if (j, i) in cell_of:
            seg[cell_of[(j, i)]] = sk
print('domain %s: %d cells (%s), box j %d:%d i %d:%d; Z = %s m'
      % (rtag, ncell, ', '.join('%s %d' % (rn, (region == rn).sum()) for rn in RLIST),
         j0, j1, i0, i1, ZLIST))

# ------------------------------------------------------------------ constants from the first file
with nc.Dataset(fn_first) as ds:
    P = {vn: float(np.squeeze(ds[vn][:])) for vn in
         ['AttSW', 'AttChl', 'PARfrac', 'PhyIS', 'K_NO3', 'K_NH4', 'NitriR',
          'SDeRRN', 'LDeRRN', 'wSDet', 'wLDet', 'dt', 'BioIter']}
print('parameters from ' + fn_first.name + ': ' +
      ', '.join('%s %g' % (k, v) for k, v in P.items()))
lonD, latD = G['lon_rho'][jj, ii], G['lat_rho'][jj, ii]
hD = G['h'][jj, ii]
aD = 1 / (G['pm'][jj, ii] * G['pn'][jj, ii])
salish = (((lonD > -123.89) & (latD < 50.29) & (latD > 47.02)) |
          ((lonD > -125.31) & (lonD < -123.89) & (latD < 51.02) & (latD > 49.13)))
AttSW = np.where(salish, 3.0 * P['AttSW'], P['AttSW'])
dtd_model = P['dt'] / P['BioIter'] / 86400    # bio step [d], for the SOD switch
ZCUT = np.where(ZLIST == 0, 1e9, -ZLIST)      # Z = 0 -> whole column (incl. water above z = 0)
deepZ = hD[None, :] > ZLIST[:, None]          # (nZ, ncell): bottom below Z -> SOD counts
print('AttSW_region in domain: %s; bury %.2f' % (np.unique(AttSW), args.bury))


# ------------------------------------------------------------------ one hour
def one_hour(fn):
    """Per-cell values for one hour: (nZ, ncell) integrals below each Z, (ncell,) others."""
    with nc.Dataset(fn) as ds:
        g = lambda vn: ds[vn][0, ..., j0:j1, i0:i1].data[..., jl, il]
        zeta, swrad = g('zeta'), g('swrad')
        u2 = g('Uwind')**2 + g('Vwind')**2
        temp, salt = g('temp'), g('salt')
        NO3, NH4, chl, phy, SDeN, LDeN, O2 = [np.maximum(g(v), 0.0) for v in
            ('NO3', 'NH4', 'chlorophyll', 'phytoplankton', 'SdetritusN', 'LdetritusN', 'oxygen')]
    wet = temp[-1] != 0                       # dry cell-hours are written as 0
    temp = np.minimum(temp, 35.0)
    salt = np.maximum(salt, 0.0)
    zw = zrfun.get_z(hD, zeta, S, only_w=True)   # (N+1, ncell)
    Hz = np.diff(zw, axis=0)

    # ---- fennel.h rates [mmol O2 m-3 d-1], identical to 20261218 step 2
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

    # ---- thickness of each s-cell below z = -Z: (nZ, N, ncell), zero in dry hours
    fH = np.clip((ZCUT[:, None, None] - zw[None, :-1, :]) / Hz[None], 0.0, 1.0) * (Hz * wet)[None]
    out = {'thick': fH.sum(axis=1)}
    for name, r in zip(VTERMS + CONTENTS, (Pn, Pr, Nit, Rem, O2, NO3, NH4, chl)):
        out[name] = (fH * r[None]).sum(axis=1)                  # per m2 below Z
    out['SOD'] = sod * wet
    out['Air'] = air * wet
    out['O2_bot'] = O2[0] * wet
    out['nwet'] = wet.astype(float)
    return out


# ------------------------------------------------------------------ loop over days (resumable)
KEYS = VTERMS + CONTENTS + ['thick', 'SOD', 'Air', 'O2_bot', 'nwet']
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
    acc = {k: 0.0 for k in KEYS}
    for f in fns:
        o = one_hour(f)
        for k in KEYS:
            acc[k] = acc[k] + o[k]
    rec = {k: (acc[k] / 24).astype(np.float32) for k in KEYS}
    rec['nwet'] = acc['nwet'].astype(np.int8)
    rec['O2_bot'] = np.where(acc['nwet'] > 0, acc['O2_bot'] / np.maximum(acc['nwet'], 1), np.nan).astype(np.float32)

    if args.test:
        print('\nTEST day %s (%.1f s for the day)' % (dstr, Time() - tt0))
        print('  %d dry cell-hours' % (24 * ncell - acc['nwet'].sum()))
        cmp = np.isin(seg, ['pc_cp_m', 'pc_cp_p'])
        tot = 0.0
        print('  pc_cp_m + pc_cp_p, whole column [kmol O2/d] (compare 20261218 step-2 test):')
        for n in VTERMS:
            x = (rec[n][0, cmp] * aD[cmp]).sum() / 1e6
            tot += x
            print('    %-6s %9.1f' % (n, x))
        for n in ['SOD', 'Air']:
            x = (rec[n][cmp] * aD[cmp]).sum() / 1e6
            tot += x
            print('    %-6s %9.1f' % (n, x))
        print('    %-6s %9.1f' % ('sum', tot))
        cons = rec['Nit'] + rec['Rem']                          # (nZ, ncell)
        print('  domain means by region, mmol O2 m-3 d-1 (water-column consumption + SOD, below Z):')
        for rn in RLIST:
            m = region == rn
            row = []
            for kz, Z in enumerate(ZLIST):
                V = (rec['thick'][kz, m] * aD[m]).sum()
                c = ((cons[kz, m] + rec['SOD'][m] * deepZ[kz, m]) * aD[m]).sum()
                row.append('Z%g %.2f' % (Z, c / V) if V > 0 else 'Z%g  -  ' % Z)
            print('    %-5s ' % rn + '  '.join(row))
        print('  thick(Z=0) - h: median %.2f m (tide), O2_bot range %.0f-%.0f mmol m-3'
              % (np.median(rec['thick'][0] - hD), np.nanmin(rec['O2_bot']), np.nanmax(rec['O2_bot'])))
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
Rd = [dict(np.load(f)) for f in pfns]
dvec = pd.to_datetime([f.stem for f in pfns], format='%Y.%m.%d')
dsx = xr.Dataset(coords={'day': dvec, 'Z': ZLIST, 'cell': np.arange(ncell)})
for name, val in [('j', jj), ('i', ii), ('lon', lonD), ('lat', latD), ('h', hD), ('area', aD),
                  ('region', region.astype(str)), ('seg', seg.astype(str))]:
    dsx[name] = ('cell', val)
for k in VTERMS + CONTENTS + ['thick']:
    dsx[k] = (('day', 'Z', 'cell'), np.stack([r[k] for r in Rd]))
for k in ['SOD', 'Air', 'O2_bot', 'nwet']:
    dsx[k] = (('day', 'cell'), np.stack([r[k] for r in Rd]))
dsx.attrs = {'gtagex': args.gtagex, 'regions': args.regions, 'bury': args.bury,
             'sign': '+ = O2 gain',
             'units': 'P_new/P_reg/Nit/Rem/SOD/Air: mmol O2 m-2 d-1 (below Z for the first four); '
                      'thick: m below Z; O2/NO3/NH4: mmol m-2 below Z; chl: mg m-2 below Z; '
                      'O2_bot: mmol m-3; all daily means of hourly ocean_avg, dry hours = 0',
             'Z': 'fixed geopotential cut z = -Z; Z = 0 = whole column incl. water above z = 0; '
                  'SOD belongs below Z only where h > Z',
             'source': '20261224_do_rate_maps.py, fennel.h (xn11abbur00) recomputed offline'}
out_dir.mkdir(parents=True, exist_ok=True)
nc_out = out_dir / ('do_rate_maps_' + tag_out + '.nc')
dsx.to_netcdf(nc_out)
print('saved ' + str(nc_out))

if len(pfns) == len(days):
    shutil.rmtree(part_dir)
    print('all days present: removed ' + str(part_dir))
else:
    print('%d of %d days present: kept %s (rerun to fill the gaps)' % (len(pfns), len(days), part_dir))
