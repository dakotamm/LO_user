"""
Pycnocline / halocline / thermocline / oxycline depth in every water column of
the Penn Cove segments + head of Saratoga Passage, on apogee. Plots:
20261228_pc_clines_plot.py (Mac). Section version: 20261228_pc_clines_sections.py.

DATA  lowpassed.nc (one Godin-filtered field per day, 12:00 UTC).

REGIONS  the four wb1_pc1 TEF segments (seg_info_dict_wb1_pc1_trapsN00.p):
  pc_cp_m  inner cove        pc_cp_p  mid cove
  pc_lp_m  outer cove        pc_lp_p  head of Saratoga Passage (skagit_sp -> sp_mid)
stored for every water cell in a rectangle around them + PAD, clipped to wb.p
(same box as 20261228_hyp_thick_reduce.py).

DEFINITION  identical to the section script (clines() is a verbatim copy):
weight per interface = property jump (sigma0/salt: stable jumps only; DO:
falling-with-depth only; temp: |jump|); z_50 = depth below the surface that
splits the weight in half; z_max = interface of largest gradient; W = total
weight (contrast). sigma0 from gsw at each cell's lon/lat.

OUTPUT  LO_output/DM_outs/20261228_pc_clines/clines_<gtx>_<ds0>_<ds1>.npz
  z50, zmax, W  (nt, 4, nc) float32, props order sigma0, salt, temp, DO
RESUMABLE  chunks of CHUNK days in chunks_<...>/, skipped on rerun, deleted at end.

on apogee:
nohup python 20261228_pc_clines_reduce.py > pc_clines_reduce.log 2>&1 &
then: tail pc_clines_reduce.log
to the Mac:
scp dakotamm@apogee.ocean.washington.edu:LO_output/DM_outs/20261228_pc_clines/clines_wb1_t0_xn11abbur00_2024.01.01_2025.12.31.npz ~/LO_output/DM_outs/20261228_pc_clines/
"""
import argparse
import shutil
import warnings
import gsw
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime
from pathlib import Path
from matplotlib.path import Path as MplPath

from lo_tools import Lfun, zrfun

warnings.simplefilter('ignore')
parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', default='wb1_t0_xn11abbur00', type=str)
parser.add_argument('-0', '--ds0', default='2024.01.01', type=str)
parser.add_argument('-1', '--ds1', default='2025.12.31', type=str)
args = parser.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
gtx, DATE0, DATE1 = args.gtagex, args.ds0, args.ds1

DO_MMOL_TO_MGL = 32.0 / 1000.0      # mmol m-3 -> mg/L
PROPS = ['sigma0', 'salt', 'temp', 'DO']
MODE = {'sigma0': 'down', 'salt': 'down', 'temp': 'abs', 'DO': 'up'}
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']   # inner -> Saratoga head
PAD = 6                             # cells of margin around the segments
CHUNK = 50                          # days per checkpoint file
ROMS_OUT_KEYS = ['roms_out2', 'roms_out1', 'roms_out']   # first hit wins

out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_clines'
Lfun.make_dir(out_dir)
tag = '%s_%s_%s' % (gtx, DATE0, DATE1)
out_fn = out_dir / ('clines_%s.npz' % tag)
chunk_dir = out_dir / ('chunks_%s' % tag)
Lfun.make_dir(chunk_dir)


# ------------------------------------------------------------ the clines ---
def clines(X, DZ, mode):
    """X, DZ (N, M): N sigma levels (k=0 bottom), M columns.
    Returns z_50, z_max, W (each (M,)); depths positive down from the surface.
    NaN where the column has NaN or no weight."""
    Dtop = np.cumsum(DZ[::-1], axis=0)[::-1]        # depth of each cell's bottom face
    d = Dtop[1:]                                     # interface k|k+1, (N-1, M)
    jump = X[:-1] - X[1:]                            # below minus above
    if mode == 'down':
        w = np.clip(jump, 0, None)
    elif mode == 'up':
        w = np.clip(-jump, 0, None)
    else:
        w = np.abs(jump)
    W = w.sum(axis=0)
    # z_max: largest gradient, not largest jump (levels are unevenly spaced)
    g = w / (0.5 * (DZ[:-1] + DZ[1:]))
    kmax = np.argmax(np.where(np.isfinite(g), g, -1), axis=0)
    col = np.arange(X.shape[1])
    z_max = d[kmax, col]
    # z_50: weighted median, surface first; linear between interfaces
    dr, wr = d[::-1], w[::-1]
    cdf = np.cumsum(wr, axis=0) / np.where(W > 0, W, 1)
    i1 = np.argmax(cdf >= 0.5, axis=0)
    i0 = np.maximum(i1 - 1, 0)
    c1, c0 = cdf[i1, col], np.where(i1 > 0, cdf[i0, col], 0.0)
    d1 = dr[i1, col]
    d0 = np.where(i1 > 0, dr[i0, col], d1)          # first interface: z_50 = its depth
    z_50 = d0 + (0.5 - c0) / np.where(c1 > c0, c1 - c0, 1) * (d1 - d0)
    bad = ~np.isfinite(W) | (W <= 0)
    for a in (z_50, z_max):
        a[bad] = np.nan
    return z_50, z_max, W


# ------------------------------------------------------------------ files ---
def find_files():
    """{'YYYY.MM.DD': lowpassed.nc path}; the first roms_out key wins."""
    days = {}
    for key in ROMS_OUT_KEYS:
        base = Ldir.get(key)
        if base is None or str(base).endswith('BLANK'):
            continue
        base = Path(base) / gtx
        if not base.is_dir():
            continue
        for run_dir in sorted(base.iterdir()):
            ds_ = run_dir.name[1:]
            fn = run_dir / 'lowpassed.nc'
            if (run_dir.name.startswith('f') and DATE0 <= ds_ <= DATE1
                    and ds_ not in days and fn.is_file()):
                days[ds_] = fn
    return dict(sorted(days.items()))


FN = find_files()
if not FN:
    raise SystemExit('no lowpassed.nc for %s between %s and %s' % (gtx, DATE0, DATE1))
DAYS = list(FN)
print('%s: %d days with lowpassed.nc, %s to %s' % (gtx, len(DAYS), DAYS[0], DAYS[-1]))

# -------------------------------------------------------------- geometry ---
# from the run's own output: the r0 runs use different bathymetry than grid.nc
fn0 = FN[DAYS[0]]
S = zrfun.get_basic_info(fn0, only_S=True)
N = S['N']
ds = xr.open_dataset(fn0)
lon, lat = ds.lon_rho.values, ds.lat_rho.values
h_all = ds.h.values
water_all = ds.mask_rho.values == 1
area_all = 1 / (ds.pm.values * ds.pn.values)
ds.close()

# segment label per grid cell (-1 = no segment)
sid = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2'
                     / 'seg_info_dict_wb1_pc1_trapsN00.p')
seg_all = np.full(lon.shape, -1, dtype=np.int8)
for s, sk in enumerate(SEGS):
    ji = np.array(sid[sk]['ji_list'])
    seg_all[ji[:, 0], ji[:, 1]] = s

# box = bounding rectangle of the segments + PAD; keep water inside wb.p
jj, ii = np.where(seg_all >= 0)
j0, j1 = max(jj.min() - PAD, 0), min(jj.max() + PAD + 1, lon.shape[0])
i0, i1 = max(ii.min() - PAD, 0), min(ii.max() + PAD + 1, lon.shape[1])
wbp = pd.read_pickle(Ldir['LOo'] / 'section_lines' / 'wb.p')
in_wb = MplPath(np.column_stack([wbp.x.values, wbp.y.values])).contains_points(
    np.column_stack([lon.ravel(), lat.ravel()])).reshape(lon.shape)
keep = np.zeros(lon.shape, bool)
keep[j0:j1, i0:i1] = True
keep &= water_all & (in_wb | (seg_all >= 0))   # segment cells always kept
cj, ci = np.where(keep)                  # the stored cells, in this order
h = h_all[cj, ci]
area = area_all[cj, ci]
seg = seg_all[cj, ci]
nc = len(cj)
print('box j %d:%d i %d:%d, %d stored water cells' % (j0, j1, i0, i1, nc))
for s, sk in enumerate(SEGS):
    m = seg == s
    print('  %-8s %5d cells %7.2f km2  max h %5.1f m'
          % (sk, m.sum(), area[m].sum() / 1e6, h[m].max()))
nlost = (seg_all >= 0).sum() - (seg >= 0).sum()
if nlost:
    print('  ** %d segment cells are land in this run and are dropped '
          '(expected only for runs on other bathymetry, e.g. r0)' % nlost)

lon_c, lat_c = lon[cj, ci], lat[cj, ci]


# ------------------------------------------------------------- one day ---
def reduce_day(fn):
    """z50, zmax, W (4, nc) for sigma0, salt, temp, DO; zeta (nc)."""
    ds = xr.open_dataset(fn)
    t = pd.to_datetime(np.atleast_1d(ds.ocean_time.values)[-1])
    zeta = np.squeeze(ds.zeta.values)[cj, ci]
    salt = np.squeeze(ds.salt.values)[:, cj, ci]
    temp = np.squeeze(ds.temp.values)[:, cj, ci]
    do = np.squeeze(ds.oxygen.values)[:, cj, ci] * DO_MMOL_TO_MGL   # (N, nc)
    ds.close()
    DZ = np.diff(zrfun.get_z(h, zeta, S, only_w=True), axis=0)    # (N, nc)
    SA = gsw.SA_from_SP(salt, 0, lon_c[None, :], lat_c[None, :])
    CT = gsw.CT_from_pt(SA, temp)
    X = {'sigma0': gsw.sigma0(SA, CT), 'salt': salt, 'temp': temp, 'DO': do}
    out = np.full((3, len(PROPS), nc), np.nan, np.float32)
    for k, pr in enumerate(PROPS):
        out[:, k] = np.array(clines(X[pr], DZ, MODE[pr]))
    return t, out[0], out[1], out[2], zeta.astype(np.float32)


# ---------------------------------------------------- chunked, resumable ---
KEYS = ['t', 'z50', 'zmax', 'W', 'zeta']
chunks = [DAYS[k:k + CHUNK] for k in range(0, len(DAYS), CHUNK)]
bad = []
for c, cdays in enumerate(chunks):
    cfn = chunk_dir / ('chunk_%03d.npz' % c)
    if cfn.is_file():
        try:
            with np.load(cfn) as z:
                if list(z['days_req']) == cdays:
                    print('chunk %d/%d already done' % (c + 1, len(chunks)))
                    continue
        except Exception:
            pass                                   # truncated by a kill: redo
    out = {k: [] for k in KEYS + ['days']}
    for ds_ in cdays:
        try:
            r = reduce_day(FN[ds_])
        except Exception as ex:
            bad.append((ds_, str(ex)))
            print('  ** %s failed: %s' % (ds_, ex))
            continue
        for k, v in zip(KEYS, r):
            out[k].append(v)
        out['days'].append(ds_)
    tmp = chunk_dir / ('chunk_%03d.tmp.npz' % c)
    np.savez(tmp, days_req=np.array(cdays), days=np.array(out['days']),
             t=np.array(out['t'], dtype='datetime64[s]'),
             **{k: np.array(out[k]) for k in KEYS[1:]})
    tmp.rename(cfn)
    print('chunk %d/%d done (%s to %s)  %s'
          % (c + 1, len(chunks), cdays[0], cdays[-1],
             datetime.now().strftime('%H:%M:%S')), flush=True)

# --------------------------------------------------------------- assemble ---
parts = [np.load(chunk_dir / ('chunk_%03d.npz' % c)) for c in range(len(chunks))]
parts = [p for p in parts if len(p['days']) > 0]
cat = {k: np.concatenate([p[k] for p in parts]) for k in KEYS + ['days']}
for p in parts:
    p.close()
np.savez(out_fn, **cat,
         cj=cj, ci=ci, lon=lon_c, lat=lat_c, h=h, area=area,
         seg=seg, segs=np.array(SEGS), props=np.array(PROPS),
         box=np.array([j0, j1, i0, i1]),
         info=np.array('%s lowpassed.nc %s-%s, made %s'
                       % (gtx, DATE0, DATE1,
                          datetime.now().isoformat(timespec='seconds'))))
shutil.rmtree(chunk_dir)
print('\nsaved %s (%d days)' % (out_fn, len(cat['days'])))
if bad:
    print('** %d days failed this pass, e.g. %s' % (len(bad), bad[:3]))

# ---------------------------------------------------------------- summary ---
print('\narea-weighted mean z_50 [m] per segment (all days)')
print('%-8s ' % 'segment' + ' '.join('%8s' % p for p in PROPS))
for s, sk in enumerate(SEGS):
    m = seg == s
    a = area[m]
    vals = []
    for k in range(len(PROPS)):
        z = cat['z50'][:, k][:, m]
        w = np.where(np.isfinite(z), a, 0)
        vals.append(np.nanmean(np.nansum(np.nan_to_num(z) * w, 1) / np.maximum(w.sum(1), 1e-9)))
    print('%-8s ' % sk + ' '.join('%8.2f' % v for v in vals))
