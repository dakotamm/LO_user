"""
Hypoxic-layer thickness and position, Penn Cove segments + head of Saratoga
Passage, on apogee. Plots: 20261228_hyp_thick_plot.py (Mac).

DATA  lowpassed.nc (one Godin-filtered field per day, 12:00 UTC).

REGIONS  the four wb1_pc1 TEF segments (seg_info_dict_wb1_pc1_trapsN00.p):
  pc_cp_m  inner cove        pc_cp_p  mid cove
  pc_lp_m  outer cove        pc_lp_p  head of Saratoga Passage
  (skagit_sp -> sp_mid)

THRESHOLDS  2, 3, 5 mg/L.

PER WATER COLUMN, PER DAY, PER THRESHOLD (stored for every water cell in a
rectangle around the four segments + PAD cells, clipped to wb.p):
  thick   sum of dz over every cell with DO < thresh (m). Counts all hypoxic
          cells, so a column with two separated hypoxic layers gets both.
  z_top   z (m, + up from MSL) of the upper face of the SHALLOWEST hypoxic cell
  z_bot   z of the lower face of the DEEPEST hypoxic cell
          -> depth of the top below the surface = zeta - z_top
          -> height of the top above the bed    = z_top + h
          -> layer on the bed                   <=> z_bot == -h
          -> one contiguous layer               <=> thick == z_top - z_bot
  NaN where the column has no hypoxic cell.
Plus zeta per cell per day.

PER SEGMENT, PER DAY: hypoxic and total water volume in 1 m z-bins (exact
overlap of each s-layer with each bin), i.e. hypoxic area at each depth =
V_hyp_bin / 1 m and its share of the water area at that depth.

OUTPUT  LO_output/DM_outs/20261228_hyp_thick/hyp_thick_<gtx>_<ds0>_<ds1>.npz
RESUMABLE  days are done in chunks of CHUNK, each saved to chunks_<...>/ as it
  finishes; a rerun skips finished chunks; the chunks are deleted at the end.

on apogee:
nohup python 20261228_hyp_thick_reduce.py > hyp_thick_reduce.log 2>&1 &
then: tail hyp_thick_reduce.log
to the Mac:
scp dakotamm@apogee.ocean.washington.edu:LO_output/DM_outs/20261228_hyp_thick/hyp_thick_wb1_t0_xn11abbur00_2024.01.01_2025.12.31.npz ~/LO_output/DM_outs/20261228_hyp_thick/
"""
import argparse
import shutil
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime
from pathlib import Path
from matplotlib.path import Path as MplPath

from lo_tools import Lfun, zrfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', default='wb1_t0_xn11abbur00', type=str)
parser.add_argument('-0', '--ds0', default='2024.01.01', type=str)
parser.add_argument('-1', '--ds1', default='2025.12.31', type=str)
args = parser.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
gtx, DATE0, DATE1 = args.gtagex, args.ds0, args.ds1

THRESH = [2.0, 3.0, 5.0]            # mg/L
DO_MMOL_TO_MGL = 32.0 / 1000.0      # mmol m-3 -> mg/L
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']   # inner -> Saratoga head
PAD = 6                             # cells of margin around the segments
ZBIN = 1.0                          # m, profile bin size
CHUNK = 50                          # days per checkpoint file
ROMS_OUT_KEYS = ['roms_out2', 'roms_out1', 'roms_out']   # first hit wins

out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_hyp_thick'
Lfun.make_dir(out_dir)
tag = '%s_%s_%s' % (gtx, DATE0, DATE1)
out_fn = out_dir / ('hyp_thick_%s.npz' % tag)
chunk_dir = out_dir / ('chunks_%s' % tag)
Lfun.make_dir(chunk_dir)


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

# profile bins in z (m, + up): from below the deepest segment bed to +3 m
zedges = np.arange(-np.ceil(h[seg >= 0].max() / ZBIN) * ZBIN, 3.0 + ZBIN, ZBIN)
nb = len(zedges) - 1


# ------------------------------------------------------------- one day ---
def reduce_day(fn):
    """Per-cell thick/z_top/z_bot (nth, nc), zeta (nc), profile volumes."""
    ds = xr.open_dataset(fn)
    t = pd.to_datetime(np.atleast_1d(ds.ocean_time.values)[-1])
    zeta = np.squeeze(ds.zeta.values)[cj, ci]
    do = np.squeeze(ds.oxygen.values)[:, cj, ci] * DO_MMOL_TO_MGL   # (N, nc)
    ds.close()

    zw = zrfun.get_z(h, zeta, S, only_w=True)          # (N+1, nc), + up
    dz = np.diff(zw, axis=0)
    good = np.isfinite(do)                             # NaN never counts

    nth = len(THRESH)
    thick = np.full((nth, nc), np.nan, np.float32)
    z_top = np.full((nth, nc), np.nan, np.float32)
    z_bot = np.full((nth, nc), np.nan, np.float32)
    hyps = []
    for it, th in enumerate(THRESH):
        hyp = good & (do < th)                         # (N, nc); k=0 is bottom
        hyps.append(hyp)
        anyh = hyp.any(axis=0)
        kb = np.argmax(hyp, axis=0)                    # deepest hypoxic cell
        kt = N - 1 - np.argmax(hyp[::-1], axis=0)      # shallowest hypoxic cell
        col = np.arange(nc)
        thick[it] = np.where(anyh, (dz * hyp).sum(axis=0), np.nan)
        z_top[it] = np.where(anyh, zw[kt + 1, col], np.nan)
        z_bot[it] = np.where(anyh, zw[kb, col], np.nan)

    # profiles: exact overlap (m) of every s-layer with every z-bin
    Vw = np.zeros((len(SEGS), nb))
    Vh = np.zeros((len(SEGS), nth, nb))
    for s in range(len(SEGS)):
        c = np.where(seg == s)[0]
        lo = np.maximum(zw[:-1, c, None], zedges[None, None, :-1])
        hi = np.minimum(zw[1:, c, None], zedges[None, None, 1:])
        ov = np.clip(hi - lo, 0, None) * area[c][None, :, None]   # m3
        Vw[s] = ov.sum(axis=(0, 1))
        for it in range(nth):
            Vh[s, it] = (ov * hyps[it][:, c, None]).sum(axis=(0, 1))
    return t, thick, z_top, z_bot, zeta.astype(np.float32), Vw, Vh


# ---------------------------------------------------- chunked, resumable ---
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
    out = dict(t=[], days=[], thick=[], z_top=[], z_bot=[], zeta=[], Vw=[], Vh=[])
    for ds_ in cdays:
        try:
            r = reduce_day(FN[ds_])
        except Exception as ex:
            bad.append((ds_, str(ex)))
            print('  ** %s failed: %s' % (ds_, ex))
            continue
        for k, v in zip(['t', 'thick', 'z_top', 'z_bot', 'zeta', 'Vw', 'Vh'], r):
            out[k].append(v)
        out['days'].append(ds_)
    tmp = chunk_dir / ('chunk_%03d.tmp.npz' % c)
    np.savez(tmp, days_req=np.array(cdays), days=np.array(out['days']),
             t=np.array(out['t'], dtype='datetime64[s]'),
             **{k: np.array(out[k]) for k in
                ['thick', 'z_top', 'z_bot', 'zeta', 'Vw', 'Vh']})
    tmp.rename(cfn)
    print('chunk %d/%d done (%s to %s)  %s'
          % (c + 1, len(chunks), cdays[0], cdays[-1],
             datetime.now().strftime('%H:%M:%S')), flush=True)

# --------------------------------------------------------------- assemble ---
parts = [np.load(chunk_dir / ('chunk_%03d.npz' % c)) for c in range(len(chunks))]
parts = [p for p in parts if len(p['days']) > 0]
cat = {k: np.concatenate([p[k] for p in parts]) for k in
       ['t', 'days', 'thick', 'z_top', 'z_bot', 'zeta', 'Vw', 'Vh']}
for p in parts:
    p.close()
np.savez(out_fn, **cat,
         cj=cj, ci=ci, lon=lon[cj, ci], lat=lat[cj, ci], h=h, area=area,
         seg=seg, segs=np.array(SEGS), thresh=np.array(THRESH), zedges=zedges,
         box=np.array([j0, j1, i0, i1]),
         info=np.array('%s lowpassed.nc %s-%s, made %s'
                       % (gtx, DATE0, DATE1,
                          datetime.now().isoformat(timespec='seconds'))))
shutil.rmtree(chunk_dir)
print('\nsaved %s (%d days)' % (out_fn, len(cat['days'])))
if bad:
    print('** %d days failed this pass, e.g. %s' % (len(bad), bad[:3]))

# ---------------------------------------------------------------- summary ---
print('\n%-8s %5s %9s %11s %9s %11s'
      % ('segment', 'mg/L', '% days', 'mean thick', 'max thick', 'mean h_top'))
for s, sk in enumerate(SEGS):
    m = seg == s
    a = area[m]
    for it, th in enumerate(THRESH):
        th_ = cat['thick'][:, it][:, m]                    # (nt, ncell)
        on = np.isfinite(th_)
        hit = on.any(axis=1)
        # area-weighted over hypoxic columns, then averaged over hypoxic days
        mth = np.nansum(np.where(on, th_, 0) * a, axis=1) / np.maximum((on * a).sum(axis=1), 1)
        htop = cat['z_top'][:, it][:, m] + h[m]
        mht = np.nansum(np.where(on, htop, 0) * a, axis=1) / np.maximum((on * a).sum(axis=1), 1)
        print('%-8s %5g %8.0f%% %10.2f m %8.2f m %10.2f m'
              % (sk, th, 100 * hit.mean(),
                 mth[hit].mean() if hit.any() else np.nan,
                 np.nanmax(th_) if hit.any() else np.nan,
                 mht[hit].mean() if hit.any() else np.nan))
