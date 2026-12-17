"""
Per-release retention curves inside Lovejoy (pc_lj), both kinds, for every
pcsrc release of a year (needs the pcsrc reduced files -> apogee):
  never  volume fraction of the water starting inside pc_lj that has NOT yet
         left (first exit; same definition as exits.p / 20261217_pc_lj_retention_wind.py)
  still  volume fraction that is inside pc_lj at hour t, whether or not it left
         and came back (re-entry counts)
still - never = water that left and came back.
Starters = cove cohort (pcmap twin) whose start cell is inside pc_lj (cove cells
with i <= 60); volume = release-tide volume (pcsrc_regions.release_tide_vol);
bottom third = cs0 <= -2/3. A particle with no position (J < 0) counts as not
inside. Hourly, 0 to -days.

Output: LO_output/DM_outs/20261217_pc_lj_retention_wind/retention_curves_<gtx>_<year>.p
  {sub_tag: dict(t0, never_all, still_all, never_bot, still_bot)} (float32, hourly)
Checkpoints to ..._partial.p after every release and resumes from it.
Copy the .p to the same folder on the Mac; 20261217_pc_lj_retention_wind.py
-metric still|both reads it.

apogee:
  nohup python 20261217_pc_lj_retention_curves.py > pc_lj_retention_curves.log 2>&1 &
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-year', default='2024')
p.add_argument('-days', type=float, default=14.0)
args = p.parse_args()

I_LJ = 60
Ldir = Lfun.Lstart(gridname='wb1')
red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_retention_wind'
Lfun.make_dir(out_dir)
out_fn = out_dir / ('retention_curves_%s_%s.p' % (args.gtx, args.year))
part_fn = out_dir / ('retention_curves_%s_%s_partial.p' % (args.gtx, args.year))

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                        / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
Vseg = segds.volume.to_pandas()
segds.close()

fns = sorted(red_dir.glob('[EF]_%s.*.p' % args.year))
OUT = pickle.load(open(part_fn, 'rb')) if part_fn.exists() else {}
print('%d reduced files; %d already done' % (len(fns), len(OUT)), flush=True)
for fn in fns:
    if fn.stem in OUT:
        continue
    D = pickle.load(open(fn, 'rb'))
    meta, P, H = D['meta'], D['P'], D['H']
    t0 = pd.Timestamp(meta['t0'])
    nf = min(meta['nf'], int(round(args.days * 24)) + 1)
    J = H['J'][:nf].astype(int); I = H['I'][:nf].astype(int)
    ok = J >= 0
    ins = ok & inside[np.where(ok, J, 0), np.where(ok, I, 0)]
    CS0 = np.where(H['CS'][0] == -32768, np.nan, H['CS'][0] / 1e4)
    w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
    m = np.where((P.cohort.values == 'cove') & ins[0])[0]
    insm = ins[:, m]
    never_in = np.logical_and.accumulate(insm, axis=0)          # inside at every frame so far
    rec = dict(t0=t0)
    for lk, sel in [('all', np.ones(len(m), bool)), ('bot', CS0[m] <= -2 / 3)]:
        ww = w[m][sel]
        rec['never_' + lk] = (never_in[:, sel] @ ww / ww.sum()).astype(np.float32)
        rec['still_' + lk] = (insm[:, sel] @ ww / ww.sum()).astype(np.float32)
    OUT[fn.stem] = rec
    pickle.dump(OUT, open(part_fn, 'wb'))
    print('  %-13s starters %4d (bot %4d)  never/still at 3 d: %.2f/%.2f (bot %.2f/%.2f)'
          % (fn.stem, len(m), int((CS0[m] <= -2 / 3).sum()), rec['never_all'][min(72, nf - 1)],
             rec['still_all'][min(72, nf - 1)], rec['never_bot'][min(72, nf - 1)], rec['still_bot'][min(72, nf - 1)]),
          flush=True)
pickle.dump(OUT, open(out_fn, 'wb'))
part_fn.unlink(missing_ok=True)
print('saved %s (%d releases)' % (out_fn, len(OUT)), flush=True)
