"""
Recompute DO0 in existing pcsrc / pcmap reduced files with the correct rule
(cs_depth.at_cs: linear in z at the tracker's depth fraction cs), in place,
without re-reducing. Before 2026-12-02 the reduces interpolated oxygen at
s_rho = cs, which is the wrong level (up to ~5 mg/L off near the bed).

Per file: reads the history file the reduce used (meta['fn_his']), replaces
P['DO0'], keeps the old values as P['DO0_sigma'] and sets meta['do0_rule'] = 'z'.
Files already fixed are skipped, so it is resumable. Each file is written to a
temp name and then renamed.

  -which pcsrc | pcmap | both     -year 2024 (0 = all, from the file name)

On apogee:
  nohup python 20261202_fix_do0.py > fix_do0.log 2>&1 &
"""
import argparse
import os
import pickle
import re

import numpy as np
import xarray as xr

from lo_tools import Lfun

import cs_depth

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-which', default='both', choices=['pcsrc', 'pcmap', 'both'])
p.add_argument('-year', type=int, default=0)
args = p.parse_args()

Ldir = Lfun.Lstart()
dirs = {'pcsrc': Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx,
        'pcmap': Ldir['LOo'] / 'DM_outs' / '20261005_pcmap_reduce' / args.gtx}
todo = ['pcsrc', 'pcmap'] if args.which == 'both' else [args.which]

for which in todo:
    fns = sorted(dirs[which].glob('*.p'))
    if args.year:
        fns = [f for f in fns if re.search(r'_%d\.\d\d\.\d\d' % args.year, f.name)]
    print('%s: %d files in %s' % (which, len(fns), dirs[which]), flush=True)
    dmax, dmean = [], []
    for fn in fns:
        D = pickle.load(open(fn, 'rb'))
        if D['meta'].get('do0_rule') == 'z':
            continue
        P = D['P']
        ds = xr.open_dataset(D['meta']['fn_his'])
        V = cs_depth.sigma_info(ds)
        new = cs_depth.at_cs(ds.oxygen.values[0], P.cs0.values, P.j0.values.astype(int),
                             P.i0.values.astype(int), ds.h.values, V) * 32 / 1000
        ds.close()
        d = new - P.DO0.values
        P['DO0_sigma'] = P.DO0.values
        P['DO0'] = new
        D['meta']['do0_rule'] = 'z'
        tmp = fn.with_suffix('.tmp')
        pickle.dump(D, open(tmp, 'wb'), protocol=4)
        os.replace(tmp, fn)
        dmax.append(np.nanmax(np.abs(d))); dmean.append(np.nanmean(d))
        print('  %-50s DO0 change: mean %+.3f, max |%.2f| mg/L' % (fn.name, dmean[-1], dmax[-1]), flush=True)
    if dmax:
        print('%s: fixed %d files; mean change %+.3f mg/L, largest single change %.2f mg/L'
              % (which, len(dmax), np.mean(dmean), np.max(dmax)), flush=True)
