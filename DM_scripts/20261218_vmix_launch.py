"""
Tracker runs for the particle vertical-mixing check (2026-12-18), on apogee.

-what columns  TIER 1 emulator check. The real tracker, -exp vmix_columns_20261218
               -no_advection True: NP_COL particles evenly through each test
               column of vmix_test_columns_20261218.py, random walk only. -ndiv 12 (as all the
               pcmap / pcsrc runs) and -ndiv 60. 4 days from the start hour.
               Read by 20261218_vmix_columns.py -step plot.
-what twins    TIERS 2-3. -exp vmix_twins_20261218 (cove + upper Saratoga, seeded exactly as
               pcmap + pcsrc_spu) at the winter and low-DO first-flood release
               hours (F_2024.01.21, F_2024.08.30), 15 d like pcmap/pcsrc, in
               variants:
                 base   the tracker as run for pcmap / pcsrc (ndiv 12, turbulent)
                 lam    -laminar True: advection only, no random walk
                 nd60   -ndiv 60: 1-min step
               Read by 20261218_vmix_twins.py.

Folder names (tracker.py): vmix_columns_20261218_3d_sh<h>_nadv[_ndiv60]_<period>,
vmix_twins_20261218_3d[_laminar]_sh<h>[_ndiv60]_<period>. The new exp names keep these out of
every pcmap_3d* / pcsrc_spu_3d* glob.

One tracker command per run, a pool of -nproc, launches spaced by -stagger s
(every run writes the shared tracks2/exp_info.csv). RESTARTABLE: a run whose
row in vmix_timing.csv has returncode 0 and whose release file exists is
skipped; -redo ignores that.

Output: LO_output/DM_outs/20261218_vmix_launch/ (vmix_timing.csv, logs/)

On apogee:
  nohup python 20261218_vmix_launch.py -what both > vmix_launch.log 2>&1 &
"""
import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from lo_tools import Lfun

import vmix_test_columns_20261218 as vc

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-ro', type=int, default=2)
p.add_argument('-what', default='both', choices=['columns', 'twins', 'both'])
p.add_argument('-periods', default=','.join(vc.PERIODS))
p.add_argument('-variants', default='base,lam,nd60', help='twins variants')
p.add_argument('-dtt', type=int, default=15, help='twins days to track')
p.add_argument('-dtt_vmix', type=int, default=4, help='column-run days to track')
p.add_argument('-nproc', type=int, default=10)
p.add_argument('-stagger', type=float, default=5.0)
p.add_argument('-redo', action='store_true')
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_vmix_launch'
log_dir = out_dir / 'logs'
Lfun.make_dir(log_dir)
timing_fn = out_dir / 'vmix_timing.csv'
trk_code = Ldir['LO'] / 'tracker2'
trk_out = Ldir['LOo'] / 'tracks2' / args.gtx
VAR_FLAGS = {'base': [], 'lam': ['-laminar', 'True'], 'nd60': ['-ndiv', '60'],
             'nd180': ['-ndiv', '180']}

# ---- the run list: one dict per tracker command
runs = []
for per in args.periods.split(','):
    P = vc.PERIODS[per]
    if args.what in ['columns', 'both']:
        for nd in [12, 60]:
            name = 'vmix_columns_20261218_3d_sh%d_nadv%s_%s' % (P['sh'], '' if nd == 12 else '_ndiv%d' % nd, per)
            flags = ['-exp', 'vmix_columns_20261218', '-no_advection', 'True', '-dtt', str(args.dtt_vmix)]
            flags += [] if nd == 12 else ['-ndiv', str(nd)]
            runs.append(dict(name=name, date=P['date'], sh=P['sh'], sub_tag=per, flags=flags))
    if args.what in ['twins', 'both']:
        for v in args.variants.split(','):
            name = 'vmix_twins_20261218_3d%s_sh%d%s_%s' % ('_laminar' if v == 'lam' else '', P['sh'],
                                           '_ndiv%s' % VAR_FLAGS[v][1] if v.startswith('nd') else '', per)
            flags = ['-exp', 'vmix_twins_20261218', '-dtt', str(args.dtt)] + VAR_FLAGS[v]
            runs.append(dict(name=name, date=P['date'], sh=P['sh'], sub_tag=per, flags=flags))


def nc_path(r):
    return trk_out / r['name'] / ('release_%s.nc' % r['date'])


done = set()
if timing_fn.is_file() and not args.redo:
    T = pd.read_csv(timing_fn)
    done = set(T.name[T.returncode == 0])
todo = [r for r in runs if args.redo or not (r['name'] in done and nc_path(r).is_file())]
print('%d runs, %d to do, nproc %d' % (len(runs), len(todo), args.nproc))
for r in todo:
    print('  ' + r['name'])
sys.stdout.flush()

lock = threading.Lock()
last = [0.0]


def run_one(r):
    with lock:
        wait = args.stagger - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.time()
    cmd = [sys.executable, 'tracker.py', '-gtx', args.gtx, '-ro', str(args.ro), '-3d', 'True',
           '-d', r['date'], '-sh', str(r['sh']), '-clb', 'True', '-sub_tag', r['sub_tag']] + r['flags']
    log_fn = log_dir / ('%s.log' % r['name'])
    t0 = time.time()
    with open(log_fn, 'w') as f:
        f.write(' '.join(cmd) + '\n'); f.flush()
        rc = subprocess.run(cmd, cwd=trk_code, stdout=f, stderr=subprocess.STDOUT).returncode
    t1 = time.time()
    return dict(name=r['name'], date=r['date'], sh=r['sh'], seconds=round(t1 - t0, 1), returncode=rc,
                nc_ok=nc_path(r).is_file(), log=log_fn.name)


with ThreadPoolExecutor(max_workers=args.nproc) as ex:
    futs = [ex.submit(run_one, r) for r in todo]
    for k, fut in enumerate(as_completed(futs), 1):
        rec = fut.result()
        pd.DataFrame([rec]).to_csv(timing_fn, mode='a', index=False, header=not timing_fn.is_file())
        ok = rec['returncode'] == 0 and rec['nc_ok']
        print('[%d/%d] %-40s %8.0f s  %s' % (k, len(todo), rec['name'], rec['seconds'],
                                           'ok' if ok else 'FAILED, see logs/' + rec['log']))
        sys.stdout.flush()
print('timing: %s' % timing_fn)
