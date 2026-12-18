"""
vmix_test_columns_20261218.py -- shared settings for the 2026-12-18 check of
whether tracker2 particles mix too much in the vertical (the "vmix" tests).

COLS: test water columns (j, i) on the wb1 rho grid. Picked from grid.nc,
which matches wb1_t0 h and mask exactly (wb1_grid_vs_run_mask):
  inner    deepest cell of pc_cp_m (inner cove)        h 21.2 m
  shallow  inner cove, north shore                      h 10.3 m
  pc_lj    deepest cell on the Lovejoy line (i = 60)    h 25.5 m
  mouth    deepest cove cell at the mouth (i 67)        h 26.8 m
  spu      deepest upper-Saratoga (pc_lp_p) cell        h 94.8 m

PERIODS: start times = the winter and low-DO first-flood releases used in the
pc_lj source / retention work (F_2024.01.21, F_2024.08.30), so the column
tests and the 3-D twin runs share windows. sh = tracker -sh (UTC hour).

Imported by 20261218_vmix_columns.py, 20261218_vmix_launch.py,
20261218_vmix_twins.py and by LO_user/tracker2/experiments.py (exps 'vmix_columns_20261218' and 'vmix_twins_20261218').
"""
COLS = {'inner': (220, 52),
        'shallow': (221, 44),
        'pc_lj': (218, 60),
        'mouth': (220, 67),
        'spu': (194, 106)}

PERIODS = {'winter': dict(rel='F_2024.01.21', date='2024.01.21', sh=7),
           'lowDO': dict(rel='F_2024.08.30', date='2024.08.30', sh=20)}

NP_COL = 2000      # particles per column in exp vmix_columns_20261218 (no-advection check)
