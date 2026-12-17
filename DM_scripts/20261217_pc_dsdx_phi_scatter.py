"""
Daily scatters (2024, wb1_t0_xn11abbur00) of the along-cove salinity gradient
and the stratification number from the 20261216 forcing stack, in the style of
the surface-tilt scatters (20261217_pc_eta_tilt_ts.py):
  a  ds/dx (pc_ew, 0-10 m) vs subtidal along-cove wind stress tau_al
  b  phi (potential energy anomaly, Lovejoy mid) vs tau_al
  c  ds/dx vs phi
All points coloured by residence time (bottom third inside pc_lj, first exit),
each release placed at the middle of its stay (t0 + res/2) and linearly
interpolated to each noon, as in the tilt scatter. Least-squares line + r per
panel. Same-day values (no lag).

Inputs (Mac):
  DM_outs/20261216_pc_forcing_stack/daily_<gtx>_2024.p     dsdx, phi (Godin, 12:00)
  DM_outs/20261112_pc_ind_var_ts/ind_var_ts.p              tau_al (ROMS stress)
  DM_outs/20261217_pc_lj_do_residence_ts/residence_<gtx>_2024.csv
Output: LO_output/DM_outs/20261217_pc_dsdx_phi_scatter/dsdx_phi_scatter_<gtx>_2024.png

run 20261217_pc_dsdx_phi_scatter.py
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
args = p.parse_args()

YR = 2024
Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_dsdx_phi_scatter'
Lfun.make_dir(out_dir)

D = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261216_pc_forcing_stack' / ('daily_%s_%d.p' % (args.gtx, YR)))
d = pd.DataFrame({'dsdx': D['dsdx'], 'phi': D['phi']})

iv = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    tal = pd.Series(zfun.lowpass(iv.tau_al.values, f='godin'), index=iv.index)
d['tal'] = tal.reindex(d.index)

RS = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_do_residence_ts'
                 / ('residence_%s_%d.csv' % (args.gtx, YR)), parse_dates=['t0'])
tmid = RS.t0 + pd.to_timedelta(RS.res_d / 2, unit='D')
o = np.argsort(tmid.values)
xt, xd = mdates.date2num(tmid.values[o]), mdates.date2num(d.index)
d['res'] = np.where((xd >= xt[0]) & (xd <= xt[-1]), np.interp(xd, xt, RS.res_d.values[o]), np.nan)
d = d.dropna()
print('%d days' % len(d))

FS = 13
LAB = {'tal': 'subtidal along-cove wind stress $\\tau_{al}$ [Pa]\n+ = toward the head (up-cove)',
       'dsdx': '$\\partial S_A/\\partial x$, pc_ew 0-10 m [g kg$^{-1}$ km$^{-1}$]\n+ = head saltier',
       'phi': '$\\phi$, Lovejoy mid [J m$^{-3}$]'}
PANELS = [('tal', 'dsdx'), ('tal', 'phi'), ('phi', 'dsdx')]
fig, axs = plt.subplots(1, 3, figsize=(18, 5.6), layout='constrained')
vmax = float(np.ceil(d.res.max()))
o2 = np.argsort(d.res.values)                     # long residence drawn on top
for ax, (xc, yc), lab in zip(axs, PANELS, 'abc'):
    x, y = d[xc].values, d[yc].values
    if xc == 'tal':
        ax.axvline(0, color='k', lw=0.6)
    if yc == 'dsdx':
        ax.axhline(0, color='k', lw=0.6)
    sc = ax.scatter(x[o2], y[o2], c=d.res.values[o2], cmap='viridis', vmin=0, vmax=vmax, s=24, ec='k', lw=0.3)
    b1, b0 = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    xx = np.array([x.min(), x.max()])
    ax.plot(xx, b0 + b1 * xx, '-', color='#e04256', lw=2)
    ax.text(0.98, 0.03, 'r = %+.2f' % r, transform=ax.transAxes, ha='right', va='bottom', fontsize=FS - 1,
            bbox=dict(fc='w', ec='none', alpha=0.8))
    ax.text(0.02, 0.97, lab, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold', va='top',
            path_effects=[pe.withStroke(linewidth=3, foreground='w')])
    ax.set_xlabel(LAB[xc], fontsize=FS - 1)
    ax.set_ylabel(LAB[yc], fontsize=FS - 1)
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.tick_params(labelsize=FS - 2)
    print('%s vs %s: r = %+.2f, slope %.4g' % (yc, xc, r, b1))
cb = fig.colorbar(sc, ax=axs, shrink=0.9, pad=0.01)
cb.set_label('residence time [d]\n(bottom third inside pc_lj, first exit)', fontsize=FS - 2)
fig.suptitle('%s %d, daily subtidal values (n = %d days)' % (args.gtx, YR, len(d)), fontsize=FS)
fn = out_dir / ('dsdx_phi_scatter_%s_%d.png' % (args.gtx, YR))
fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('wrote %s' % fn)
