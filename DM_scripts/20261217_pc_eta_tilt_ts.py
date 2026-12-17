"""
Quick look: surface tilt of Penn Cove, d(eta)/dx along the user's hand-drawn
pc_ew line (pc_lp end to the head), wb1_t0_xn11abbur00, one year (default 2024).

Cells: pc_ew densified every 20 m, each point to its nearest rho cell,
consecutive duplicates merged, x = mean along-line distance of the points in
the cell (km from the pc_lp end, + toward the head) -- same mapping as the
20261216 forcing stack, but every WET cell on the line (the ds/dx version
stops at h < 10 m; zeta needs no depth bin).
d(eta)/dx = least-squares slope of hourly zeta against x, in mm/km
(= 1e-6). + = surface higher at the head.

Panels: a hourly (grey) with the Godin-filtered subtidal tilt (black);
        b subtidal only, on its own scale. The two picked fortnights shaded.

Input: box/pc_cove_2024.01.01_2025.12.31.nc (hourly ocean_his snapshots)
Second figure: scatter of daily (12:00 UTC) subtidal tilt against subtidal
wind-stress magnitude, Godin(|tau|) from the ROMS-applied cove-mean stress
(20261112_pc_ind_var_ts/ind_var_ts.p, never recomputed from WRF), points
coloured by Godin(tau_al), the along-cove component (+ = toward the head).

Output: LO_output/DM_outs/20261217_pc_eta_tilt_ts/
        eta_tilt_<gtx>_<year>.png, eta_tilt_wind_scatter_<gtx>_<year>.png,
        eta_tilt_tau_al_scatter_<gtx>_<year>.png (tilt vs along-cove stress,
        OLS line), eta_tilt_tau_al_scatter_res_<gtx>_<year>.png (same, points
        coloured by residence time: per-release bottom-third first-exit time
        from 20261217_pc_lj_do_residence_ts.py, each release placed at the
        middle of its stay, t0 + res/2, then linearly interpolated to each noon), zeta_pc_ew_<gtx>.p (cache: hourly zeta at
        the line cells, whole record)

run 20261217_pc_eta_tilt_ts.py
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-year', default='2024')
args = p.parse_args()

YR = int(args.year)
J0, I0 = 209, 37                                  # pc_cove box origin in grid.nc
LAT = 48.23
Ldir = Lfun.Lstart(gridname='wb1')
box_fn = Ldir['LOo'] / 'extract' / args.gtx / 'box' / 'pc_cove_2024.01.01_2025.12.31.nc'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261217_pc_eta_tilt_ts'
Lfun.make_dir(out_dir)
cache_fn = out_dir / ('zeta_pc_ew_%s.p' % args.gtx)

# ---------------------------------------------------- pc_ew line cells ---
G = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
glon, glat, gh, gm = G.lon_rho.values, G.lat_rho.values, G.h.values, G.mask_rho.values
G.close()
KX, KY = 111.32 * np.cos(np.deg2rad(LAT)), 111.32
ew = pd.read_pickle(Ldir['LOo'] / 'section_lines' / 'pc_ew.p').astype(float)
EX, EY = ew.x.values * KX, ew.y.values * KY
seg = np.hypot(np.diff(EX), np.diff(EY))
cum = np.r_[0, np.cumsum(seg)]
pts = []
for k in range(len(seg)):
    n = int(seg[k] / 0.02)
    for f in np.arange(n) / n:
        pts.append((EX[k] + f * (EX[k + 1] - EX[k]), EY[k] + f * (EY[k + 1] - EY[k]), cum[k] + f * seg[k]))
bx_, by_ = glon[J0:J0 + 21, I0:I0 + 32] * KX, glat[J0:J0 + 21, I0:I0 + 32] * KY
c = []
for x, y, s in pts:
    j, i = np.unravel_index(np.argmin(np.hypot(bx_ - x, by_ - y)), bx_.shape)
    c.append((j + J0, i + I0, s))
cells = pd.DataFrame(c, columns=['j', 'i', 'x']).groupby(['j', 'i'], sort=False).x.mean().reset_index()
cells = cells[gm[cells.j, cells.i] == 1].reset_index(drop=True)
xk = cells.x.values
print('pc_ew: %d wet cells, x %.2f-%.2f km, h %.1f-%.1f m'
      % (len(cells), xk[0], xk[-1], gh[cells.j, cells.i].min(), gh[cells.j, cells.i].max()))

# ---------------------------------------------------- hourly zeta (cached) ---
if cache_fn.exists():
    Z = pd.read_pickle(cache_fn)
    print('read cache %s' % cache_fn.name)
else:
    bx = xr.open_dataset(box_fn)
    z = bx.zeta.values                            # (t, eta, xi), small: read it all
    Z = pd.DataFrame(z[:, cells.j.values - J0, cells.i.values - I0], index=pd.to_datetime(bx.ocean_time.values))
    bx.close()
    pd.to_pickle(Z, cache_fn)
    print('saved %s' % cache_fn)

Xc = xk - xk.mean()
tilt = pd.Series(1000 * (Z.values - Z.values.mean(axis=1, keepdims=True)) @ Xc / (Xc @ Xc), index=Z.index)  # mm/km
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    tilt_lp = pd.Series(zfun.lowpass(tilt.values, f='godin'), index=tilt.index)
tilt, tilt_lp = tilt[tilt.index.year == YR], tilt_lp[tilt_lp.index.year == YR]
print('d(eta)/dx %d [mm/km]: hourly std %.2f, range %.2f to %.2f; subtidal mean %+.3f, std %.3f, range %+.2f to %+.2f'
      % (YR, tilt.std(), tilt.min(), tilt.max(), tilt_lp.mean(), tilt_lp.std(), tilt_lp.min(), tilt_lp.max()))

_f = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261125_pc_seasonal_fortnights' / 'fortnights.p')
FORT = list(_f.loc[_f.t0.isin(pd.to_datetime(['2024-01-21 01:00', '2024-08-28 17:00'])),
                   ['t0', 't1']].itertuples(index=False, name=None))

# -------------------------------------------------------------- figure ---
FS = 13
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11.5, 5.6))
for ax, lab in zip(axes, 'ab'):
    for s0, s1 in FORT:
        if s0.year == YR or s1.year == YR:
            ax.axvspan(s0, s1, color='#c4c4c4', lw=0, zorder=-1)
    ax.axhline(0, color='k', lw=0.6)
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.tick_params(labelsize=FS - 2)
    ax.text(0.005, 0.93, lab, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold', va='top',
            path_effects=[pe.withStroke(linewidth=3, foreground='w')])
axes[0].plot(tilt.index, tilt, color='#9a9a9a', lw=0.3, label='hourly')
axes[0].plot(tilt_lp.index, tilt_lp, color='k', lw=1.2, label='subtidal (Godin)')
axes[0].set_ylabel('$\\partial\\eta/\\partial x$\n[mm km$^{-1}$]', fontsize=FS)
axes[0].legend(loc='upper right', fontsize=FS - 3, ncols=2, framealpha=0.9)
axes[1].plot(tilt_lp.index, tilt_lp, color='k', lw=1.4)
axes[1].set_ylabel('subtidal $\\partial\\eta/\\partial x$\n[mm km$^{-1}$]', fontsize=FS)
axes[1].text(0.995, 0.95, 'along pc_ew, %.1f km; + = surface higher at the head' % (xk[-1] - xk[0]),
             transform=axes[1].transAxes, ha='right', va='top', fontsize=FS - 4)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
axes[-1].set_xlim(pd.Timestamp('%d-01-01' % YR), pd.Timestamp('%d-01-01' % (YR + 1)))
fig.tight_layout(h_pad=0.4)
fig.align_ylabels(axes)
fn = out_dir / ('eta_tilt_%s_%d.png' % (args.gtx, YR))
fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('wrote %s' % fn)

# ---------------------------------------------- scatter vs wind magnitude ---
iv = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261112_pc_ind_var_ts' / 'ind_var_ts.p').reindex(Z.index)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    tmag = pd.Series(zfun.lowpass(np.hypot(iv.tau_ew.values, iv.tau_ns.values), f='godin'), index=Z.index)
    tal = pd.Series(zfun.lowpass(iv.tau_al.values, f='godin'), index=Z.index)
noon = tilt_lp.index[(tilt_lp.index.hour == 12)]
d = pd.DataFrame({'tilt': tilt_lp[noon], 'tmag': tmag[noon], 'tal': tal[noon]}).dropna()
r_mag = np.corrcoef(d.tmag, d.tilt)[0, 1]
r_al = np.corrcoef(d.tal, d.tilt)[0, 1]
print('scatter %d days: r(|tau|, tilt) = %+.2f; r(tau_al, tilt) = %+.2f' % (len(d), r_mag, r_al))
vm = float(np.abs(d.tal).quantile(0.98))
fig, ax = plt.subplots(figsize=(7.5, 5.6), layout='constrained')
ax.axhline(0, color='k', lw=0.6)
sc = ax.scatter(d.tmag, d.tilt, c=d.tal, cmap='RdBu_r', vmin=-vm, vmax=vm, s=22, ec='k', lw=0.3)
cb = fig.colorbar(sc, ax=ax, extend='both')
cb.set_label('subtidal along-cove $\\tau$ [Pa]\n+ = toward the head (up-cove)', fontsize=FS - 2)
ax.set_xlabel('subtidal wind-stress magnitude $|\\tau|$ [Pa]', fontsize=FS)
ax.set_ylabel('subtidal $\\partial\\eta/\\partial x$ [mm km$^{-1}$]\n+ = surface higher at the head', fontsize=FS)
ax.set_xlim(left=0)
ax.grid(color='lightgray', linestyle='--', alpha=0.5)
ax.tick_params(labelsize=FS - 2)
ax.text(0.98, 0.03, 'r = %+.2f (n = %d days, %d)' % (r_mag, len(d), YR), transform=ax.transAxes, ha='right',
        va='bottom', fontsize=FS - 2, bbox=dict(fc='w', ec='none', alpha=0.8))
fn = out_dir / ('eta_tilt_wind_scatter_%s_%d.png' % (args.gtx, YR))
fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('wrote %s' % fn)

# ---------------------------------------------- scatter vs along-cove stress ---
b1, b0 = np.polyfit(d.tal, d.tilt, 1)
H = float(gh[cells.j, cells.i].mean())
print('tilt vs tau_al: r = %+.2f, slope %.1f mm/km per Pa (steady set-up tau/(rho g H), H = %.1f m: %.1f)'
      % (r_al, b1, H, 1e6 / (1025 * 9.81 * H)))
fig, ax = plt.subplots(figsize=(7.5, 5.6), layout='constrained')
ax.axhline(0, color='k', lw=0.6)
ax.axvline(0, color='k', lw=0.6)
ax.scatter(d.tal, d.tilt, s=22, color='#4565e8', ec='k', lw=0.3, alpha=0.8)
xx = np.array([d.tal.min(), d.tal.max()])
ax.plot(xx, b0 + b1 * xx, '-', color='#e04256', lw=2, label='least squares')
ax.set_xlabel('subtidal along-cove wind stress $\\tau_{al}$ [Pa]\n+ = toward the head (up-cove)', fontsize=FS)
ax.set_ylabel('subtidal $\\partial\\eta/\\partial x$ [mm km$^{-1}$]\n+ = surface higher at the head', fontsize=FS)
ax.grid(color='lightgray', linestyle='--', alpha=0.5)
ax.tick_params(labelsize=FS - 2)
ax.text(0.98, 0.03, 'r = %+.2f, slope %.1f mm km$^{-1}$ Pa$^{-1}$\n(n = %d days, %d)' % (r_al, b1, len(d), YR),
        transform=ax.transAxes, ha='right', va='bottom', fontsize=FS - 2, bbox=dict(fc='w', ec='none', alpha=0.8))
fn = out_dir / ('eta_tilt_tau_al_scatter_%s_%d.png' % (args.gtx, YR))
fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('wrote %s' % fn)

# ------------------------------- same, coloured by residence time ---
RS = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_do_residence_ts'
                 / ('residence_%s_%d.csv' % (args.gtx, YR)), parse_dates=['t0'])
tmid = RS.t0 + pd.to_timedelta(RS.res_d / 2, unit='D')               # middle of the stay
o = np.argsort(tmid.values)
xt = mdates.date2num(tmid.values[o])
xd = mdates.date2num(d.index)
ok = (xd >= xt[0]) & (xd <= xt[-1])                                   # no extrapolation
d['res'] = np.where(ok, np.interp(xd, xt, RS.res_d.values[o]), np.nan)
dr = d.dropna(subset=['res'])
print('residence-coloured scatter: %d days; r(res, tilt) = %+.2f, r(res, tau_al) = %+.2f'
      % (len(dr), np.corrcoef(dr.res, dr.tilt)[0, 1], np.corrcoef(dr.res, dr.tal)[0, 1]))
fig, ax = plt.subplots(figsize=(7.5, 5.6), layout='constrained')
ax.axhline(0, color='k', lw=0.6)
ax.axvline(0, color='k', lw=0.6)
o2 = np.argsort(dr.res.values)                                        # long residence drawn on top
sc = ax.scatter(dr.tal.values[o2], dr.tilt.values[o2], c=dr.res.values[o2], cmap='viridis', vmin=0,
                vmax=float(np.ceil(dr.res.max())), s=24, ec='k', lw=0.3)
ax.plot(xx, b0 + b1 * xx, '-', color='#e04256', lw=2)
cb = fig.colorbar(sc, ax=ax)
cb.set_label('residence time [d]\n(bottom third inside pc_lj, first exit)', fontsize=FS - 2)
ax.set_xlabel('subtidal along-cove wind stress $\\tau_{al}$ [Pa]\n+ = toward the head (up-cove)', fontsize=FS)
ax.set_ylabel('subtidal $\\partial\\eta/\\partial x$ [mm km$^{-1}$]\n+ = surface higher at the head', fontsize=FS)
ax.grid(color='lightgray', linestyle='--', alpha=0.5)
ax.tick_params(labelsize=FS - 2)
ax.text(0.98, 0.03, 'n = %d days, %d' % (len(dr), YR), transform=ax.transAxes, ha='right', va='bottom',
        fontsize=FS - 2, bbox=dict(fc='w', ec='none', alpha=0.8))
fn = out_dir / ('eta_tilt_tau_al_scatter_res_%s_%d.png' % (args.gtx, YR))
fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
print('wrote %s' % fn)
