"""
What the 20261229_pc_lobe_drivers.py 'lobe' numbers are, drawn: the 2024-25 mean RESIDUAL flow in Penn Cove and
the lateral exchange across the mouth section pc_lp, split as in that script.

(a) map: 2-yr mean depth-mean residual velocity (Godin bands cache of the pc_cove box, U_dm / V_dm, averaged onto
    rho points), with the sections and the 500 m disk of the inner-cove counter-clockwise cell used by
    20261027_pc_lobe_cavity.py (the EARLIER meaning of 'lobe').
(b) pc_lp, 2-yr mean residual u (+ INTO the cove), north at left, depth below the surface.
(c) its DEPTH-UNIFORM lateral part per face (q'_p / A_p, the column mean minus the section mean): Q_DU.
(d) its BAROCLINIC lateral part u_bc (zero depth mean per face, zero width mean per level): Q_BC.
Mean of the Godin residual = mean of the raw flow (the filter preserves the mean), so (b)-(d) are plain 2-yr means
of the tef2 extractions_avg q, DZ.

OUTPUT LO_output/DM_outs/20261229_pc_lobe_illustration/pc_lobe_illustration.png
run 20261229_pc_lobe_illustration.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import xarray as xr

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

GTAGEX = 'wb1_t0_xn11abbur00'
Ldir = Lfun.Lstart(gridname='wb1')
box_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'box'
tef_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_illustration'
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ map field: 2-yr mean depth-mean residual
B = xr.open_dataset(box_dir / 'pc_cove_2024.01.01_2025.12.31.nc')
lon, lat, mask = B.lon_rho.values, B.lat_rho.values, B.mask_rho.values
Z = np.load(box_dir / 'pc_cove_godin_bands_2024.01.01_2025.12.31.npz')
um, vm = np.nanmean(Z['U_dm'], 0), np.nanmean(Z['V_dm'], 0)        # (21, 31) u faces, (20, 32) v faces
ur = np.full(lon.shape, np.nan)
vr = np.full(lon.shape, np.nan)
ur[:, 1:-1] = 0.5 * (um[:, :-1] + um[:, 1:])
vr[1:-1, :] = 0.5 * (vm[:-1, :] + vm[1:, :])
ur[mask == 0], vr[mask == 0] = np.nan, np.nan
sp = np.hypot(ur, vr)

# ------------------------------------------------------------------ pc_lp section: mean residual and its split
X = xr.open_dataset(tef_dir / 'extractions_avg_2024.01.01_2025.12.31' / 'pc_lp.nc')
Q = np.nansum(X.q.values, axis=(1, 2))
sgn = np.sign(np.corrcoef(Q, np.gradient(np.nanmean(X.zeta.values, 1)))[0, 1])   # + into the cove
q = np.where(np.isfinite(X.q.values), sgn * X.q.values, 0.0).mean(0)              # (z, p) mean transport
DZ = np.where(np.isfinite(X.DZ.values), X.DZ.values, 0.0)
A = (DZ * X.dd.values[None, None, :]).mean(0)
dbot = np.cumsum(DZ[:, ::-1, :], axis=1)[:, ::-1, :].mean(0)                     # layer 0 = bottom
dmid = dbot - 0.5 * DZ.mean(0)
u = q / A
Qp, Ap = q.sum(0), A.sum(0)
Ubar = Qp.sum() / Ap.sum()
udu = Qp / Ap - Ubar                                                              # depth-uniform lateral [m/s]
ubc = u - (Qp / Ap)[None, :]
ubc = ubc - ((ubc * A).sum(1) / A.sum(1))[:, None]
Q_DU = 0.5 * np.abs(udu * Ap).sum()
Q_BC = 0.25 * np.abs(ubc * A).sum()
ST = xr.open_dataset(tef_dir / 'structure_2024.01.01_2025.12.31_wb1_pc1.nc')
flat, flon = ST['pc_lp_lat'].values, ST['pc_lp_lon'].values
ykm = (flat.max() - flat) * 110.57                                               # km from the north end
YY = np.broadcast_to(ykm[None, :], dmid.shape)
print('pc_lp 2-yr mean: net %.1f m3/s, depth-uniform lateral %.0f, baroclinic %.0f m3/s' % (Qp.sum(), Q_DU, Q_BC))

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(15, 12), layout='constrained')
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
ax = fig.add_subplot(gs[0, :2])
cs = ax.pcolormesh(lon, lat, 100 * sp, cmap='YlGnBu', vmin=0, vmax=6, shading='nearest')
fig.colorbar(cs, ax=ax, shrink=0.6, label='mean depth-mean residual speed [cm/s]', location='left')
ax.pcolormesh(lon, lat, np.where(mask == 0, 1.0, np.nan), cmap='Greys', vmin=0, vmax=8, shading='nearest')
Qv = ax.quiver(lon, lat, ur, vr, scale=0.16, scale_units='inches', width=0.0025, headwidth=4.5, headlength=5,
               headaxislength=4.5, pivot='mid', color='k', zorder=5)   # short arrows: ~0.25 in for 4 cm/s, so none overlap
ax.quiverkey(Qv, 0.1, 0.92, 0.03, '3 cm/s', labelpos='E')
for sn, col in [('pc_lp', 'magenta'), ('pc_lj', '0.3'), ('pc_cp', '0.3')]:
    xs, ys = ST[sn + '_lon'].values, ST[sn + '_lat'].values
    ax.plot(xs, ys, '-', c=col, lw=3 if sn == 'pc_lp' else 1.8, zorder=6)
    ax.text(xs.mean(), ys.max() + 0.0012, sn, ha='center', fontsize=9, fontweight='bold', color=col, zorder=7)
ylp = ST['pc_lp_lat'].values
ax.annotate('IN\n(north side)', xy=(-122.6545, ylp.max() - 0.003), xytext=(-122.647, ylp.max() - 0.001), fontsize=10,
            color='#D55E00', fontweight='bold', arrowprops=dict(color='#D55E00', width=1.5, headwidth=7), zorder=8)
ax.annotate('', xy=(-122.643, 48.2285), xytext=(-122.6535, 48.2285), arrowprops=dict(color='#0072B2', width=1.5, headwidth=7), zorder=8)
ax.text(-122.648, 48.2265, 'OUT\n(south side)', fontsize=10, color='#0072B2', fontweight='bold', ha='center', va='top', zorder=8)
dlon = 500 / (111320 * np.cos(np.deg2rad(48.226)))
ax.add_patch(matplotlib.patches.Ellipse((-122.708, 48.226), 2 * dlon, 2 * 500 / 110570, fill=False, ec='#CC79A7',
                                        lw=2, ls='--', zorder=7))
ax.text(-122.708, 48.2175, 'inner-cove counter-clockwise cell\n(20261027 "lobe": vorticity in this 500 m disk)',
        ha='center', va='top', fontsize=8, color='#CC79A7', fontweight='bold', zorder=8,
        bbox=dict(fc='w', ec='none', alpha=0.8, pad=1))
pfun.add_coast(ax, color='k', linewidth=0.5)
ax.set_xlim(-122.738, -122.638)
ax.set_ylim(48.211, 48.251)
pfun.dar(ax)
ax.set_title('(a) Penn Cove, 2024-25 mean depth-mean residual flow (%s)' % GTAGEX, fontsize=11)

lev = np.arange(-6, 6.5, 0.5)
ax = axb = fig.add_subplot(gs[1, 0])
cf = ax.contourf(YY, dmid, 100 * u, lev, cmap='RdBu_r', extend='both')
ax.contour(YY, dmid, 100 * u, [0], colors='k', linewidths=0.8)
ax.set_ylim(dmid.max() + 0.5, 0)
ax.set_title('(b) pc_lp mean residual u (+ INTO cove)\nnet %.0f m$^3$/s' % Qp.sum(), fontsize=10)
ax.set_xlabel('km from north end (N -> S)')
ax.set_ylabel('depth below surface [m]')

ax = fig.add_subplot(gs[1, 1])
ax.bar(ykm, 100 * udu, width=0.17, color=np.where(udu > 0, '#D55E00', '#0072B2'), edgecolor='k', lw=0.4)
ax.axhline(0, c='k', lw=0.6)
ax.grid(alpha=0.3)
ax.set_xlabel('km from north end (N -> S)')
ax.set_ylabel('column-mean u minus section mean [cm/s]')
ax.set_title('(c) DEPTH-UNIFORM lateral part (Q_DU)\nin on the north, out on the south: %.0f m$^3$/s each way' % Q_DU, fontsize=10)

ax = axd = fig.add_subplot(gs[1, 2])
ax.contourf(YY, dmid, 100 * ubc, lev, cmap='RdBu_r', extend='both')
ax.contour(YY, dmid, 100 * ubc, [0], colors='k', linewidths=0.8)
ax.set_ylim(dmid.max() + 0.5, 0)
ax.set_title('(d) BAROCLINIC lateral part u$_{bc}$ (Q_BC): %.0f m$^3$/s\n(zero depth mean per face, zero width mean per level)' % Q_BC, fontsize=10)
ax.set_xlabel('km from north end (N -> S)')
ax.set_ylabel('depth below surface [m]')
fig.colorbar(cf, ax=[axb, axd], label='u [cm/s], + into cove', shrink=0.8, location='bottom')

ax = fig.add_subplot(gs[0, 2])
ax.axis('off')
ax.text(0, 1, 'WHAT "LOBE" MEANT IN 20261229_pc_lobe_drivers.py\n\n'
        'the LATERAL exchange across the mouth\nsection pc_lp (and pc_lj): water comes IN\n'
        'on the north side and goes OUT on the south\n(panel a arrows, panels b-c), split into\n'
        '  Q_DU  the depth-uniform part (c)\n  Q_BC  the baroclinic part (d)\n'
        'computed DAILY from the Godin residual.\n\n'
        'NOT the same as the 20261027 "lobe":\nthe counter-clockwise cell inside the cove\n'
        '(dashed disk in a), measured as vorticity.\nThe mouth exchange feeds that cell from the\n'
        'north side, but the two are separate numbers.', va='top', fontsize=9.5, family='monospace')
fig.savefig(out_dir / 'pc_lobe_illustration.png', dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('saved', out_dir / 'pc_lobe_illustration.png')
