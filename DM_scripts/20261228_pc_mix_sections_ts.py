"""
Time series of vertical mixing at the Penn Cove sections (pc_cp | pc_lj | pc_lp,
west to east) of wb1_t0_xn11abbur00, hourly 2024-2025, the companion of
20261228_pc_N2_sections_ts.py.

MIXING COEFFICIENTS from the GLS closure (ocean_his snapshots, pc_cove_mix box):
  AKs  salt (= scalar, density) eddy diffusivity [m2/s]
  AKv  eddy viscosity (momentum) [m2/s]
Both sit on the w-levels at rho points; each face gets the mean of the two rho cells
either side (as 20261104_pc_lp_akv_shear_ts.py). Only the INTERIOR w-levels are used
(1..N-1, between cell centres k-1 and k): the bed and surface w-levels hold boundary
values. Those layers are the same ones the N^2 and shear below are computed on.

N^2, S^2 on the layers between cell centres, from the pc_cove box at the same hours
(as 20261103_pc_section_Ri.py): sigma0 from TEOS-10, rho0 = 1025, full shear
S^2 = (du/dz)^2 + (dv/dz)^2 with u normal to the face and v along the section.

HOURLY SECTION NUMBERS, each also Godin-filtered (daily value at 12:00 UTC):
  AKs, AKv   xsec: area-weighted mean over every layer of every face
                   (weight = layer thickness between centres x face width)
             mid:  the two central faces (p = n/2-1, n/2), thickness-weighted
                   column mean of each, then averaged (as the N^2 script)
  B          buoyancy flux AKs * N^2 [m2/s3 = W/kg], same xsec and mid means:
             the rate turbulence works against stratification (the mixing rate)
  f_AKs      area share of the section with AKs > AKS_ACT (actively mixing)
  f_Ri       area share with Ri < 1/4 (N^2 < RI_CRIT * S^2; N^2 < 0 counts)

FIGURES  LO_output/DM_outs/20261228_pc_mix_sections_ts/
  mix_sections_ts.png          rows = sections, columns AKs | AKv: hourly (faint) + Godin
  buoyflux_sections_ts.png     rows = sections: B, xsec and mid
  mix_active_frac_ts.png       rows = sections: f_AKs and f_Ri
  AKs_mid_hovmoller.png        Godin mid-channel AKs(depth below surface, t), 1 m bins
  AKs_mid_hovmoller_hab.png    the same against height above the bed
  mix_sections_daily.csv       Godin values at 12:00 UTC, every section and metric
  mix_hourly.npz               cache of the hourly numbers (delete to recompute)

run 20261228_pc_mix_sections_ts.py
"""
import warnings

import gsw
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

warnings.simplefilter('ignore')
GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
FACES = {                                   # box indices, as 20261103_pc_section_shear.py
    'pc_cp': dict(XI_U=15, ETA=np.arange(13, 5, -1)),   # global i 52, j 222..215
    'pc_lj': dict(XI_U=23, ETA=np.arange(14, 6, -1)),   # global i 60, j 223..216
    'pc_lp': dict(XI_U=30, ETA=np.arange(19, 7, -1)),   # global i 67, j 228..217
}
SECTS = list(FACES)
G, RHO0 = 9.81, 1025.0
LON, LAT = -122.69, 48.23
BAK = 5.0e-6                                # model floor: BLANK.in AKV_BAK = AKT_BAK (temp, salt) = 5e-6
AKS_ACT = 1.0e-4                            # 'actively mixing' threshold, 20x the floor
RI_CRIT = 0.25
DBIN = 1.0                                  # Hovmoller bin [m]
BLK = 744                                   # hours per read (box chunks are 1 hour x whole box)

Ldir = Lfun.Lstart(gridname='wb1')
box = Ldir['LOo'] / 'extract' / GTAGEX / 'box'
mix_fn = box / ('pc_cove_mix_%s_%s.nc' % (DS0, DS1))
vel_fn = box / ('pc_cove_%s_%s.nc' % (DS0, DS1))
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_mix_sections_ts'
out_dir.mkdir(parents=True, exist_ok=True)
cache_fn = out_dir / 'mix_hourly.npz'


# ------------------------------------------------- hourly section numbers (cached) ---
def xmean(X, W):
    """Weighted mean over axes (1, 2); NaN (masked) entries get zero weight."""
    w = np.where(np.isfinite(X), W, 0)
    s = w.sum(axis=(1, 2))
    return np.nansum(X * w, axis=(1, 2)) / np.where(s > 0, s, np.nan)


def midmean(X, dzr, pm):
    """Thickness-weighted column mean of the two central faces, then their mean."""
    w = np.where(np.isfinite(X[:, :, pm]), dzr[:, :, pm], 0)
    s = w.sum(axis=1)
    return np.nanmean(np.nansum(X[:, :, pm] * w, axis=1) / np.where(s > 0, s, np.nan), axis=1)


METRICS = ['AKs_xsec', 'AKs_mid', 'AKv_xsec', 'AKv_mid', 'B_xsec', 'B_mid', 'f_AKs', 'f_Ri']
if cache_fn.exists():
    zc = np.load(cache_fn)
    T = pd.DatetimeIndex(zc['t'])
    HR = {sn: pd.DataFrame({m: zc[sn + '|' + m] for m in METRICS}, index=T) for sn in SECTS}
    PROF = {sn: {k: zc[sn + '|prof_' + k] for k in ['AKs', 'dep', 'hab']} for sn in SECTS}
else:
    mx, vb = xr.open_dataset(mix_fn), xr.open_dataset(vel_fn)
    T = pd.DatetimeIndex(mx.ocean_time.values)
    assert np.array_equal(mx.ocean_time.values, vb.ocean_time.values)
    nt, nw = len(T), mx.sizes['s_w']
    pn, hh = vb.pn.values, vb.h.values
    OUT = {sn: {m: np.full(nt, np.nan) for m in METRICS} for sn in SECTS}
    PROF = {sn: {k: np.full((nt, nw - 2, 2), np.nan, dtype='float32') for k in ['AKs', 'dep', 'hab']}
            for sn in SECTS}
    for t0 in range(0, nt, BLK):
        tt = slice(t0, min(t0 + BLK, nt))
        R = {vn: mx[vn].isel(ocean_time=tt).to_numpy().astype(float) for vn in ['AKs', 'AKv']}
        R.update({vn: vb[vn].isel(ocean_time=tt).to_numpy().astype(float)
                  for vn in ['u', 'v', 'salt', 'temp', 'z_rho', 'z_w', 'zeta']})
        for sn in SECTS:
            XI_U, ETA = FACES[sn]['XI_U'], FACES[sn]['ETA']
            IRM, IRP = XI_U, XI_U + 1                    # rho cells west and east of the face
            at_face = lambda a: a[..., ETA, :][..., [IRM, IRP]].mean(axis=-1)
            AKs, AKv = at_face(R['AKs'])[:, 1:-1], at_face(R['AKv'])[:, 1:-1]   # (t, k-1, p) interior w
            salt, temp, zr, zw = at_face(R['salt']), at_face(R['temp']), at_face(R['z_rho']), at_face(R['z_w'])
            zeta = at_face(R['zeta'])                                            # (t, p)
            dy = (1 / pn[ETA][:, [IRM, IRP]]).mean(axis=-1)                     # (p,) face width
            hf = hh[ETA][:, [IRM, IRP]].mean(axis=-1)                           # (p,) depth at the face
            u = R['u'][:, :, ETA, XI_U]                                          # (t, k, p) normal to the face
            v4 = [R['v'][:, :, ETA + dj][..., [IRM, IRP]] for dj in (-1, 0)]     # 2 x (t, k, p, 2)
            v = np.nan_to_num(np.concatenate(v4, axis=-1)).mean(axis=-1)         # along-section; land = 0

            # N^2, S^2 on the layers between cell centres k-1 and k (= interior w-level k)
            SA = gsw.SA_from_SP(salt, -zr, LON, LAT)
            sig = gsw.sigma0(SA, gsw.CT_from_pt(SA, temp))
            dzr = np.diff(zr, axis=1)                                            # (t, k-1, p) > 0
            N2 = -(G / RHO0) * np.diff(sig, axis=1) / dzr
            S2 = (np.diff(u, axis=1) / dzr)**2 + (np.diff(v, axis=1) / dzr)**2
            B = AKs * N2                                                         # buoyancy flux, layer by layer
            W = dzr * dy[None, None, :]                                          # layer area
            npf = len(ETA)
            pm = [npf // 2 - 1, npf // 2]
            o = OUT[sn]
            for nm, X in [('AKs', AKs), ('AKv', AKv), ('B', B)]:
                o[nm + '_xsec'][tt] = xmean(X, W)
                o[nm + '_mid'][tt] = midmean(X, dzr, pm)
            o['f_AKs'][tt] = xmean((AKs > AKS_ACT).astype(float), W)
            o['f_Ri'][tt] = xmean((N2 < RI_CRIT * S2).astype(float), W)       # S2 = 0 never divides
            # mid-channel profiles for the Hovmollers, on the interior w-levels
            zwi = zw[:, 1:-1, :][:, :, pm]
            PROF[sn]['AKs'][tt] = AKs[:, :, pm]
            PROF[sn]['dep'][tt] = zeta[:, None, pm] - zwi                         # depth below the surface
            PROF[sn]['hab'][tt] = zwi + hf[None, None, pm]                       # height above the bed
        print('  hours %d-%d of %d' % (tt.start, tt.stop, nt), flush=True)
        del R
    mx.close(), vb.close()
    HR = {sn: pd.DataFrame(OUT[sn], index=T) for sn in SECTS}
    sv = {'t': T.values}
    for sn in SECTS:
        sv.update({sn + '|' + m: OUT[sn][m] for m in METRICS})
        sv.update({sn + '|prof_' + k: PROF[sn][k] for k in PROF[sn]})
    np.savez(cache_fn, **sv)


# ------------------------------------------------------ Godin, daily at 12:00 ---
def godin_noon(a, t):
    """Godin along axis 0 (hourly snapshots stamped hh:00), sampled at 12:00."""
    f = zfun.lowpass(np.asarray(a, dtype=float), f='godin')
    i12 = np.where(t.hour.values == 12)[0]
    return f[i12], t[i12]


def to_bins(X, Z, zb):
    """Per day and face, interpolate X(level) onto the bins zb (Z ascending after sorting)."""
    H = np.full((X.shape[0], len(zb), X.shape[2]), np.nan)
    for i in range(X.shape[0]):
        for j in range(X.shape[2]):
            x, y = Z[i, :, j], X[i, :, j]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 1:
                o = np.argsort(x[ok])
                H[i, :, j] = np.interp(zb, x[ok][o], y[ok][o], left=np.nan, right=np.nan)
    return np.nanmean(H, axis=2)


DAY, HOV = {}, {}
for sn in SECTS:
    td = godin_noon(HR[sn]['AKs_xsec'].values, T)[1]
    DAY[sn] = pd.DataFrame({m: godin_noon(HR[sn][m].values, T)[0] for m in METRICS}, index=td)
    Af = godin_noon(PROF[sn]['AKs'], T)[0]
    HOV[sn] = {}
    for zk in ['dep', 'hab']:
        Zf = godin_noon(PROF[sn][zk], T)[0]
        zb = np.arange(0.5 * DBIN, np.nanmax(Zf) + DBIN, DBIN)
        HOV[sn][zk] = dict(t=td, z=zb, A=to_bins(Af, Zf, zb))

pd.concat({sn: DAY[sn] for sn in SECTS}, axis=1).to_csv(
    out_dir / 'mix_sections_daily.csv', float_format='%.4e')
print('\nGodin daily means (monthly min / max of the mean)')
for sn in SECTS:
    mo = DAY[sn].groupby(DAY[sn].index.month).mean()
    print(sn)
    for m in METRICS:
        print('  %-9s %.2e  (%.2e m%02d / %.2e m%02d)' % (
            m, DAY[sn][m].mean(), mo[m].min(), mo[m].idxmin(), mo[m].max(), mo[m].idxmax()))


# ---------------------------------------------------------------- figures ---
plt.close('all')
NAME = {'pc_cp': 'pc_cp (Coupeville)', 'pc_lj': 'pc_lj (middle)', 'pc_lp': 'pc_lp (mouth)'}
CM = {'xsec': 'k', 'mid': '#D55E00'}                 # Godin
CH = {'xsec': '0.72', 'mid': '#F5C29B'}              # hourly, light tints
LAB = {'xsec': 'cross-section mean', 'mid': 'mid-channel column mean'}
fmt = mdates.DateFormatter('%Y-%m')
NS = len(SECTS)


def ts_panel(ax, sn, cols, cm, ch, lab):
    for c in cols:
        ax.plot(HR[sn].index, HR[sn][c], color=ch[c], lw=0.3, zorder=1, rasterized=True)
    for c in cols:
        ax.plot(DAY[sn].index, DAY[sn][c], color=cm[c], lw=1.6, zorder=3, label=lab[c] + ' (Godin)')
    ax.grid(True, which='major', color='0.85', lw=0.6)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xlim(T[0], T[-1])


# 1. AKs | AKv
fig, axs = plt.subplots(NS, 2, figsize=(16, 3.2 * NS), sharex=True, sharey=True)
for i, sn in enumerate(SECTS):
    for j, vn in enumerate(['AKs', 'AKv']):
        ax = axs[i, j]
        ts_panel(ax, sn, [vn + '_xsec', vn + '_mid'],
                 {vn + '_' + k: CM[k] for k in CM}, {vn + '_' + k: CH[k] for k in CH},
                 {vn + '_' + k: LAB[k] for k in LAB})
        ax.axhline(BAK, color='k', lw=1, ls='--', label='model floor %.0e' % BAK)
        ax.set_yscale('log')
        ax.set_title('%s, %s' % (NAME[sn], 'AKs (salt diffusivity)' if vn == 'AKs' else 'AKv (viscosity)'),
                     loc='left', fontsize=11)
        if j == 0:
            ax.set_ylabel('[m$^2$ s$^{-1}$]')
hi = max(np.nanpercentile(HR[sn][c], 99.9) for sn in SECTS for c in ['AKs_xsec', 'AKs_mid', 'AKv_xsec', 'AKv_mid'])
axs[0, 0].set_ylim(0.6 * BAK, 1.5 * hi)
axs[0, 0].legend(ncol=3, fontsize=9, loc='lower left', bbox_to_anchor=(0, 1.1), frameon=False)
fig.suptitle('%s: GLS eddy diffusivity and viscosity at the Penn Cove sections, interior w-levels '
             '(light = hourly snapshots)' % GTAGEX, fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'mix_sections_ts.png', dpi=150, transparent=True)
plt.close(fig)

# 2. buoyancy flux B = AKs N^2
fig, axs = plt.subplots(NS, 1, figsize=(15, 3.2 * NS), sharex=True, sharey=True)
for ax, sn in zip(axs, SECTS):
    ts_panel(ax, sn, ['B_xsec', 'B_mid'], {'B_' + k: CM[k] for k in CM}, {'B_' + k: CH[k] for k in CH},
             {'B_' + k: LAB[k] for k in LAB})
    ax.set_yscale('log')
    ax.set_title(NAME[sn], loc='left', fontsize=11)
    ax.set_ylabel('$B$ = AKs $N^2$ [m$^2$ s$^{-3}$]')
lo = 0.5 * min(np.nanmin(DAY[sn][c].where(DAY[sn][c] > 0)) for sn in SECTS for c in ['B_xsec', 'B_mid'])
hi = max(np.nanpercentile(HR[sn][c], 99.9) for sn in SECTS for c in ['B_xsec', 'B_mid'])
axs[0].set_ylim(lo, 1.5 * hi)
axs[0].legend(ncol=2, fontsize=9, loc='lower left', bbox_to_anchor=(0, 1.08), frameon=False)
fig.suptitle('%s: buoyancy flux $B$ = AKs $N^2$ (layer by layer, then averaged) at the Penn Cove sections '
             '(light = hourly; hours with $B$ < 0 not drawn)' % GTAGEX, fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'buoyflux_sections_ts.png', dpi=150, transparent=True)
plt.close(fig)

# 3. actively mixing area shares
CMf = {'f_AKs': '#0072B2', 'f_Ri': '#D55E00'}
CHf = {'f_AKs': '#A9CDEB', 'f_Ri': '#F5C29B'}
LABf = {'f_AKs': 'area share with AKs > %.0e m$^2$ s$^{-1}$' % AKS_ACT, 'f_Ri': 'area share with Ri < 1/4'}
fig, axs = plt.subplots(NS, 1, figsize=(15, 3.2 * NS), sharex=True, sharey=True)
for ax, sn in zip(axs, SECTS):
    ts_panel(ax, sn, ['f_AKs', 'f_Ri'], CMf, CHf, LABf)
    ax.set_title(NAME[sn], loc='left', fontsize=11)
    ax.set_ylabel('share of section area')
axs[0].set_ylim(0, 1)
axs[0].legend(ncol=2, fontsize=9, loc='lower left', bbox_to_anchor=(0, 1.08), frameon=False)
fig.suptitle('%s: share of each Penn Cove section that is actively mixing (light = hourly)' % GTAGEX,
             fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'mix_active_frac_ts.png', dpi=150, transparent=True)
plt.close(fig)

# 4, 5. Hovmollers of Godin mid-channel AKs, depth below the surface and height above the bed
vmax = 10 ** np.ceil(np.log10(max(np.nanpercentile(HOV[sn]['dep']['A'], 99.5) for sn in SECTS)))
for zk, fn, ylab in [('dep', 'AKs_mid_hovmoller.png', 'depth [m]'),
                     ('hab', 'AKs_mid_hovmoller_hab.png', 'height above bed [m]')]:
    fig, axs = plt.subplots(NS, 1, figsize=(15, 3.2 * NS), sharex=True)
    for ax, sn in zip(axs, SECTS):
        hv = HOV[sn][zk]
        cs = ax.pcolormesh(hv['t'], hv['z'], np.clip(hv['A'], BAK, None).T, shading='nearest',
                           cmap='viridis', norm=mcolors.LogNorm(BAK, vmax))
        full = np.isfinite(hv['A']).mean(axis=0) >= 0.98      # filled on ~every day (Godin ends are NaN)
        top = hv['z'][full].max() + 0.5 * DBIN
        ax.set_ylim((top, 0) if zk == 'dep' else (0, top))
        ax.set_title(NAME[sn] + ', mid-channel', loc='left', fontsize=11)
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_formatter(fmt)
        fig.colorbar(cs, ax=ax, pad=0.01, label='AKs [m$^2$ s$^{-1}$]')
    fig.suptitle('%s: Godin-filtered mid-channel AKs (daily 12:00, 1 m bins; bottom of the colour scale '
                 '= model floor %.0e)' % (GTAGEX, BAK), fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / fn, dpi=150, transparent=True)
    plt.close(fig)
print('\nsaved to %s' % out_dir)
