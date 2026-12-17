"""
20261216 copy of 20261125_pc_fortnight_sections.py with the REAL NOAA BED added: the seafloor
across each section from NOAA NCEI CUDEM 1/9 arc-second topobathy (see STEP 3), drawn as a
brown line over every panel. Everything else (faces, peak hours, composites, styling) is
unchanged from 20261125. Output goes to its own folder,
LO_output/DM_outs/20261216_pc_fortnight_sections_noaa_bed/ (peak_hours.csv is written there
too; 20261125_pc_fortnight_maps.py still reads the 20261125 copy).

Penn Cove velocity cross-sections for the two seasonal fortnights picked in
20261125_pc_seasonal_fortnights.py (winter 2024-01-21 -> 02-04, late summer
2024-08-28 -> 09-12, neap to neap): flood, ebb and residual across pc_cp | pc_lj |
pc_lp, winter and late summer on the same colour scale. Conventions as
20261103_pc_flood_ebb_sections.py: sections as columns west to east, each looking
into the cove (west) so north is at the RIGHT; + = into the cove.

Input (wb1_t0_xn11abbur00):
    LO_output/DM_outs/20261125_pc_seasonal_fortnights/picks.csv          season, t0, t1
    LO_output/extract/wb1_t0_xn11abbur00/box/pc_sp_cycle_<ds0>_<ds1>.nc  hourly ocean_his
        snapshots (-lt hourly0), one box per fortnight:
            winter             pc_sp_cycle_2024.01.21_2024.02.04.nc
            late summer        pc_sp_cycle_2024.08.28_2024.09.12.nc
            winter, low strat (2024)  pc_sp_cycle_2024.01.05_2024.01.20.nc (01-05 01:00 -> 01-21 01:00)
            winter, low strat (2025)  pc_sp_cycle_2025.01.23_2025.02.07.nc (01-23 20:00 -> 02-07 13:00)
            a case whose box is missing is skipped
    LO_output/extract/tef2/sect_df_wb1_pc1.p                             section u-faces
Output: LO_output/DM_outs/20261216_pc_fortnight_sections_noaa_bed/

STEP 1: the section faces, fortnight hours only (t0 <= time < t1).
    The pc_sp_cycle fortnight boxes, not the 2-year pc_cove box: same native u-faces
    (no -uv_to_rho in either), and the cove maps read the same files, so sections and
    maps are the same hours. Box files are chunked one hour x whole box, so u, z_w,
    zeta, pn are read ONCE as a sub-box spanning all three sections, then sliced.
    Faces as 20261103 (SRC = 'his'): each face is a u-point between rho cells
    (i, i+1); u at the face, DZ = mean Hz of the two cells, dd = mean 1/pn,
    A = dd*DZ, q_in = -u*A (+ = into the cove, westward); p = 0 at the north end.
    Box origin in the global grid = the grid.nc rho point nearest the box corner
    (t0 grid matches grid.nc exactly).

STEP 2: daily peak flood / ebb hours and the composites, as 20261116_pc_peak_flood_ebb.py.
    ONE clock for all three sections: the pc_lj section-total Q_in (+ = flood). Half-cycles =
    runs of one sign of Q_in, runs shorter than MIN_RUN h (slack jitter) absorbed into the run
    before, first and last (partial) runs dropped; peak = the max |Q_in| hour of each. Lunar
    days = 4 consecutive half-cycles (F E F E) tiled from the first flood of the fortnight; in
    each the flood (ebb) with the larger |Q_in| at its peak is the greater, and only the greater
    are kept ('daily peak hours').
    Per element (s-level k x face p), dz-weighted: U = sum_t u dz / sum_t dz over the hours
    (= sum_t q / sum_t A, per face).
        flood / ebb  the daily peak flood / ebb hours
        residual     RES = 'fortnight': all hours of the fortnight (neap to neap, ~27
                     semidiurnal cycles, so the plain mean is the tidal average; the
                     user's choice to keep the whole fortnight)
    Saved: peak_hours.csv (season, phase, time, Q), so the maps use the same hours
                     RES = 'godin': Godin(q) / Godin(A) at the peak hours, as 20261116; the
                     box ends at the fortnight, so peaks in the first / last 35 h drop out
run 20261216_pc_fortnight_sections_noaa_bed.py
"""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage

from lo_tools import Lfun, zfun

GTX = 'wb1_t0_xn11abbur00'
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']   # west to east: the column order of every figure
NAME = {'pc_lp': 'pc_lp (mouth)', 'pc_lj': 'pc_lj (middle)', 'pc_cp': 'pc_cp (Coupeville)'}
BOX = {'winter': ('2024.01.21', '2024.02.04'), 'late summer': ('2024.08.28', '2024.09.12'),
       'winter, low strat (2024)': ('2024.01.05', '2024.01.20'), 'winter, low strat (2025)': ('2025.01.23', '2025.02.07')}
CLOCK = 'pc_lj'                       # section whose Q sets the peak hours (as 20261116)
MIN_RUN = 3                           # half-cycles shorter than this [h] are slack jitter
RES = 'fortnight'                     # 'fortnight' (all hours) | 'godin' (at the peak hours)
DSYM = 40                             # symbol diameter at the largest region transport [pt]
DMIN = 8                              # smallest symbol diameter [pt]

Ldir = Lfun.Lstart(gridname='wb1')
box_dir = Ldir['LOo'] / 'extract' / GTX / 'box'
sect_df = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'sect_df_wb1_pc1.p')
picks = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261125_pc_seasonal_fortnights' / 'picks.csv', parse_dates=['t0', 't1'])
out_dir = Ldir['LOo'] / 'DM_outs' / '20261216_pc_fortnight_sections_noaa_bed'
Lfun.make_dir(out_dir)

G = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
glon, glat = G.lon_rho.values, G.lat_rho.values
G.close()

def load_season(season, t0, t1):
    """per section: q_in, A, DZ (t, z, p), h, dd (p), zeta (t, p), and the times."""
    bx = xr.open_dataset(box_dir / ('pc_sp_cycle_%s_%s.nc' % BOX[season]))
    J0, I0 = np.unravel_index(np.argmin((glon - bx.lon_rho.values[0, 0]) ** 2 + (glat - bx.lat_rho.values[0, 0]) ** 2), glon.shape)
    tt = pd.to_datetime(bx.ocean_time.values)
    it = np.flatnonzero((tt >= t0) & (tt < t1))
    sd = sect_df[sect_df.sn.isin(SECTS)]
    js = slice(sd.j.min() - J0, sd.j.max() - J0 + 1)              # sub-box rows (box eta), all sections
    xs = slice(sd.i.min() - I0, sd.i.max() - I0 + 2)              # sub-box cols: u-faces i..i_max, rho i..i_max+1
    sub = dict(eta_rho=js, eta_u=js, xi_rho=xs, xi_u=xs, ocean_time=it)
    u_all = bx.u.isel({k: v for k, v in sub.items() if k in bx.u.dims}).values.astype(float)       # (t, z, eta, xi_u)
    zw_all = bx.z_w.isel({k: v for k, v in sub.items() if k in bx.z_w.dims}).values                # (t, z+1, eta, xi_rho)
    zeta_all = bx.zeta.isel({k: v for k, v in sub.items() if k in bx.zeta.dims}).values.astype(float)
    pn_all = bx.pn.isel(eta_rho=js, xi_rho=xs).values
    bx.close()
    out = {'time': tt[it]}
    for sect in SECTS:
        d = sect_df[sect_df.sn == sect]
        assert (d.uv == 'u').all() and (d.i.nunique() == 1) and (np.diff(d.j.values) == -1).all()   # north to south, one column
        i = d.i.values[0] - I0 - xs.start                         # sub-box xi_u of the faces; rho neighbours i, i+1
        jj = d.j.values - J0 - js.start                           # sub-box eta, north to south (p = 0 north)
        u = u_all[:, :, jj, i]                                    # (t, z, p) m/s, + eastward
        zw = zw_all[:, :, jj][:, :, :, i:i + 2]                   # (t, z+1, p, 2)
        DZ = np.diff(zw, axis=1).mean(axis=-1)                    # (t, z, p) u-point cell thickness
        dd = (1 / pn_all[jj][:, i:i + 2]).mean(axis=-1)           # (p,) face width
        h = -zw[0, 0].mean(axis=-1)                               # (p,) bed depth at the face
        A = dd[None, None, :] * DZ
        out[sect] = dict(q_in=-u * A, A=A, DZ=DZ, h=h, dd=dd, zeta=zeta_all[:, jj][:, :, i:i + 2].mean(axis=-1))
    return out

D = {}
print('STEP 1:')
for _, r in picks.iterrows():
    if not (box_dir / ('pc_sp_cycle_%s_%s.nc' % BOX[r.season])).exists():
        print('%-24s *** no box pc_sp_cycle_%s_%s.nc yet, skipped' % (r.season, *BOX[r.season]))
        continue
    D[r.season] = load_season(r.season, r.t0, r.t1)
    t = D[r.season]['time']
    print('%-11s %s: %d hours, %s to %s' % (r.season, BOX[r.season], len(t), t[0], t[-1]))
    for s in SECTS:
        d = D[r.season][s]
        print('    %s: %d faces, width %.0f m, max h %.1f m, mean Q_in %+.1f m3/s, rms Q_in %.0f m3/s'
              % (s, len(d['dd']), d['dd'].sum(), d['h'].max(), d['q_in'].sum(axis=(1, 2)).mean(), np.sqrt((d['q_in'].sum(axis=(1, 2)) ** 2).mean())))

def runs(x):
    """[(start, stop), ...] of constant x (stop exclusive)"""
    k = np.flatnonzero(np.diff(x) != 0) + 1
    return list(zip(np.r_[0, k], np.r_[k, len(x)]))

def peak_hours(Q):
    """{'flood': hours, 'ebb': hours} of the greater flood / ebb peak of each lunar day (20261116 STEP 2)"""
    sg = np.sign(Q)
    for a, b in runs(sg):
        if b - a < MIN_RUN:
            sg[a:b] = 0
    sg = pd.Series(sg).replace(0, np.nan).ffill().bfill().to_numpy()
    HC = runs(sg)[1:-1]
    hc_sign = np.array([sg[a] for a, b in HC])
    hc_pk = np.array([a + np.argmax(np.abs(Q[a:b])) for a, b in HC])
    ia = np.flatnonzero(hc_sign == 1)[0]                     # first flood of the fortnight
    hc_day = (np.arange(len(HC)) - ia) // 4
    PK = {}
    for phase, sgn in [('flood', 1), ('ebb', -1)]:
        m = np.flatnonzero((hc_sign == sgn) & (hc_day >= 0))
        k = [hc_pk[m[hc_day[m] == dd][np.argmax(np.abs(Q[hc_pk[m[hc_day[m] == dd]]]))]] for dd in np.unique(hc_day[m])]
        PK[phase] = np.array(k)
    return PK

R, PKS = {}, {}
rows = []
print('\nSTEP 2: residual = %s' % RES)
for season in D:
    Qc = D[season][CLOCK]['q_in'].sum(axis=(1, 2))
    PK = peak_hours(Qc)
    PKS[season] = PK
    t = D[season]['time']
    rows += [dict(season=season, phase=ph, time=t[k], Q=Qc[k]) for ph in PK for k in PK[ph]]
    print('%-11s %s peaks: %d flood, %d ebb; Q at peak median %+.0f / %+.0f m3/s; first %s, last %s'
          % (season, CLOCK, len(PK['flood']), len(PK['ebb']), np.median(Qc[PK['flood']]), np.median(Qc[PK['ebb']]),
             t[min(PK['flood'][0], PK['ebb'][0])], t[max(PK['flood'][-1], PK['ebb'][-1])]))
    R[season] = {}
    for s in SECTS:
        d = D[season][s]
        q, A = d['q_in'], d['A']
        if RES == 'godin':
            qr, Ar = zfun.lowpass(q, f='godin'), zfun.lowpass(A, f='godin')
            ok = np.isfinite(Ar).all(axis=(1, 2))
            HR = np.r_[PK['flood'][ok[PK['flood']]], PK['ebb'][ok[PK['ebb']]]]
        else:
            qr, Ar = q, A
            HR = np.arange(len(t))
        out = {}
        for ph, it, qq, AA in [('flood', PK['flood'], q, A), ('ebb', PK['ebb'], q, A), ('residual', HR, qr, Ar)]:
            DZ = (AA[it] / d['dd']).mean(axis=0)                     # (k, p) mean cell height
            zw = np.concatenate([-d['h'][None, :], -d['h'][None, :] + np.cumsum(DZ, axis=0)], axis=0)
            out[ph] = dict(U=qq[it].sum(axis=0) / AA[it].sum(axis=0), DZ=DZ, zw=zw, n=len(it))
        out['dd'] = d['dd']
        R[season][s] = out
        print('    %s: flood %+.1f to %+.1f, ebb %+.1f to %+.1f, residual %+.1f to %+.1f cm/s'
              % (s, *[100 * f(out[ph]['U']) for ph in ['flood', 'ebb', 'residual'] for f in (np.min, np.max)]))

pd.DataFrame(rows).to_csv(out_dir / 'peak_hours.csv', index=False, float_format='%.1f')
print('saved %s' % (out_dir / 'peak_hours.csv'))

"""
STEP 3: figures, one per section, as 20261116 STEP 6 (class_figure): rows winter | late
    summer, columns flood | ebb | residual; looking OUT of the cove (east), north at the LEFT,
    x = distance across from the north end, each face its own column of native cells between
    its phase-mean z_w. RdBu, blue = into the cove. Flood and ebb share one colour scale, the
    residual its own, both seasons on the same scales (per section). Black line = u = 0.
    Symbols: one per region bounded by u = 0 (4-connected cells of one sign), at its
    |q|-weighted centre, ⊙ = in, ⊗ = out, labelled with its transport Q [m3/s]; area
    proportional to |Q|, one scale for every panel of the figure.
    NOAA bed (2026-12-16): the real seafloor across the section, from NOAA NCEI CUDEM 1/9
    arc-second (~3 m) topobathy, tile ncei19_n48x25_w122x75_2024v1, clipped to Penn Cove by
    20261216_cudem_pc_clip.py -> LO_data/topo/cudem/cudem_pc_clip.nc. Sampled on the DEM
    column nearest the section's u-face longitude, between the north edge of the first face and
    the south edge of the last; latitude -> distance across by interpolating on the face edges,
    so it shares the model's x axis exactly. Elevation is NAVD88, the model is relative to its
    own mean sea level; DATUM_SHIFT [m] (default 0) is added to the DEM if an offset is wanted.
    Drawn as a brown line over every panel.
        fortnight_sections_pc_cp.png, _pc_lj.png, _pc_lp.png
"""
PH = ['flood', 'ebb', 'residual']
TITLE = {'flood': 'Flood', 'ebb': 'Ebb', 'residual': 'Residual' if RES == 'fortnight' else 'Godin residual'}
SUB = {'flood': 'daily peak hours', 'ebb': 'daily peak hours', 'residual': 'fortnight' if RES == 'fortnight' else 'peak hours'}
NAME = {'pc_lp': 'pc_lp (mouth)', 'pc_lj': 'pc_lj (Lovejoy)', 'pc_cp': 'pc_cp (Coupeville)'}
plt.rcParams.update({'font.size': 12})
BED_C = '#8c510a'                      # NOAA bed line
DATUM_SHIFT = 0.0                      # [m] added to the NAVD88 DEM (0 = plotted as NAVD88)
DEM = xr.open_dataset(Ldir['data'] / 'topo' / 'cudem' / 'cudem_pc_clip.nc')

def dem_profile(sect, dd):
    """NOAA CUDEM bed across a section on the model's distance-across axis [km], z [m]"""
    d = sect_df[sect_df.sn == sect]
    j, i = d.j.values, d.i.values[0]                          # faces north to south, one column
    lonf = 0.5 * (glon[j, i] + glon[j, i + 1]).mean()         # u-face longitude
    latc = 0.5 * (glat[j, i] + glat[j, i + 1])                # face centres, north to south
    edges = np.r_[1.5 * latc[0] - 0.5 * latc[1], 0.5 * (latc[1:] + latc[:-1]), 1.5 * latc[-1] - 0.5 * latc[-2]]
    xe = np.r_[0, np.cumsum(dd)] / 1000
    zz = DEM.z.sel(lon=lonf, method='nearest').sel(lat=slice(edges[-1], edges[0]))
    lat = zz.lat.values
    return np.interp(-lat, -edges, xe), zz.values + DATUM_SHIFT

def draw(ax, d, dd, vmax, qref):
    xe = np.r_[0, np.cumsum(dd)] / 1000                  # face edges [km] from the north end
    uc = 100 * d['U']
    for j in range(len(dd)):
        cs = ax.pcolormesh(xe[j:j + 2], d['zw'][:, j], uc[:, j:j + 1], cmap='RdBu', vmin=-vmax, vmax=vmax)
    xc = np.broadcast_to(0.5 * (xe[1:] + xe[:-1]), uc.shape)
    zc = 0.5 * (d['zw'][1:] + d['zw'][:-1])
    ax.contour(xc, zc, uc, levels=[0], colors='k', linewidths=1.5)
    q = d['U'] * d['DZ'] * dd
    lab, nlab = ndimage.label(uc > 0)
    lab_o, _ = ndimage.label(uc < 0)
    for L in [lab, np.where(lab_o > 0, lab_o + nlab, 0)]:
        for r in np.unique(L[L > 0]):
            m = L == r
            Qr, w = q[m].sum(), np.abs(q[m])
            x0, z0 = (xc[m] * w).sum() / w.sum(), (zc[m] * w).sum() / w.sum()
            dsym = max(DSYM * np.sqrt(abs(Qr) / qref), DMIN)
            ax.scatter(x0, z0, s=dsym ** 2, facecolors='w', edgecolors='k', linewidths=1.2, zorder=3)
            ax.scatter(x0, z0, s=(0.3 * dsym) ** 2 if Qr > 0 else (0.5 * dsym) ** 2, marker='.' if Qr > 0 else 'x',
                       c='k', linewidths=1.2, zorder=4)
            ax.annotate('%+.0f' % Qr, (x0, z0), xytext=(0, -dsym / 2 - 2), textcoords='offset points',
                        ha='center', va='top', fontsize=10, fontweight='bold', zorder=4)
    ax.set_xlim(xe[0], xe[-1])
    return cs

print('\nSTEP 3:')
for s in SECTS:
    seasons = list(R)
    vf = np.ceil(100 * max(np.abs(R[se][s][ph]['U']).max() for se in seasons for ph in ['flood', 'ebb']))
    vr = np.ceil(100 * max(np.abs(R[se][s]['residual']['U']).max() for se in seasons))
    qref = max(np.abs(np.clip(R[se][s][ph]['U'], lo, hi) * R[se][s][ph]['DZ'] * R[se][s]['dd']).sum()
               for se in seasons for ph in PH for lo, hi in [(0, None), (None, 0)])
    xb, zb = dem_profile(s, R[seasons[0]][s]['dd'])
    hm = D[seasons[0]][s]['h']
    print('    %s NOAA bed: max depth %.1f m (model %.1f), mean over water %.1f m (model width-mean %.1f)'
          % (s, -np.nanmin(zb), hm.max(), -np.nanmean(zb[zb < 0]), (hm * D[seasons[0]][s]['dd']).sum() / D[seasons[0]][s]['dd'].sum()))
    fig, axs = plt.subplots(len(seasons), 3, figsize=(15, 0.5 + 4.5 * len(seasons)), layout='constrained', sharex=True, sharey=True)
    for i, se in enumerate(seasons):
        for j, ph in enumerate(PH):
            CS = draw(axs[i, j], R[se][s][ph], R[se][s]['dd'], vr if ph == 'residual' else vf, qref)
            axs[i, j].plot(xb, zb, '-', color=BED_C, lw=2, zorder=5)
            if ph == 'ebb':
                CSf = CS
            if ph == 'residual':
                CSr = CS
            axs[i, j].set_title('%s (%s, n = %d)' % (TITLE[ph], SUB[ph], R[se][s][ph]['n']), fontweight='bold')
        r = picks.set_index('season').loc[se]
        axs[i, 0].set_ylabel('%s\n%s to %s\nz [m]' % (se.upper(), r.t0.strftime('%Y-%m-%d'), r.t1.strftime('%m-%d')), fontweight='bold')
    for ax in axs[-1]:
        ax.set_xlabel('distance across [km]   N ← | → S')
    fig.colorbar(CSf, ax=axs[:, :2], label='u [cm s$^{-1}$]   + into the cove', shrink=0.6)
    fig.colorbar(CSr, ax=axs[:, 2], label='u [cm s$^{-1}$]   + into the cove', shrink=0.6)
    axs[0, 0].set_ylim(min(np.nanmin(zb), -hm.max()) - 1, 1)
    axs[0, 0].plot([], [], '-', color=BED_C, lw=2, label='NOAA CUDEM bed (NAVD88)')
    axs[0, 0].legend(loc='lower left', fontsize=10, framealpha=0.9)
    fig.suptitle('%s looking out of the cove (east), seasonal fortnights (neap to neap), %s, hourly ocean_his; blue / ⊙ = into the cove, red / ⊗ = out\n'
                 'flood / ebb = the greater peak of each lunar day of the %s transport' % (NAME[s], GTX, CLOCK), fontsize=12)
    fn = out_dir / ('fortnight_sections_%s.png' % s)
    fig.savefig(fn, dpi=200, transparent=True)
    plt.close(fig)
    print('saved %s' % fn)
