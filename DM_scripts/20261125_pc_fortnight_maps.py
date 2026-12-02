"""
Penn Cove + head of Saratoga Passage velocity MAPS for the two seasonal fortnights of
20261125_pc_seasonal_fortnights.py (winter 2024-01-21 -> 02-04, late summer
2024-08-28 -> 09-12, neap to neap). Look and method as 20261116_pc_peak_flood_ebb.py STEP
14-15 (rows surface 1/3 | bottom 1/3 | depth average, columns flood | ebb | residual,
colour = along-cove u, blue = into the cove), zoomed out to the head of Saratoga Passage.
Companion of 20261125_pc_fortnight_sections.py: same boxes, same peak hours.

Input (wb1_t0_xn11abbur00):
    LO_output/DM_outs/20261125_pc_seasonal_fortnights/picks.csv          season, t0, t1
    LO_output/DM_outs/20261125_pc_fortnight_sections/peak_hours.csv      daily peak flood / ebb
        hours (the greater of each lunar day, pc_lj transport clock)
    LO_output/extract/wb1_t0_xn11abbur00/box/pc_sp_cycle_<ds0>_<ds1>.nc  hourly ocean_his
        snapshots, one per fortnight
    LO_output/extract/tef2/sect_df_wb1_pc1.p                             section faces
Output: LO_output/DM_outs/20261125_pc_fortnight_maps/

STEP 1: velocity at rho points over the map window, fortnight hours (t0 <= time < t1).
    Window EXT = the cove and ~8 km of Saratoga Passage east of the mouth (M5 included).
    Read once per variable as a sub-box (box chunks are one hour x whole box).
    u_rho = mean of the faces west and east, v_rho = of the faces south and north, land
    faces = 0 (no flow through a wall). u east, v north (plaid grid).
    Whidbey water = wet cells connected to the cove (ndimage.label); the Admiralty Inlet
    water in the SW of the box is a different basin and is drawn as land.

STEP 2: layers and composites, as 20261116 STEP 14-15.
    Layers are thirds of each cell's own water depth H = zeta + h, every hour (they move with
    the tide): surface = 0 to H/3 below the surface, bottom = 2H/3 to H, depth average = 0 to
    H. Each s-level cell counts by its overlap ov_k with the layer.
    Per cell and hour: Ux = sum_k u ov_k, Vy = sum_k v ov_k, Hl = sum_k ov_k.
    U = sum_t Ux / sum_t Hl over the hours:
        flood / ebb  the daily peak hours (peak_hours.csv)
        residual     all hours of the fortnight (as the sections, RES = 'fortnight')
    Saved: maps.p (lon, lat, wet, and per season / layer / phase the u, v composites)

STEP 3: maps, one figure per season: rows surface 1/3 | bottom 1/3 | depth average, columns
    flood | ebb | residual. COLOUR = along-cove component, axis (-0.9789, -0.2043) mouth ->
    head, blue = into the cove (RdBu); ARROWS = the full vector, every NQ-th cell. Flood and
    ebb share one colour / arrow scale and the residual has its own, the same for both
    seasons so they compare. The limits are the max speed over the COVE cells only (as the
    cove-only 20261116 maps); Saratoga is faster and saturates. Sections pc_cp, pc_lj (thick), pc_lp drawn; M5 and pc_west
    marked.
        maps_winter.png, maps_late_summer.png

run 20261125_pc_fortnight_maps.py
"""
import pickle

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

GTX = 'wb1_t0_xn11abbur00'
BOX = {'winter': ('2024.01.21', '2024.02.04'), 'late summer': ('2024.08.28', '2024.09.12'),
       'winter, low strat (2024)': ('2024.01.05', '2024.01.20'), 'winter, low strat (2025)': ('2025.01.23', '2025.02.07')}
EXT = [-122.74, -122.56, 48.19, 48.29]       # lon0, lon1, lat0, lat1
COVE_CELL_LL = (-122.70878, 48.22710)        # pc_west, seeds the Whidbey water mask
STATIONS = {'pc_west': (-122.70878, 48.22710), 'M5': (-122.582462, 48.245981)}
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
AXIS = (-0.9789, -0.2043)                    # cove axis, mouth -> head
MLAY = ['surface 1/3', 'bottom 1/3', 'depth average']
FR = [(0, 1 / 3), (2 / 3, 1), (0, 1)]        # fractions of the local water depth below the surface
PH = ['flood', 'ebb', 'residual']
NQ = 2                                       # arrow every NQ-th cell
COVE_I1 = 67                                 # global rho column of the last cove cell (pc_lp face is 67 | 68)

Ldir = Lfun.Lstart(gridname='wb1')
box_dir = Ldir['LOo'] / 'extract' / GTX / 'box'
sect_df = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'sect_df_wb1_pc1.p')
picks = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261125_pc_seasonal_fortnights' / 'picks.csv', parse_dates=['t0', 't1'])
pk = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20261125_pc_fortnight_sections' / 'peak_hours.csv', parse_dates=['time'])
out_dir = Ldir['LOo'] / 'DM_outs' / '20261125_pc_fortnight_maps'
Lfun.make_dir(out_dir)

def load_season(season, t0, t1):
    bx = xr.open_dataset(box_dir / ('pc_sp_cycle_%s_%s.nc' % BOX[season]))
    lon, lat = bx.lon_rho.values, bx.lat_rho.values
    ny, nx = lon.shape
    tt = pd.to_datetime(bx.ocean_time.values)
    it = np.flatnonzero((tt >= t0) & (tt < t1))
    lab, _ = ndimage.label(bx.mask_rho.values == 1)
    jc, ic = np.unravel_index(np.argmin((lon - COVE_CELL_LL[0]) ** 2 + (lat - COVE_CELL_LL[1]) ** 2), lon.shape)
    wet_all = lab == lab[jc, ic]
    rr = np.flatnonzero((lat[:, 0] >= EXT[2] - 0.003) & (lat[:, 0] <= EXT[3] + 0.003))
    cc = np.flatnonzero((lon[0] >= EXT[0] - 0.005) & (lon[0] <= EXT[1] + 0.005))
    r0, r1 = max(rr[0], 1), min(rr[-1], ny - 2)
    c0, c1 = max(cc[0], 1), min(cc[-1], nx - 2)
    rs, cs = slice(r0, r1 + 1), slice(c0, c1 + 1)
    u = np.nan_to_num(bx.u.isel(ocean_time=it, eta_u=rs, xi_u=slice(c0 - 1, c1 + 1)).values.astype(np.float32))   # (t, k, j, i+1)
    v = np.nan_to_num(bx.v.isel(ocean_time=it, eta_v=slice(r0 - 1, r1 + 1), xi_v=cs).values.astype(np.float32))   # (t, k, j+1, i)
    zw = bx.z_w.isel(ocean_time=it, eta_rho=rs, xi_rho=cs).values.astype(np.float32)                               # (t, k+1, j, i)
    G = Ldir['data'] / 'grids' / 'wb1' / 'grid.nc'
    with xr.open_dataset(G) as g:
        J0, I0 = np.unravel_index(np.argmin((g.lon_rho.values - lon[0, 0]) ** 2 + (g.lat_rho.values - lat[0, 0]) ** 2), g.lon_rho.shape)
    bx.close()
    return dict(time=tt[it], lon=lon[rs, cs], lat=lat[rs, cs], wet=wet_all[rs, cs], zw=zw,
                ur=0.5 * (u[..., :-1] + u[..., 1:]), vr=0.5 * (v[..., :-1, :] + v[..., 1:, :]), J0=J0, I0=I0, r0=r0, c0=c0)

D = {}
print('STEP 1:')
for _, r in picks.iterrows():
    if not (box_dir / ('pc_sp_cycle_%s_%s.nc' % BOX[r.season])).exists():
        print('%-24s *** no box pc_sp_cycle_%s_%s.nc yet, skipped' % (r.season, *BOX[r.season]))
        continue
    D[r.season] = load_season(r.season, r.t0, r.t1)
    d = D[r.season]
    print('%-11s %d hours, %s to %s; window %d x %d rho cells, %d Whidbey water'
          % (r.season, len(d['time']), d['time'][0], d['time'][-1], *d['wet'].shape, d['wet'].sum()))

"""STEP 2 (see the docstring): thirds of the local depth, composites at the peak hours."""
d0 = D['winter']
lon, lat, wet = d0['lon'], d0['lat'], d0['wet']
al = lambda u, v: u * AXIS[0] + v * AXIS[1]              # along-cove, + toward the head
R = {}
print('\nSTEP 2:')
for season, d in D.items():
    zw = d['zw']
    dw = zw[:, -1:] - zw                                 # (t, w, j, i) depth below the surface of each interface
    dt_, db_ = dw[:, 1:], dw[:, :-1]                     # top / bottom depth of each cell
    Hc = dw[:, :1]                                       # water depth
    HRS = {ph: np.flatnonzero(d['time'].isin(pk.time[(pk.season == season) & (pk.phase == ph)])) for ph in ['flood', 'ebb']}
    HRS['residual'] = np.arange(len(d['time']))
    assert len(HRS['flood']) == ((pk.season == season) & (pk.phase == 'flood')).sum()
    R[season] = {}
    for L, (f0, f1) in zip(MLAY, FR):
        ov = np.clip(np.minimum(db_, f1 * Hc) - np.maximum(dt_, f0 * Hc), 0, None)
        Ux, Vy, Hl = (d['ur'] * ov).sum(axis=1), (d['vr'] * ov).sum(axis=1), ov.sum(axis=1)
        R[season][L] = {}
        for ph in PH:
            it = HRS[ph]
            with np.errstate(invalid='ignore', divide='ignore'):
                hs = Hl[it].sum(axis=0)
                uu = np.where(wet & (hs > 0), Ux[it].sum(axis=0) / hs, np.nan)
                vv = np.where(wet & (hs > 0), Vy[it].sum(axis=0) / hs, np.nan)
            R[season][L][ph] = (uu, vv)
            print('  %-11s %-13s %-8s n %3d  along-cove %+5.1f to %+5.1f cm/s, speed max %4.1f'
                  % (season, L, ph, len(it), 100 * np.nanmin(al(uu, vv)), 100 * np.nanmax(al(uu, vv)), 100 * np.nanmax(np.hypot(uu, vv))))
    R[season]['n'] = {ph: len(HRS[ph]) for ph in PH}
    del dw, dt_, db_, ov

with open(out_dir / 'maps.p', 'wb') as f:
    pickle.dump(dict(lon=lon, lat=lat, wet=wet, R=R, picks=picks), f)
print('saved %s' % (out_dir / 'maps.p'))

"""STEP 3 (see the docstring): one figure per season."""
SL = {}
for s in SECTS:
    dd_ = sect_df[sect_df.sn == s]
    jw = dd_.j.values - d0['J0'] - d0['r0']
    iw = dd_.i.values[0] - d0['I0'] - d0['c0']
    x = 0.5 * (lon[0, iw] + lon[0, iw + 1])
    dy = 0.5 * (lat[1, 0] - lat[0, 0])
    SL[s] = ([x, x], [lat[jw.min(), 0] - dy, lat[jw.max(), 0] + dy])

def basemap(ax):
    ax.pcolormesh(lon, lat, np.where(wet, np.nan, 1.0), cmap='Greys', vmin=0, vmax=2.5, shading='nearest')
    for s in SECTS:
        ax.plot(*SL[s], color='0.2', lw=3 if s == 'pc_lj' else 1.2)
    for sn, (x, y) in STATIONS.items():
        ax.plot(x, y, 'o', mfc='w', mec='k', ms=5, zorder=4)
        ax.text(x, y + 0.0025, sn, fontsize=8, ha='center', va='bottom', zorder=4)
    ax.set_xlim(EXT[:2])
    ax.set_ylim(EXT[2:])
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(EXT[2:]))))
    ax.set_xticks(np.arange(-122.72, -122.559, 0.04))
    ax.tick_params(labelsize=8)

gi = np.arange(lon.shape[1])[None, :] + d0['I0'] + d0['c0']           # global rho column of each window cell
cove = wet & (gi <= COVE_I1)                                          # the cove: west of the pc_lp face
VM = {'flood': np.ceil(100 * max(np.nanmax(np.hypot(*R[se][L][ph])[cove]) for se in R for L in MLAY for ph in ['flood', 'ebb'])),
      'residual': np.ceil(100 * max(np.nanmax(np.hypot(*R[se][L]['residual'])[cove]) for se in R for L in MLAY))}
VM['ebb'] = VM['flood']
TITLE = {'flood': 'Flood (daily peak hours, n = %d)', 'ebb': 'Ebb (daily peak hours, n = %d)', 'residual': 'Residual (fortnight, n = %d)'}
sl = (slice(None, None, NQ), slice(None, None, NQ))
plt.rcParams.update({'font.size': 12})
print('\nSTEP 3: colour limits flood / ebb %g, residual %g cm/s' % (VM['flood'], VM['residual']))
for season in R:
    fig, axs = plt.subplots(3, 3, figsize=(16, 11), layout='constrained', sharex=True, sharey=True)
    for i, L in enumerate(MLAY):
        for j, ph in enumerate(PH):
            ax = axs[i, j]
            basemap(ax)
            uu, vv = R[season][L][ph]
            CSm = ax.pcolormesh(lon, lat, 100 * al(uu, vv), cmap='RdBu', vmin=-VM[ph], vmax=VM[ph], shading='nearest')
            ax.quiver(lon[sl], lat[sl], uu[sl], vv[sl], scale=VM[ph] / 100 * 12, scale_units='width', width=0.0025, color='k')
            if i == 0:
                ax.set_title(TITLE[ph] % R[season]['n'][ph], fontweight='bold')
            if j == 0:
                ax.set_ylabel(L.upper(), fontweight='bold')
            if i == 1 and ph in ['ebb', 'residual']:
                fig.colorbar(CSm, ax=axs[:, :2] if ph == 'ebb' else axs[:, 2], shrink=0.5,
                             label='along-cove u [cm s$^{-1}$], + into the cove' + (' (own scale)' if ph == 'residual' else ''))
    r = picks.set_index('season').loc[season]
    fig.suptitle('Penn Cove + head of Saratoga Passage, %s fortnight %s to %s (neap to neap), %s, hourly ocean_his,\n'
                 'at the pc_lj (thick line) daily peak flood / ebb hours (residual: all fortnight hours); '
                 'velocity in the surface / bottom third of the local water depth and the depth average'
                 % (season.upper(), r.t0.strftime('%Y-%m-%d %H:%M'), r.t1.strftime('%Y-%m-%d %H:%M'), GTX), fontsize=12)
    fn = out_dir / ('maps_%s.png' % season.replace(', ', '_').replace(' (', '_').replace(')', '').replace(' ', '_'))
    fig.savefig(fn, dpi=200, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('saved %s' % fn)
