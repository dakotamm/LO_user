"""
Penn Cove forcing stack, version 2 (2026-12-16), wb1_t0_xn11abbur00, one year
(default 2024), everything centred on Lovejoy (pc_lj) unless noted. The
20261201 stack is left as it was.

Panels, top to bottom, on one daily axis (the two picked seasonal fortnights
shaded grey in the _fortnights version):
  a  SUBTIDAL SEA LEVEL at pc_lj: Godin(zeta), zeta = mean over the pc_lj rho
     column's wet cells.
  b  TIDAL RANGE at pc_lj, greater and lesser of each lunar day -- the tidal
     forcing proxy the user chose (option a, 2026-12-16) in place of the D2/D1
     transport envelopes. The mean of the two tracks spring/neap, the gap
     between them tracks the diurnal inequality (tropic/equatorial).
  c  SURFACE TEMPERATURE at Lovejoy mid: Godin(temp, top s-level).
  d  SKAGIT discharge, from the run's own forcing (trapsN00, USGS-gauged).
  e  WIND STRESS VECTORS over the cove: sticks of the Godin-filtered vector,
     daily, north up, pointing where the stress pushes (toward). (The |tau|
     panel was dropped, user 2026-12-16; p_tmag is kept but not plotted.)
  f  STRATIFICATION at Lovejoy mid, one number: the potential energy anomaly
     phi (Simpson 1981) of the Godin-filtered profile,
         phi = (g/H) * integral_{-h}^{eta} (rho_bar - rho) z dz   [J m-3],
     the energy per volume needed to mix the column completely. Unlike a
     top-bottom difference it uses the whole profile, so one odd cell cannot
     set it. Replaces the N^2 time-depth panel (p_n2 is kept, not plotted).
  g  DAILY MAX ALONG-COVE VELOCITY at pc_lj, top third and bottom third of the
     water column.
  h  ds/dx along the user's hand-drawn pc_ew line (section_lines/pc_ew.p,
     pc_lp to the head), surface to 10 m; replaces the deepest-cell thalweg,
     whose zigzag made the path 7.9 km for ~5 km of cove (user, 2026-12-16).
  i  BOTTOM DO at cp_mid (inner cove) and M5 (Saratoga Passage), as in the
     20261201 stack, moved to the bottom (user, 2026-12-16).

Inputs (all on the mac):
  box/pc_cove_2024.01.01_2025.12.31.nc   hourly ocean_his snapshots (hh:00), the
      cove + the pc_lp u-faces; box origin = grid.nc (j 209, i 37); t0 h/mask
      match grid.nc exactly
  DM_outs/20261112_pc_ind_var_ts/ind_var_ts.p   tau_al, tau_cr: cove-mean ROMS
      sustr/svstr projected on the cove axis (never recomputed from WRF)
  DM_outs/20260806_river_hydrographs/river_daily_trapsN00_*.p   Skagit Q
  moor/pc4/{cp_mid,M5}_*.nc   lowpassed moorings, bottom oxygen
  DM_outs/20261125_pc_seasonal_fortnights/fortnights.p   the two picked fortnights
Output: LO_output/DM_outs/20261216_pc_forcing_stack/

STEP 1 (reduce, cached): one pass over the pc_cove box in time blocks, keeping
  hourly series for the whole 2024-2025 record (filtering is done on the full
  record and only then windowed to the year, so the year's edges are not
  blanked by the Godin half-width). Cache: reduce_hourly_<gtx>.p. The pass
  checkpoints to reduce_hourly_<gtx>_partial.p after every block and resumes
  from it, so a killed run loses at most one block. -redo 1 rebuilds.
    zeta_lj     mean zeta over the pc_lj rho column's wet cells
    salt/temp/z_rho at LJ_MID, all 30 s-levels (for c and g)
    U_top, U_bot  pc_lj section, layer-mean along-cove velocity [m/s], + into the
                cove (westward). Faces = sect_df pc_lj u-faces (native, no
                interpolation; DZ = mean Hz of the two rho cells, dd = mean
                1/pn). Thirds are fractions of each face's own instantaneous
                depth D = zeta - bed: top [zeta - D/3, zeta], bottom
                [bed, bed + D/3], with PARTIAL cells (a cell straddling the cut
                counts only its fraction inside). U = sum(q f) / sum(A f), so it
                is the transport-weighted layer mean across the section, not one
                cell's value.
    (older caches also hold S_thal, the retired thalweg salinity; unused)
STEP 1b (cached separately, s10_hourly_<gtx>.npy, so the section can be redrawn
  without redoing STEP 1): salinity averaged over z in [-10 m, zeta] at EVERY
  box cell, hourly, float32 (t, eta, xi); NaN on land. z = -10 m is fixed
  (relative to the model's mean sea level); partial cells. Where h < 10 m the
  bin simply stops at the bed, but those cells are not used for ds/dx.
  ds/dx cells: pc_ew densified every 20 m, each point to its nearest rho cell,
  consecutive duplicates merged; x = mean along-line distance of the points in
  the cell (km from the pc_lp end, + toward the head). The list stops before
  the first cell with h < 10 m (32 cells, x 0.05-5.03 km, h 11.1-26.7 m; the
  next is 9.8 m at 5.24 km).
STEP 2: daily series, cached to daily_<gtx>_<year>.p (a dict of every plotted
    series, so the figure can be restyled without recomputing) plus
    daily_<gtx>_<year>.csv (the 1-D series, for a quick look). -redo 2 rebuilds
    from the hourly cache.
    Godin-filtered quantities are sampled at 12:00 UTC each day (the same
    sampling as the lowpassed moorings).
    Tidal range and max velocity are per LUNAR DAY (24.84 h windows tiled from
    the first hour), plotted at the window centre; they are already daily
    quantities, so they are not Godin filtered.
    Tidal range: high and low waters = local extrema of hourly zeta_lj
    (find_peaks, >= 4 h apart, then forced to alternate), each refined with a
    3-point parabola so hourly sampling does not clip the peaks. Each
    consecutive HW-LW pair is a half-cycle range; in each lunar day the largest
    is the GREATER range, the smallest the LESSER.
    Max velocity: max |U_top| and max |U_bot| over the lunar day's hours (flood
    or ebb, whichever is larger).
    Wind: tau_east, tau_north rebuilt from tau_al, tau_cr (the cove-axis
    transform is its own inverse). Magnitude = Godin(|tau|), which keeps the
    energy of the daily sea breeze; sticks = Godin(tau_east), Godin(tau_north),
    the net push, in which the sea breeze cancels. The two answer different
    questions, hence two panels.
    N^2: Godin(salt), Godin(temp), Godin(z_rho) at LJ_MID -> daily profiles ->
    TEOS-10 (SA from SP, CT from potential temperature) -> gsw.Nsquared between
    adjacent s-levels, at their mid depths.
    phi: same daily TEOS-10 profiles at LJ_MID; rho = potential density
    (sigma0 + 1000); layer edges = midpoints between z_rho, top = Godin(zeta_lj),
    bottom = -h. z is measured from any origin (the integral of rho_bar - rho is
    zero, so the origin cancels).
    ds/dx: Godin(S10 at the pc_ew cells) -> daily -> SA -> least-squares slope
    against along-line x. ds/dx > 0 = the head is saltier.

run 20261216_pc_forcing_stack.py
run 20261216_pc_forcing_stack.py -year 2025
"""
import argparse
import warnings

import cmocean
import gsw
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from cmcrameri import cm as cmc
from scipy.signal import find_peaks

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', '--gtagex', default='wb1_t0_xn11abbur00', type=str)
p.add_argument('-year', default='2024', type=str)
# rebuild from this step on: 0 = use every cache, 1 = redo the box reduce (and
# everything after), 2 = redo the daily series only (keeps the hourly cache)
p.add_argument('-redo', default=0, type=int)
args = p.parse_args()

GTX = args.gtagex
DS0, DS1 = '2024.01.01', '2025.12.31'
MDS0, MDS1 = '2024.01.02', '2025.12.30'         # lowpassed moorings' range
J0, I0 = 209, 37                                # pc_cove box origin in grid.nc
LJ_COL = 60                                     # pc_lj rho column (nearest its line)
LJ_MID = (220, 60)                              # Lovejoy mid: line midpoint, h 25.3 m
ZBIN = -10.0                                    # ds/dx bin bottom [m]; also the min h along pc_ew
LUNAR = 24.8412                                 # lunar day [h]
LON, LAT = -122.67, 48.23
AX, AY = -0.9789, -0.2043                       # cove axis, mouth -> head
BLOCK = 1000                                    # hours per read block

Ldir = Lfun.Lstart(gridname='wb1')
box_fn = Ldir['LOo'] / 'extract' / GTX / 'box' / ('pc_cove_%s_%s.nc' % (DS0, DS1))
out_dir = Ldir['LOo'] / 'DM_outs' / '20261216_pc_forcing_stack'
Lfun.make_dir(out_dir)
cache_fn = out_dir / ('reduce_hourly_%s.p' % GTX)              # STEP 1 output
part_fn = out_dir / ('reduce_hourly_%s_partial.p' % GTX)        # STEP 1 checkpoint
s10_fn = out_dir / ('s10_hourly_%s.npy' % GTX)                   # STEP 1b output
daily_fn = out_dir / ('daily_%s_%s.p' % (GTX, args.year))         # STEP 2 output


def godin(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return zfun.lowpass(np.asarray(a, dtype=float), f='godin')


def frac_in(zw, zlo, zhi):
    """fraction of each cell (between z_w levels, axis 1) inside [zlo, zhi]"""
    top = np.minimum(zw[:, 1:], zhi[:, None])
    bot = np.maximum(zw[:, :-1], zlo[:, None])
    return np.clip(top - bot, 0, None) / np.diff(zw, axis=1)


# ---------------------------------------------------------------------------
# STEP 1: reduce the box (cached)
# ---------------------------------------------------------------------------
sect_df = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'sect_df_wb1_pc1.p')
G = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
gh, gm = G.h.values, G.mask_rho.values
glon, glat = G.lon_rho.values, G.lat_rho.values
G.close()

# ds/dx cells along the hand-drawn pc_ew line
KX, KY = 111.32 * np.cos(np.deg2rad(LAT)), 111.32                 # km per degree
ew = pd.read_pickle(Ldir['LOo'] / 'section_lines' / 'pc_ew.p').astype(float)
EX, EY = ew.x.values * KX, ew.y.values * KY
seg = np.hypot(np.diff(EX), np.diff(EY))
cum = np.r_[0, np.cumsum(seg)]
_pts = []
for k in range(len(seg)):
    for f in np.arange(int(seg[k] / 0.02)) / int(seg[k] / 0.02):
        _pts.append((EX[k] + f * (EX[k + 1] - EX[k]), EY[k] + f * (EY[k + 1] - EY[k]), cum[k] + f * seg[k]))
_bx, _by = glon[J0:J0 + 21, I0:I0 + 32] * KX, glat[J0:J0 + 21, I0:I0 + 32] * KY
_c = []
for x, y, s in _pts:
    j, i = np.unravel_index(np.argmin(np.hypot(_bx - x, _by - y)), _bx.shape)
    _c.append((j + J0, i + I0, s))
ewc = pd.DataFrame(_c, columns=['j', 'i', 'x']).groupby(['j', 'i'], sort=False).x.mean().reset_index()
ewc['h'] = gh[ewc.j, ewc.i]
n_ok = int(np.argmax(ewc.h.values < -ZBIN))                       # first cell shallower than 10 m
ew_all = ewc.copy()                                               # for the map
ewc = ewc.iloc[:n_ok].reset_index(drop=True)
ew_j, ew_i, xk = ewc.j.values, ewc.i.values, ewc.x.values
print('pc_ew: %.2f km drawn; %d cells used, x %.2f-%.2f km, h %.1f-%.1f m (next cell h %.1f m)'
      % (cum[-1], len(ewc), xk[0], xk[-1], ewc.h.min(), ewc.h.max(), ew_all.h[n_ok]))
lj_rows = np.flatnonzero(gm[J0:J0 + 21, LJ_COL] == 1) + J0
d_lj = sect_df[sect_df.sn == 'pc_lj']
assert (d_lj.uv == 'u').all() and d_lj.i.nunique() == 1
lj_fj = d_lj.j.values                           # u-face rows, north to south
lj_fi = int(d_lj.i.values[0])                   # u-face index (between rho i, i+1)
print('pc_lj: rho column %d wet rows %d..%d; %d u-faces at i %d; LJ_MID %s h %.1f m'
      % (LJ_COL, lj_rows[0], lj_rows[-1], len(lj_fj), lj_fi, LJ_MID, gh[LJ_MID]))

if args.redo == 1:
    for f in [cache_fn, part_fn, s10_fn, daily_fn]:
        f.unlink(missing_ok=True)
if cache_fn.exists():
    R = pd.read_pickle(cache_fn)
    print('read cache %s' % cache_fn.name)
else:
    bx = xr.open_dataset(box_fn)
    T = pd.to_datetime(bx.ocean_time.values)
    NT = len(T)
    bj, bi = lambda j: j - J0, lambda i: i - I0
    pn = bx.pn.values
    dd_f = 0.5 * (1 / pn[bj(lj_fj), bi(lj_fi)] + 1 / pn[bj(lj_fj), bi(lj_fi) + 1])   # face widths
    R = dict(time=T, zeta_lj=np.zeros(NT), U_top=np.zeros(NT), U_bot=np.zeros(NT),
             S_mid=np.zeros((NT, 30)), T_mid=np.zeros((NT, 30)), Z_mid=np.zeros((NT, 30)),
             done=0)
    if part_fn.exists():
        R = pd.read_pickle(part_fn)
        print('resuming from %s at hour %d of %d' % (part_fn.name, R['done'], NT))
    for t0 in range(R['done'], NT, BLOCK):
        ts = slice(t0, min(t0 + BLOCK, NT))
        salt = bx.salt.isel(ocean_time=ts).values
        temp = bx.temp.isel(ocean_time=ts, xi_rho=bi(LJ_MID[1]), eta_rho=bj(LJ_MID[0])).values
        zw = bx.z_w.isel(ocean_time=ts).values                    # (t, 31, eta, xi)
        zr = bx.z_rho.isel(ocean_time=ts, xi_rho=bi(LJ_MID[1]), eta_rho=bj(LJ_MID[0])).values
        zeta = bx.zeta.isel(ocean_time=ts, xi_rho=bi(LJ_COL)).values
        u = bx.u.isel(ocean_time=ts, xi_u=bi(lj_fi)).values       # (t, 30, eta_u)
        # sea level and Lovejoy-mid profiles
        R['zeta_lj'][ts] = zeta[:, bj(lj_rows)].mean(axis=1)
        R['S_mid'][ts] = salt[:, :, bj(LJ_MID[0]), bi(LJ_MID[1])]
        R['T_mid'][ts] = temp
        R['Z_mid'][ts] = zr
        # pc_lj top / bottom third, native u-faces
        zwf = 0.5 * (zw[:, :, bj(lj_fj), bi(lj_fi)] + zw[:, :, bj(lj_fj), bi(lj_fi) + 1])   # (t, 31, p)
        uf = u[:, :, bj(lj_fj)]                                                            # (t, 30, p)
        A = np.diff(zwf, axis=1) * dd_f[None, None, :]
        q_in = -uf * A                                                                     # + westward, into the cove
        num_t = den_t = num_b = den_b = 0
        for k in range(len(lj_fj)):
            z = zwf[:, :, k]
            eta, bed = z[:, -1], z[:, 0]
            D = eta - bed
            ft = frac_in(z, eta - D / 3, eta)
            fb = frac_in(z, bed, bed + D / 3)
            num_t = num_t + (q_in[:, :, k] * ft).sum(axis=1)
            den_t = den_t + (A[:, :, k] * ft).sum(axis=1)
            num_b = num_b + (q_in[:, :, k] * fb).sum(axis=1)
            den_b = den_b + (A[:, :, k] * fb).sum(axis=1)
        R['U_top'][ts] = num_t / den_t
        R['U_bot'][ts] = num_b / den_b
        R['done'] = ts.stop
        pd.to_pickle(R, part_fn)                                  # checkpoint
        print('  block %5d-%5d of %d' % (ts.start, ts.stop, NT), flush=True)
    bx.close()
    pd.to_pickle(R, cache_fn)
    part_fn.unlink(missing_ok=True)
    print('saved %s' % cache_fn)

T = pd.DatetimeIndex(R['time'])

# ---------------------------------------------------------------------------
# STEP 1b: 0-10 m salinity at every box cell (cached separately)
# ---------------------------------------------------------------------------
if s10_fn.exists():
    S10 = np.load(s10_fn)
    print('read cache %s' % s10_fn.name)
else:
    bx = xr.open_dataset(box_fn)
    assert (pd.DatetimeIndex(bx.ocean_time.values) == T).all()
    S10 = np.full((len(T), 21, 32), np.nan, dtype=np.float32)
    for t0 in range(0, len(T), BLOCK):
        ts = slice(t0, min(t0 + BLOCK, len(T)))
        salt = bx.salt.isel(ocean_time=ts).values                 # (t, 30, eta, xi)
        zw = bx.z_w.isel(ocean_time=ts).values                    # (t, 31, eta, xi)
        top = np.minimum(zw[:, 1:], zw[:, -1:])                   # cell tops clipped to zeta (no-op)
        bot = np.maximum(zw[:, :-1], ZBIN)                        # cell bottoms clipped to -10 m
        w = np.clip(top - bot, 0, None)                           # thickness inside [-10, zeta]
        with np.errstate(invalid='ignore', divide='ignore'):
            S10[ts] = (salt * w).sum(axis=1) / w.sum(axis=1)
        print('  s10 block %5d-%5d of %d' % (ts.start, ts.stop, len(T)), flush=True)
    bx.close()
    S10[:, gm[J0:J0 + 21, I0:I0 + 32] == 0] = np.nan              # land
    np.save(s10_fn, S10)
    print('saved %s' % s10_fn)

# ---------------------------------------------------------------------------
# STEP 2: daily series
# ---------------------------------------------------------------------------
yr = int(args.year)


def make_daily():
    noon = T[(T.hour == 12) & (T.year == yr)]
    inoon = T.get_indexer(noon)

    # a. subtidal sea level
    ssh = pd.Series(godin(R['zeta_lj'])[inoon], index=noon)

    # b. greater / lesser tidal range per lunar day
    z = R['zeta_lj']
    ih, _ = find_peaks(z, distance=4)
    il, _ = find_peaks(-z, distance=4)
    ext = sorted([(i, 1) for i in ih] + [(i, -1) for i in il])
    alt = []                                             # force HW / LW to alternate
    for i, s in ext:
        if alt and alt[-1][1] == s:
            if s * z[i] > s * z[alt[-1][0]]:
                alt[-1] = (i, s)
        else:
            alt.append((i, s))
    ie = np.array([a[0] for a in alt])
    ie = ie[(ie > 0) & (ie < len(z) - 1)]
    den = z[ie - 1] - 2 * z[ie] + z[ie + 1]
    dt = np.where(den != 0, 0.5 * (z[ie - 1] - z[ie + 1]) / den, 0)       # parabolic vertex offset [h]
    ze = z[ie] - 0.25 * (z[ie - 1] - z[ie + 1]) * dt
    te = ie + dt
    hrs = np.arange(len(z))
    rng = np.abs(np.diff(ze))                                              # half-cycle ranges
    tmid = 0.5 * (te[1:] + te[:-1])
    lday = np.floor(tmid / LUNAR).astype(int)
    lunar = pd.DataFrame({'day': lday, 'rng': rng}).groupby('day').rng.agg(['max', 'min', 'size'])
    lunar = lunar[lunar['size'] >= 3]
    lunar.index = T[0] + pd.to_timedelta((lunar.index + 0.5) * LUNAR, unit='h')
    lunar = lunar[lunar.index.year == yr]
    print('tidal range %d: %d lunar days, greater %.2f-%.2f m, lesser %.2f-%.2f m'
          % (yr, len(lunar), lunar['max'].min(), lunar['max'].max(), lunar['min'].min(), lunar['min'].max()))

    # h. max |U| per lunar day, top and bottom third
    hday = np.floor(hrs / LUNAR).astype(int)
    vmax = pd.DataFrame({'day': hday, 'top': np.abs(R['U_top']), 'bot': np.abs(R['U_bot'])}).groupby('day').max()
    vmax.index = T[0] + pd.to_timedelta((vmax.index + 0.5) * LUNAR, unit='h')
    vmax = vmax[vmax.index.year == yr]

    # c. surface temperature at Lovejoy mid
    sst = pd.Series(godin(R['T_mid'][:, -1])[inoon], index=noon)

    # g. N^2 at Lovejoy mid, from Godin profiles
    Sg, Tg, Zg = (godin(R[k])[inoon][:, ::-1].T for k in ['S_mid', 'T_mid', 'Z_mid'])   # (30, day), surface first
    P = gsw.p_from_z(Zg, LAT)
    SA = gsw.SA_from_SP(Sg, P, LON, LAT)
    CT = gsw.CT_from_pt(SA, Tg)
    N2, Pmid = gsw.Nsquared(SA, CT, P, lat=LAT)
    Zmid = -gsw.z_from_p(Pmid, LAT)                                        # depth [m], + down

    # f. potential energy anomaly phi at Lovejoy mid, same daily profiles
    rho = gsw.sigma0(SA, CT) + 1000.0                                      # (30, day), surface first
    eta = godin(R['zeta_lj'])[inoon]
    zedge = np.vstack([eta, 0.5 * (Zg[1:] + Zg[:-1]), np.full(len(eta), -gh[LJ_MID])])   # (31, day)
    dz = -np.diff(zedge, axis=0)
    H = dz.sum(axis=0)
    rbar = (rho * dz).sum(axis=0) / H
    phi = pd.Series(9.81 / H * ((rbar - rho) * Zg * dz).sum(axis=0), index=noon)
    print('phi at LJ_MID %d: median %.1f, range %.1f-%.1f J m-3' % (yr, phi.median(), phi.min(), phi.max()))
    print('N2 at LJ_MID: median %.1e, 99th pct %.1e s-2; %.1f%% of values <= 0'
          % (np.nanmedian(N2), np.nanpercentile(N2, 99), 100 * np.mean(N2 <= 0)))

    # h. ds/dx along pc_ew, surface to 10 m
    Sth = godin(S10[:, ew_j - J0, ew_i - I0])[inoon]                       # (day, cell)
    SAth = gsw.SA_from_SP(Sth, 5.0, LON, LAT)
    Xc = xk - xk.mean()
    dsdx = pd.Series((SAth - SAth.mean(axis=1, keepdims=True)) @ Xc / (Xc @ Xc), index=noon)
    print('pc_ew cells span %.2f km; ds/dx %d: mean %+.3f, min %+.3f, max %+.3f g/kg/km'
          % (xk[-1] - xk[0], yr, dsdx.mean(), dsdx.min(), dsdx.max()))

    # d. Skagit
    riv = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20260806_river_hydrographs'
                         / ('river_daily_trapsN00_%s_%s.p' % (DS0, DS1)))['Q']['skagit']
    riv = riv[riv.index.year == yr]

    # e/f. wind stress (cove mean, ROMS-applied), east / north from the cove axes
    iv = pd.read_pickle(Ldir['LOo'] / 'DM_outs' / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
    assert (iv.index == T).all()
    tx = AX * iv.tau_al.values + AY * iv.tau_cr.values
    ty = AY * iv.tau_al.values - AX * iv.tau_cr.values
    tmag = pd.Series(godin(np.hypot(tx, ty))[inoon], index=noon)
    tvec = pd.DataFrame({'e': godin(tx)[inoon], 'n': godin(ty)[inoon]}, index=noon)

    # j. bottom DO, lowpassed moorings
    DO = {}
    for sn in ['cp_mid', 'M5']:
        ds = xr.open_dataset(Ldir['LOo'] / 'extract' / GTX / 'moor' / 'pc4' / ('%s_%s_%s.nc' % (sn, MDS0, MDS1)))
        s = pd.Series(ds.oxygen.values[:, 0] * 32 / 1000, index=pd.to_datetime(ds.ocean_time.values))
        DO[sn] = s[s.index.year == yr]
        ds.close()


    return dict(noon=noon, ssh=ssh, lunar=lunar, vmax=vmax, sst=sst, N2=N2, Zmid=Zmid, phi=phi, xk=xk, dsdx=dsdx, SAth=SAth, riv=riv, tmag=tmag, tvec=tvec, DO=DO)


if args.redo == 2:
    daily_fn.unlink(missing_ok=True)
if daily_fn.exists():
    D = pd.read_pickle(daily_fn)
    print('read cache %s' % daily_fn.name)
else:
    D = make_daily()
    pd.to_pickle(D, daily_fn)
    pd.DataFrame({'ssh': D['ssh'], 'sst': D['sst'], 'dsdx': D['dsdx'], 'phi': D['phi'], 'tau_mag': D['tmag'],
                  'tau_e': D['tvec'].e, 'tau_n': D['tvec'].n}).to_csv(daily_fn.with_suffix('.csv'), float_format='%.5g')
    print('saved %s (+ .csv)' % daily_fn)
noon = D['noon']
ssh = D['ssh']
lunar = D['lunar']
vmax = D['vmax']
sst = D['sst']
N2 = D['N2']
Zmid = D['Zmid']
phi = D['phi']
xk = D['xk']
dsdx = D['dsdx']
SAth = D['SAth']
riv = D['riv']
tmag = D['tmag']
tvec = D['tvec']
DO = D['DO']

# fortnights
fn_fort = Ldir['LOo'] / 'DM_outs' / '20261125_pc_seasonal_fortnights' / 'fortnights.p'
FN_PICK = pd.to_datetime(['2024-01-21 01:00', '2024-08-28 17:00'])
_f = pd.read_pickle(fn_fort)
FORT = list(_f.loc[_f.t0.isin(FN_PICK), ['t0', 't1']].itertuples(index=False, name=None))

# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
FS = 13
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
FORT_GREY = '#c4c4c4'
C_CP = mcolors.to_hex(cmc.lajolla(0.05))
C_M5 = mcolors.to_hex(cmc.lajolla(0.97))
PE = [pe.Stroke(linewidth=3.0, foreground='#7a6a2a'), pe.Normal()]
C_TOP, C_BOT = '#e04256', '#4565e8'


def p_ssh(ax):
    ax.axhline(0, color='k', lw=0.6)
    ax.plot(ssh.index, ssh, color='#333333', lw=1.4)
    ax.set_ylabel('subtidal $\\eta$\npc_lj [m]', fontsize=FS)


def p_range(ax):
    ax.plot(lunar.index, lunar['max'], color='#08519c', lw=1.4, label='greater')
    ax.plot(lunar.index, lunar['min'], color='#6baed6', lw=1.4, label='lesser')
    ax.set_ylabel('tidal range\npc_lj [m]', fontsize=FS)
    ax.legend(loc='upper right', fontsize=FS - 3, ncols=2, framealpha=0.9)


def p_sst(ax):
    ax.plot(sst.index, sst, color='#b2182b', lw=1.4)
    ax.set_ylabel('surface T\nLovejoy mid [$^{\\circ}$C]', fontsize=FS)


def p_riv(ax):
    ax.fill_between(riv.index, 0, riv, color='#bcd5e8', lw=0)
    ax.plot(riv.index, riv, color='#2b6ca3', lw=1.4)
    ax.set_ylabel('Skagit $Q_r$\n[m$^3$ s$^{-1}$]', fontsize=FS)
    ax.set_ylim(0, float(riv.max()) * 1.05)


def p_tmag(ax):
    ax.plot(tmag.index, tmag, color='#444444', lw=1.4)
    ax.set_ylabel('$|\\tau|$\n[Pa]', fontsize=FS)
    ax.set_ylim(0, float(tmag.max()) * 1.1)


def p_tvec(ax):
    # scale_units='y': both components share the y-axis scale, so the sticks keep
    # their true direction whatever the panel's aspect
    ax.quiver(mdates.date2num(tvec.index), np.zeros(len(tvec)), tvec.e, tvec.n,
              angles='uv', scale_units='y', scale=1, width=0.0012,
              headwidth=0, headlength=0, headaxislength=0, color='#444444')
    # fit the sticks' actual vertical reach (not symmetric); 15% headroom for the note
    lo, hi = min(float(tvec.n.min()), 0.0), max(float(tvec.n.max()), 0.0)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.15 * (hi - lo))
    ax.set_ylabel('$\\tau$ vectors\n[Pa]', fontsize=FS)
    ax.text(0.995, 0.95, 'up = north; up-cove = left (west)', transform=ax.transAxes,
            ha='right', va='top', fontsize=FS - 4)
    ax._fixed_y = True


def p_n2(ax):
    te = mdates.date2num(noon)
    te = np.r_[te - 0.5, te[-1] + 0.5]
    zz = np.nanmean(Zmid, axis=1)
    ze_ = np.r_[0, 0.5 * (zz[1:] + zz[:-1]), zz[-1] + 0.5 * (zz[-1] - zz[-2])]
    cs = ax.pcolormesh(te, ze_, np.ma.masked_less_equal(N2, 0), shading='flat',
                       cmap=cmocean.cm.dense, norm=mcolors.LogNorm(1e-5, 1e-2), rasterized=True)
    ax.set_ylim(ze_[-1], 0)
    ax.set_ylabel('$N^2$, Lovejoy mid\ndepth [m]', fontsize=FS)
    cax = ax.inset_axes([1.01, 0, 0.012, 1])
    cb = plt.colorbar(cs, cax=cax, extend='both')
    cb.set_label('$N^2$ [s$^{-2}$]', fontsize=FS - 3)
    cb.ax.tick_params(labelsize=FS - 4)
    ax._fixed_y = True


def p_phi(ax):
    ax.plot(phi.index, phi, color='#1b7837', lw=1.4)
    ax.set_ylabel('$\\phi$, Lovejoy mid\n[J m$^{-3}$]', fontsize=FS)
    ax.set_ylim(0, float(phi.max()) * 1.1)
    ax.text(0.995, 0.95, 'energy to mix the column', transform=ax.transAxes, ha='right', va='top',
            fontsize=FS - 4)


def p_vmax(ax):
    ax.plot(vmax.index, vmax.top, color=C_TOP, lw=1.4, label='top third')
    ax.plot(vmax.index, vmax.bot, color=C_BOT, lw=1.4, label='bottom third')
    ax.set_ylabel('max $|u|$ pc_lj\n[m s$^{-1}$]', fontsize=FS)
    ax.legend(loc='upper right', fontsize=FS - 3, ncols=2, framealpha=0.9)
    ax.set_ylim(0, float(vmax.max().max()) * 1.1)


def p_dsdx(ax):
    ax.axhline(0, color='k', lw=0.6)
    ax.plot(dsdx.index, dsdx, color='#542788', lw=1.4)
    ax.set_ylabel('$\\partial S_A/\\partial x$\n[g kg$^{-1}$ km$^{-1}$]', fontsize=FS)
    ax.text(0.995, 0.95, 'pc_ew, 0-10 m; + = head saltier', transform=ax.transAxes, ha='right', va='top', fontsize=FS - 4)


def p_do(ax):
    for thr, col in [(2.0, '#7f2704'), (3.0, '#d94801'), (5.0, '#fdae6b')]:
        ax.axhline(thr, color=col, lw=0.8, ls='--', zorder=1)
    ax.axhspan(0, 2.0, color='#f2ddd3', lw=0, zorder=0)
    ax.plot(DO['cp_mid'].index, DO['cp_mid'], color=C_CP, lw=1.6, zorder=3, label='cp_mid')
    ax.plot(DO['M5'].index, DO['M5'], color=C_M5, lw=1.6, zorder=3, path_effects=PE, label='M5')
    ax.set_ylabel('bottom DO\n[mg L$^{-1}$]', fontsize=FS)
    ax.set_ylim(0, max(10.5, float(max(DO['cp_mid'].max(), DO['M5'].max())) + 0.5))
    ax.legend(loc='upper right', fontsize=FS - 3, ncols=2, framealpha=0.9)


def section_map():
    """Map of the pc_ew line and the cells used for ds/dx (panel h), the pc_lj
    section and Lovejoy mid, over the model bathymetry in the Penn Cove window
    (pc.p bbox + 10 cells, cells outside wb.p drawn as land)."""
    from matplotlib.path import Path as MplPath
    from lo_tools import plotting_functions as pfun
    sl = Ldir['LOo'] / 'section_lines'
    pc, wbp = pd.read_pickle(sl / 'pc.p'), pd.read_pickle(sl / 'wb.p')
    plon, plat = pfun.get_plon_plat(glon, glat)
    dlon, dlat = np.diff(plon[0]).mean(), np.diff(plat[:, 0]).mean()
    aa = [pc.x.min() - 10 * dlon, pc.x.max() + 10 * dlon, pc.y.min() - 10 * dlat, pc.y.max() + 10 * dlat]
    in_wb = MplPath(np.c_[wbp.x, wbp.y]).contains_points(np.c_[glon.ravel(), glat.ravel()]).reshape(glon.shape)
    wet = (gm == 1) & in_wb
    fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
    ax.pcolormesh(plon, plat, np.ma.masked_where(wet, np.ones(gm.shape)), shading='flat',
                  cmap=mcolors.ListedColormap(['#f2f2f2']), rasterized=True)
    cs = ax.pcolormesh(plon, plat, np.ma.masked_where(~wet, gh), shading='flat', cmap=cmocean.cm.deep,
                       vmin=0, vmax=30, rasterized=True)
    pfun.add_coast(ax, color='k', linewidth=0.5)
    xf = 0.5 * (glon[0, lj_fi] + glon[0, lj_fi + 1])
    ax.plot([xf, xf], [glat[lj_fj.min(), 0] - dlat / 2, glat[lj_fj.max(), 0] + dlat / 2], '-', color='#e04256',
            lw=3, label='pc_lj section (u-faces)', zorder=4)
    ax.plot(ew.x, ew.y, '-', color='k', lw=1.2, zorder=5, label='pc_ew (drawn)')
    drop = ew_all.iloc[n_ok:]
    drop = drop[gm[drop.j, drop.i] == 1]
    ax.scatter(glon[drop.j, drop.i], glat[drop.j, drop.i], s=30, facecolor='none', ec='k', lw=0.8, zorder=6,
               label='pc_ew cells, h < 10 m (not used)')
    ax.scatter(glon[ew_j, ew_i], glat[ew_j, ew_i], c=gh[ew_j, ew_i], cmap=cmocean.cm.deep, vmin=0, vmax=30,
               s=40, ec='w', lw=1, zorder=6, label='pc_ew cells used (h >= 10 m)')
    ax.scatter(glon[LJ_MID], glat[LJ_MID], marker='*', s=220, c='#ffd23f', ec='k', lw=0.8, zorder=7,
               label='Lovejoy mid (panels c, f)')
    for k, txt in [(0, 'x = %.2f km\nh = %.1f m'), (len(ew_j) - 1, 'x = %.2f km\nh = %.1f m')]:
        ax.annotate(txt % (xk[k], gh[ew_j[k], ew_i[k]]), (glon[ew_j[k], ew_i[k]], glat[ew_j[k], ew_i[k]]),
                    xytext=(0, -26), textcoords='offset points', ha='center', va='top', fontsize=9,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground='w')])
    ax.axis(aa)
    pfun.dar(ax)
    ax.set_xticks([-122.75, -122.70, -122.65], ['-122.75', '-122.70', '-122.65'])
    ax.set_yticks([48.20, 48.22, 48.24, 48.26], ['48.20', '48.22', '48.24', '48.26'])
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    fig.colorbar(cs, ax=ax, shrink=0.8, label='model h [m]')
    ax.set_title('$\\partial S_A/\\partial x$ cells along pc_ew (pc_lp end to the first cell with h < 10 m), '
                 '%d cells over %.2f km' % (len(ew_j), xk[-1] - xk[0]), fontsize=10)
    fn = out_dir / 'dsdx_section_map.png'
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)


section_map()

PANELS = [p_ssh, p_range, p_sst, p_riv, p_tvec, p_phi, p_vmax, p_dsdx, p_do]
HPP = {p_n2: 2.4}


def build(panels, tag, spans=()):
    h = [HPP.get(f, 1.6) for f in panels]
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(11.5, sum(h)),
                             gridspec_kw=dict(height_ratios=h))
    for f, ax, lab in zip(panels, axes, 'abcdefghijklmn'):
        for s0, s1 in spans:
            ax.axvspan(s0, s1, color=FORT_GREY, lw=0, zorder=-1)
        f(ax)
        if f is p_n2:                    # the colour field hides the grey span: mark its edges
            for s0, s1 in spans:
                for x in (s0, s1):
                    ax.axvline(x, color='w', ls='--', lw=1.2, zorder=5)
        ax.grid(**GRID)
        ax.tick_params(labelsize=FS - 2)
        ax.text(0.005, 0.93, lab, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold', va='top',
                path_effects=[pe.withStroke(linewidth=3, foreground='w')])
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axes[-1].set_xlim(pd.Timestamp('%d-01-01' % yr), pd.Timestamp('%d-01-01' % (yr + 1)))
    fig.tight_layout(h_pad=0.4)
    fig.align_ylabels(axes)
    fn = out_dir / ('pc_%s_%s_%d.png' % (tag, GTX, yr))
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)


build(PANELS, 'forcing_stack')
spans = [(a, b) for a, b in FORT if a.year == yr or b.year == yr]
if spans:
    build(PANELS, 'forcing_stack_fortnights', spans=spans)
