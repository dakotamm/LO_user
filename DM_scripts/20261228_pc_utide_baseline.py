"""
The tidal velocity utide predicts at pc_lj, against what the model does.

Two nested baselines, both from utide fits to the full 2024-2025 hourly record:
    B  BAROTROPIC   fit the section transport Q, reconstruct Q_B(t), spread it as a slab
                    u_B = Q_B / A(t) over every depth bin and face.
    A  STATIONARY 3D TIDE   fit every 1 m depth bin of the width-mean profile, and every
                    face's depth average, separately; reconstruct each.
    model = mean + B + (A - B) + leftover
        A - B      the average layered / lateral tide (the part locked to tidal phase)
        leftover   model - mean - A: everything not locked to tidal phase (stratification
                   and river changing the tide, wind incl. S1, the subtidal exchange)

FITS as 20261110_pc_cove_tide_maps.py: OLS, nodal corrections, no trend, the 11 tides
M2 S2 N2 K2 K1 O1 P1 Q1 M4 MS4 M6 plus S1. S1 is fitted so it doesn't leak into K1 / P1
(2 years resolves them), then left OUT of the prediction: it is mostly the daily wind
(20261027_pc_diurnal_S1.py). The fitted mean is zeroed before reconstructing (utide adds it
back even with constit=). A series is fitted only if it has data in >= 99% of hours.
Fit on 2024-2025; statistics on 2024 only (Dec 2025 freshwater event kept out).

STEP 0  pc_lj hourly cache from the pc_cove box (as 20261117_pc_every_flood_ebb.py):
        Qb, Ab in 1 m bins of depth below the moving surface; per-face sum u dz and H; Q, A;
        drho = sigma0 bottom - top s-level, width-weighted over the faces
STEP 1  fits + reconstructions (B, A, S1 part), cached
STEP 2  how much of the model the tide explains: rms and skill by depth and face, hourly and
        tidal band (Godin removed); example time series
STEP 3  the tidal-band leftover split by 73 h band fits: S1, D1 / D2 / D3+ change, off-band;
        daily D2 / D1 amplitude through the year, model vs A, with drho and wind stress
STEP 4  every 2024 flood / ebb at its peak hour (lunar-day greater / lesser, as
        20261117_pc_every_flood_ebb.py): model vs predicted A and B; the peak leftover coloured by
        spring/neap, tropic/equatorial, wind and strat class

OUTPUT LO_output/DM_outs/20261228_pc_utide_baseline/

run 20261228_pc_utide_baseline.py [-redo0 True] [-redo1 True] [-w0 2024-08-24 -w1 2024-09-07]
"""
import argparse
import os
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(_v, '1')        # one BLAS thread: utide is ~3x faster this way
import pickle
from time import time as clock

import numpy as np
import pandas as pd
import xarray as xr
import gsw
import utide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates

from lo_tools import Lfun, zfun

parser = argparse.ArgumentParser()
parser.add_argument('-redo0', default=False, type=Lfun.boolean_string)   # rebuild the STEP 0 cache
parser.add_argument('-redo1', default=False, type=Lfun.boolean_string)   # refit STEP 1
parser.add_argument('-w0', default='2024-08-24', type=str)               # example window (STEP 2 time series)
parser.add_argument('-w1', default='2024-09-07', type=str)
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
DS0, DS1 = '2024.01.01', '2025.12.31'
YEAR = 2024                               # statistics year
SIGN = -1                                 # section-positive (east) is out of the cove
XI_U, ETA = 23, np.arange(14, 6, -1)      # pc_lj u faces in the box, north to south
EDGES = np.arange(0, 31, 1.0)             # profile bins, depth below the surface [m]
BLK = 744                                 # hours per box read (31 days)
CONS = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1', 'M4', 'MS4', 'M6', 'S1']
TIDE = [c for c in CONS if c != 'S1']     # the prediction
KW = dict(method='ols', conf_int='linear', constit=CONS, nodal=True, trend=False, verbose=False)
LAT = 48.23

gridname, tag, ex_name = GTAGEX.split('_')
Ldir = Lfun.Lstart(gridname=gridname, tag=tag, ex_name=ex_name)
box_fn = Ldir['LOo'] / 'extract' / GTAGEX / 'box' / ('pc_cove_%s_%s.nc' % (DS0, DS1))
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_utide_baseline'
out_dir.mkdir(parents=True, exist_ok=True)
c0_fn, c1_fn = out_dir / 'pc_lj_hourly.npz', out_dir / 'fits.p'

# ------------------------------------------------------------------ STEP 0: pc_lj hourly cache
"""
Same profile definition as the pc_lj profile work (20261113 baseline profiles, 20261117 every
flood/ebb): each cell's transport u dz dy is split among the 1 m bins of depth below the moving
surface it overlaps, so sum_b Qb = Q exactly, and U_b = Qb / Ab. The faces are the depth
average sum u dz / sum dz. The box is chunked one hour x the whole box, so it is read in
31-day blocks and pc_lj is cut from each.
"""


def binned_QA(u, zw, dy):
    """Qb, Ab (t, b) in the EDGES bins of depth below the moving surface (sum_b Qb = Q)"""
    dz = np.diff(zw, axis=1)
    q = u * dz * dy
    dw = zw[:, -1:, :] - zw                                          # depth below the surface of each interface
    d_top, d_bot = dw[:, 1:, :], dw[:, :-1, :]
    assert d_bot.max() < EDGES[-1]
    nb = len(EDGES) - 1
    Qb, Ab = np.zeros((len(u), nb)), np.zeros((len(u), nb))
    for b in range(nb):
        ov = np.clip(np.minimum(d_bot, EDGES[b + 1]) - np.maximum(d_top, EDGES[b]), 0, None)
        Qb[:, b] = (q * ov / dz).sum(axis=(1, 2))
        Ab[:, b] = (ov * dy).sum(axis=(1, 2))
    assert np.allclose(Qb.sum(axis=1), q.sum(axis=(1, 2)))
    return Qb, Ab


if args.redo0 or not c0_fn.exists() or 'drho' not in np.load(c0_fn).files:
    tt = clock()
    ds = xr.open_dataset(box_fn)
    T = ds.ocean_time.values
    dy = (1 / ds['pn'].isel(eta_rho=ETA, xi_rho=[XI_U, XI_U + 1]).values).mean(axis=-1)   # (p,)
    lon_f = ds['lon_u'].isel(eta_u=ETA, xi_u=XI_U).values
    lat_f = ds['lat_u'].isel(eta_u=ETA, xi_u=XI_U).values
    out = {k: [] for k in ['Qb', 'Ab', 'UDZ', 'H', 'drho']}
    for a in range(0, len(T), BLK):
        sl = slice(a, min(a + BLK, len(T)))
        u = SIGN * ds['u'].isel(ocean_time=sl, xi_u=XI_U, eta_u=ETA).values.astype(float)        # (t, k, p) + in
        zw = ds['z_w'].isel(ocean_time=sl, eta_rho=ETA, xi_rho=[XI_U, XI_U + 1]).values.mean(axis=-1)
        Qb, Ab = binned_QA(u, zw, dy)
        dz = np.diff(zw, axis=1)
        ts = {vn: ds[vn].isel(ocean_time=sl, s_rho=[0, -1], eta_rho=ETA, xi_rho=[XI_U, XI_U + 1]).values.mean(axis=-1)
              for vn in ['salt', 'temp']}                                                       # (t, bot/top, p)
        SA = gsw.SA_from_SP(ts['salt'], 0, lon_f, lat_f)
        sig = gsw.sigma0(SA, gsw.CT_from_pt(SA, ts['temp']))
        drho = ((sig[:, 0] - sig[:, 1]) * dy).sum(axis=1) / dy.sum()                           # width-weighted bottom - top
        for k, v in zip(out, [Qb, Ab, (u * dz).sum(axis=1), dz.sum(axis=1), drho]):
            out[k].append(v)
        print('  %s  %.0f s' % (str(T[sl.start])[:10], clock() - tt), flush=True)
    ds.close()
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(c0_fn, T=T, dy=dy, edges=EDGES, **out)
    print('STEP 0 cache written: %s (%.0f s)' % (c0_fn, clock() - tt))

C0 = np.load(c0_fn)
T, dy = C0['T'], C0['dy']
Qb, Ab, UDZ, H, DRHO = C0['Qb'], C0['Ab'], C0['UDZ'], C0['H'], C0['drho']   # DRHO hourly, sigma0 bot - top
Q, A = Qb.sum(axis=1), Ab.sum(axis=1)
WET = 0.5 * dy.mean()                                                # a bin is wet with at least half a face
Ub = np.where(Ab >= WET, Qb / np.maximum(Ab, 1e-12), np.nan)         # (t, b) width-mean u per bin
Uf = UDZ / H                                                         # (t, p) depth average per face
zc = 0.5 * (EDGES[1:] + EDGES[:-1])                                  # bin centres
xe = np.r_[0, np.cumsum(dy)] / 1000                                  # face edges [km] from the north end
xc = 0.5 * (xe[1:] + xe[:-1])
print('pc_lj: %d hours, %d faces, width %.0f m; Q %+.0f to %+.0f m3/s; bins wet >= 99%% of hours: %d (to %.0f m)'
      % (len(T), len(dy), dy.sum(), Q.min(), Q.max(), (np.isfinite(Ub).mean(0) >= .99).sum(),
         EDGES[1:][np.isfinite(Ub).mean(0) >= .99].max()))

# ------------------------------------------------------------------ STEP 1: fits and reconstructions
"""
B is fitted on Q, not on Ubar = Q/A: the transport's tide is the prism's, set by sea level, so
it is the cleanest barotropic tide; dividing by the actual A(t) turns it into a slab speed.
A is fitted on each bin's U_b and each face's depth average (scalar fits of the section-normal
component, + = into the cove). Bins wet in < 99% of hours (the deep bins that empty at low
water in a surface-following frame) are not fitted and stay NaN.
"""


def solve(x):
    """utide coef of series x (NaN where missing), or None if < 99% of hours valid"""
    ok = np.isfinite(x)
    if ok.mean() < 0.99:
        return None
    return utide.solve(T[ok], x[ok], lat=LAT, **KW)


def recon(c, cons):
    """reconstruction of constituents cons on all hours, mean removed (NaN if no fit)"""
    if c is None:
        return np.full(len(T), np.nan)
    c = pickle.loads(pickle.dumps(c))                                # copy, then zero the mean
    c['mean'] = 0.0
    return utide.reconstruct(T, c, constit=cons, verbose=False).h


if args.redo1 or not c1_fn.exists():
    tt = clock()
    F = {'Q': solve(Q), 'bin': [solve(Ub[:, b]) for b in range(Ub.shape[1])],
         'face': [solve(Uf[:, p]) for p in range(Uf.shape[1])]}
    R = {'QB': recon(F['Q'], TIDE),
         'UA_b': np.stack([recon(c, TIDE) for c in F['bin']], 1),
         'S1_b': np.stack([recon(c, ['S1']) for c in F['bin']], 1),
         'UA_f': np.stack([recon(c, TIDE) for c in F['face']], 1),
         'S1_f': np.stack([recon(c, ['S1']) for c in F['face']], 1),
         'mean_b': np.array([np.nan if c is None else c['mean'] for c in F['bin']]),
         'mean_f': np.array([c['mean'] for c in F['face']])}
    pickle.dump({'F': F, 'R': R, 'cons': CONS, 'tide': TIDE, 'kw': KW}, open(c1_fn, 'wb'))
    print('STEP 1 fits written: %s (%.0f s)' % (c1_fn, clock() - tt))

FR = pickle.load(open(c1_fn, 'rb'))
F, R = FR['F'], FR['R']
UB = R['QB'] / A                                                     # (t,) barotropic slab
UA_b, UA_f = R['UA_b'], R['UA_f']
LEFT_b = Ub - R['mean_b'] - UA_b                                     # leftover, (t, b)
LEFT_f = Uf - R['mean_f'] - UA_f                                     # (t, p)
fit_b = np.array([c is not None for c in F['bin']])


def amp(c, n):
    return np.nan if c is None else c.A[list(c.name).index(n)]


print('amplitudes [cm/s]   slab = Q amp / mean A;  bins 0-1 m, 10-11 m, %d-%d m;  faces N, S'
      % (np.flatnonzero(fit_b)[-1], np.flatnonzero(fit_b)[-1] + 1))
for n in ['M2', 'S2', 'N2', 'K1', 'O1', 'M4', 'S1']:
    bl = np.flatnonzero(fit_b)[-1]
    print('  %-3s  Q %4.0f m3/s  slab %4.1f   bins %4.1f %4.1f %4.1f   faces %4.1f %4.1f'
          % (n, amp(F['Q'], n), 100 * amp(F['Q'], n) / A.mean(), *[100 * amp(F['bin'][b], n) for b in [0, 10, bl]],
             100 * amp(F['face'][0], n), 100 * amp(F['face'][-1], n)))

# ------------------------------------------------------------------ STEP 2: how much of the model the tide explains (YEAR)
"""
All stats are about the fitted mean (rms, not std), over YEAR. Skill = 1 - ms(leftover) / ms(model),
the share of the model's variance about its mean that the prediction reproduces hour by hour
(can go negative if the prediction is out of phase). 'tidal band' = the same with the Godin
low-pass removed from every series first, so the subtidal exchange is out of both sides; the
leftover's Godin part is the subtidal residual. The Godin filter runs on the full 2 years
(NaN gaps in the fitted bins, < 1% of hours, interpolated in time first) and is then cut to YEAR.
"""
yr = (T >= np.datetime64('%d-01-01' % YEAR)) & (T < np.datetime64('%d-01-01' % (YEAR + 1)))


def fill(x):
    return pd.DataFrame(x).interpolate(limit_direction='both').to_numpy()


def godin(x):
    return zfun.lowpass(fill(x), f='godin')


ms = lambda x: np.nanmean(x[yr] ** 2, axis=0)
rms = lambda x: np.sqrt(ms(x))
S = {}
for k, X, M, UA, LEFT in [('bin', Ub[:, fit_b], R['mean_b'][fit_b], UA_b[:, fit_b], LEFT_b[:, fit_b]),
                          ('face', Uf, R['mean_f'], UA_f, LEFT_f)]:
    Xm = X - M
    LB = Xm - UB[:, None]                                            # leftover from the slab alone
    hf = lambda x: fill(x) - godin(x)
    Xh, LEFTh, LBh = hf(Xm), hf(LEFT), hf(LB)
    S[k] = pd.DataFrame({'rms_model': rms(Xm), 'rms_A': rms(UA), 'rms_B': rms(np.tile(UB[:, None], (1, X.shape[1]))),
                         'rms_left': rms(LEFT), 'rms_left_tidal': rms(LEFTh), 'rms_left_sub': rms(godin(LEFT)),
                         'rms_S1': rms((R['S1_b'][:, fit_b] if k == 'bin' else R['S1_f'])),
                         'skill_A': 1 - ms(LEFT) / ms(Xm), 'skill_B': 1 - ms(LB) / ms(Xm),
                         'skill_A_tidal': 1 - ms(LEFTh) / ms(Xh), 'skill_B_tidal': 1 - ms(LBh) / ms(Xh)},
                        index=pd.Index(zc[fit_b] if k == 'bin' else np.round(xc, 3),
                                       name='depth_m' if k == 'bin' else 'x_km_from_north'))
    S[k].to_csv(out_dir / ('stats_%s.csv' % k), float_format='%.4f')
    print('%s (%d %s)  skill A %.2f to %.2f, B %.2f to %.2f;  tidal band A %.2f to %.2f, B %.2f to %.2f'
          % (k, len(S[k]), k + 's', S[k].skill_A.min(), S[k].skill_A.max(), S[k].skill_B.min(), S[k].skill_B.max(),
             S[k].skill_A_tidal.min(), S[k].skill_A_tidal.max(), S[k].skill_B_tidal.min(), S[k].skill_B_tidal.max()))
# section-wide, area-weighted (time-mean Ab over YEAR) for the bins
w = Ab[yr][:, fit_b].mean(0)
for col in ['rms_model', 'rms_A', 'rms_B', 'rms_left', 'rms_left_tidal', 'rms_left_sub', 'rms_S1']:
    print('  bins area-weighted %-15s %5.2f cm/s' % (col, 100 * np.sqrt(np.sum(w * S['bin'][col] ** 2) / w.sum())))

# ------------------------------------------------------------------ STEP 2 figure: rms and skill, profile and faces
C = {'model': 'k', 'A': '#0077BB', 'B': '0.55', 'left': '#CC3311'}
fig, axs = plt.subplots(2, 2, figsize=(11, 9))
for r, k in enumerate(['bin', 'face']):
    s = S[k]
    y = s.index.values
    pl = (lambda ax, x, *a, **kw: ax.plot(100 * x if 'rms' in a[-1] else x, y, *a[:-1], **kw)) if k == 'bin' else \
         (lambda ax, x, *a, **kw: ax.plot(y, 100 * x if 'rms' in a[-1] else x, *a[:-1], **kw))
    ax = axs[r, 0]
    for col, c, ls, lab in [('rms_model', C['model'], '-', 'model'), ('rms_A', C['A'], '-', 'A: 3D tide'),
                            ('rms_B', C['B'], '-', 'B: barotropic slab'), ('rms_left', C['left'], '-', 'leftover'),
                            ('rms_left_tidal', C['left'], '--', 'leftover, tidal band'),
                            ('rms_left_sub', C['left'], ':', 'leftover, subtidal'), ('rms_S1', '#EE7733', '-', 'S1 (wind)')]:
        pl(ax, s[col], ls, 'rms', color=c, lw=1.8 if col in ['rms_model', 'rms_A'] else 1.2, label=lab)
    ax = axs[r, 1]
    for col, c, ls, lab in [('skill_A', C['A'], '-', 'A hourly'), ('skill_A_tidal', C['A'], '--', 'A tidal band'),
                            ('skill_B', C['B'], '-', 'B hourly'), ('skill_B_tidal', C['B'], '--', 'B tidal band')]:
        pl(ax, s[col], ls, 'skill', color=c, lw=1.5, label=lab)
    for ax, lab in zip(axs[r], ['rms about the mean [cm/s]', 'skill  1 - ms(leftover) / ms(model)']):
        if k == 'bin':
            ax.set_xlabel(lab); ax.set_ylabel('depth below the surface [m]'); ax.invert_yaxis()
        else:
            ax.set_ylabel(lab); ax.set_xlabel('distance across from the north end [km]')
        ax.grid(alpha=0.3)
    axs[r, 1].set_xlim(-0.25, 1) if k == 'bin' else axs[r, 1].set_ylim(-0.25, 1)
    (axs[r, 1].axvline if k == 'bin' else axs[r, 1].axhline)(0, color='k', lw=0.8)
    axs[r, 0].set_title('%s: rms' % ('Width-mean profile' if k == 'bin' else 'Depth average at each face'), fontweight='bold')
    axs[r, 1].set_title('%s: skill of the prediction' % ('Width-mean profile' if k == 'bin' else 'Depth average at each face'),
                        fontweight='bold')
axs[0, 0].legend(fontsize=8, loc='lower right'); axs[0, 1].legend(fontsize=8, loc='lower left')
fig.suptitle('pc_lj, %d: utide prediction (fit %s-%s, S1 left out) vs model' % (YEAR, DS0[:4], DS1[:4]), fontweight='bold')
fig.tight_layout()
fig.savefig(out_dir / 'skill.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ STEP 2 figure: example time series
w = (T >= np.datetime64(args.w0)) & (T < np.datetime64(args.w1))
bl = np.flatnonzero(fit_b)[-1]
rows = [('Q [m3/s]', Q - F['Q']['mean'], R['QB'], None, 1)] + \
       [('%d-%d m [cm/s]' % (b, b + 1), Ub[:, b] - R['mean_b'][b], UA_b[:, b], UB, 100) for b in [0, 10, bl]]
fig, axs = plt.subplots(len(rows), 1, figsize=(13, 10), sharex=True)
for ax, (lab, x, a, bslab, f) in zip(axs, rows):
    ax.axhline(0, color='0.7', lw=0.6)
    ax.plot(T[w], f * x[w], color=C['model'], lw=1.4, label='model (mean removed)')
    if bslab is not None:
        ax.plot(T[w], f * bslab[w], color=C['B'], lw=1.0, label='B: barotropic slab')
        ax.plot(T[w], f * a[w], color=C['A'], lw=1.2, label='A: 3D tide')
        ax.plot(T[w], f * (x - a)[w], color=C['left'], lw=0.9, label='leftover')
    else:
        ax.plot(T[w], f * a[w], color=C['B'], lw=1.2, label='B: utide Q')
        ax.plot(T[w], f * (x - a)[w], color=C['left'], lw=0.9, label='leftover')
    ax.set_ylabel(lab); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper right', ncol=4)
axs[-1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2))
axs[0].set_title('pc_lj  %s to %s  (+ = into the cove)' % (args.w0, args.w1), fontweight='bold')
fig.tight_layout()
fig.savefig(out_dir / ('timeseries_%s_%s.png' % (args.w0, args.w1)), dpi=200, transparent=True)
plt.close(fig)
print('figures in %s' % out_dir)

# ------------------------------------------------------------------ STEP 3: what the tidal-band leftover is made of
"""
Short-window band fits, as 20261027_tidal_ellipses_windowed.py -mode bands: a 73 h least-squares fit
of a constant, a linear trend and five bands at nominal periods (D1 24.84, D2 12.42, D3 8.28, D4 6.21,
D6 4.14 h), one window every 24 h, each window's fit kept for its central 24 h. 73 h can't split
M2 / S2 / N2 or K1 / O1 / S1, so each band is the band AS IT IS in those 3 days. The same fit is
run on the model, on A, and on the S1 reconstruction, and their difference band by band splits the
tidal-band leftover hf(model - mean - A) EXACTLY into
    S1         the average daily wind cycle, windowed (it lands in D1)
    D1 change  model D1 - A D1 - S1: the diurnal current departing from its stationary fit
    D2 change  model D2 - A D2: the semidiurnal tide departing from its fit (stratification, ...)
    D3+ change model D3 + D4 + D6 - same of A: overtides
    off-band   the rest: tidal-band flow at no tidal frequency (wind events, internal waves, ...)
Shares are COVARIANCE shares, mean(part * total) / ms(total): they add to 1 exactly, and a part
that cancels the others shows as negative.
"""
WH = 73
BAND_P = {'D1': 24.84, 'D2': 12.4206, 'D3': 8.2804, 'D4': 6.2103, 'D6': 4.1402}
th = np.arange(WH) - WH // 2
G = np.column_stack([np.ones(WH), th / (WH // 2)] + sum([[np.cos(2 * np.pi * th / P), np.sin(2 * np.pi * th / P)]
                                                          for P in BAND_P.values()], []))
PINV = np.linalg.pinv(G)                                             # (12, 73)
CEN = np.arange(WH // 2 + 12, len(T) - WH // 2 - 12, 24)             # window centres; kept hours c-12 .. c+11
KEEP = slice(CEN[0] - 12, CEN[-1] + 12)                              # contiguous hours covered


def wfit(Y):
    """band fits of Y (t, s): {band: (t, s) component on the kept hours, NaN elsewhere}, {band: (nw, s) amplitude}"""
    Y = fill(Y)
    win = np.stack([Y[c - WH // 2:c + WH // 2 + 1] for c in CEN])   # (nw, 73, s)
    cf = np.einsum('kh,whs->wks', PINV, win)                        # (nw, 12, s)
    comp, amp = {}, {}
    for i, b in enumerate(BAND_P):
        j = 2 + 2 * i
        g = G[WH // 2 - 12:WH // 2 + 12, j:j + 2]                    # (24, 2) central hours
        x = np.full(Y.shape, np.nan)
        x[KEEP] = np.einsum('hj,wjs->whs', g, cf[:, j:j + 2]).reshape(-1, Y.shape[1])
        comp[b], amp[b] = x, np.hypot(cf[:, j], cf[:, j + 1])
    return comp, amp


SER = {'bin': (Ub[:, fit_b] - R['mean_b'][fit_b], UA_b[:, fit_b], R['S1_b'][:, fit_b]),
       'face': (Uf - R['mean_f'], UA_f, R['S1_f'])}
W, PART = {}, {}
for k, (Xm, UA, S1) in SER.items():
    W[k] = [wfit(x) for x in (Xm, UA, S1)]                          # [(comp, amp) model, A, S1]
    (cm, _), (ca, _), (cs, _) = W[k]
    tot = fill(Xm - UA) - godin(Xm - UA)                             # hf leftover
    P = {'S1': cs['D1'], 'D1 change': cm['D1'] - ca['D1'] - cs['D1'], 'D2 change': cm['D2'] - ca['D2'],
         'D3+ change': sum(cm[b] - ca[b] for b in ['D3', 'D4', 'D6'])}
    P['off-band'] = tot - sum(P.values())
    PART[k] = (tot, P)
yk = yr & np.isfinite(PART['bin'][0][:, 0]) & np.isfinite(PART['bin'][1]['D2 change'][:, 0])
SH = {}
for k, (tot, P) in PART.items():
    d = {'rms_left_tidal': np.sqrt(np.nanmean(tot[yk] ** 2, 0))}
    for n, x in P.items():
        d['rms_' + n] = np.sqrt(np.nanmean(x[yk] ** 2, 0))
        d['share_' + n] = np.nanmean(x[yk] * tot[yk], 0) / np.nanmean(tot[yk] ** 2, 0)
    SH[k] = pd.DataFrame(d, index=S[k].index)
    SH[k].to_csv(out_dir / ('leftover_split_%s.csv' % k), float_format='%.4f')
w = Ab[yr][:, fit_b].mean(0)
print('STEP 3  tidal-band leftover split (2024; bins area-weighted, faces width-weighted):')
for k, wt in [('bin', w), ('face', dy)]:
    tot, P = PART[k]
    msT = np.sum(wt * np.nanmean(tot[yk] ** 2, 0)) / wt.sum()
    print('  %-4s total rms %.2f cm/s;  ' % (k, 100 * np.sqrt(msT)) + ',  '.join(
        '%s rms %.2f share %+.2f' % (n, 100 * np.sqrt(np.sum(wt * np.nanmean(x[yk] ** 2, 0)) / wt.sum()),
                                      np.sum(wt * np.nanmean(x[yk] * tot[yk], 0)) / wt.sum() / msT) for n, x in P.items()))

# ------------------------------------------------------------------ STEP 3 figure: split of the tidal-band leftover
PC = {'S1': '#EE7733', 'D1 change': '#009988', 'D2 change': '#0077BB', 'D3+ change': '#AA3377', 'off-band': '0.45'}
fig, axs = plt.subplots(2, 2, figsize=(11, 9))
for r, k in enumerate(['bin', 'face']):
    s, y = SH[k], SH[k].index.values
    for c, (pre, lab) in enumerate([('rms_', 'rms [cm/s]'), ('share_', 'share of ms(tidal-band leftover)')]):
        ax = axs[r, c]
        if pre == 'rms_':
            xs = [('left_tidal', C['left'], '--', 'tidal-band leftover')] + [(n, PC[n], '-', n) for n in PC]
        else:
            xs = [(n, PC[n], '-', n) for n in PC]
        for n, col, ls, lb in xs:
            v = s[pre + n].values * (100 if pre == 'rms_' else 1)
            (ax.plot(v, y, ls, color=col, lw=1.6, label=lb) if k == 'bin' else ax.plot(y, v, ls, color=col, lw=1.6, label=lb))
        if k == 'bin':
            ax.set_xlabel(lab); ax.set_ylabel('depth below the surface [m]'); ax.invert_yaxis()
        else:
            ax.set_ylabel(lab); ax.set_xlabel('distance across from the north end [km]')
        if pre == 'share_':
            (ax.axvline if k == 'bin' else ax.axhline)(0, color='k', lw=0.8)
        ax.grid(alpha=0.3)
        ax.set_title('%s: %s' % ('Width-mean profile' if k == 'bin' else 'Depth average at each face',
                                 'rms' if pre == 'rms_' else 'share (adds to 1)'), fontweight='bold')
axs[0, 0].legend(fontsize=8, loc='lower right')
fig.suptitle('pc_lj, %d: tidal-band leftover (model - mean - A, Godin removed) split by 73 h band fits' % YEAR, fontweight='bold')
fig.tight_layout()
fig.savefig(out_dir / 'leftover_split.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ STEP 3b figure: the year of D2 and D1 amplitude, model vs A
"""
Daily 73 h band amplitudes of the model against the same fit of A, at the surface, 10-11 m and the
deepest fitted bin, plus the slab (Q/A against B). Top: Godin drho and along-cove stress (applied
model stress, tau_cove.npz, + up-cove). The correlations printed are of the daily amplitude
difference model - A with Godin drho and |tau_along| at the window centre.
"""
tau = np.load(Ldir['LOo'] / 'DM_outs' / '20261104_pc_forcing_states' / 'tau_cove.npz')
assert (tau['t'] == T).all()
TAU_AL = zfun.lowpass(tau['tau'].astype(float), f='godin')
TAU_CR = zfun.lowpass(tau['tau_cr'].astype(float), f='godin')
DRHO_G = godin(DRHO[:, None])[:, 0]
(_, am), (_, aa), _ = W['bin']
_, sl_amp = wfit(np.column_stack([Q / A - np.nanmean(Q / A), UB]))
tc = T[CEN]
wy = (tc >= np.datetime64('%d-01-01' % YEAR)) & (tc < np.datetime64('%d-01-01' % (YEAR + 1)))
BSEL = [0, 10, np.flatnonzero(fit_b)[-1]]
DCOL = ['#CC3311', '#0077BB', '#332288']
fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
ax = axs[0]
ax.plot(T[yr], DRHO_G[yr], color='k', lw=1.2, label='Godin drho (bottom - top)')
ax.set_ylabel('drho [kg m$^{-3}$]'); ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(T[yr], TAU_AL[yr], color='#EE7733', lw=0.9, label='Godin tau along (+ up-cove)')
ax2.axhline(0, color='#EE7733', lw=0.5); ax2.set_ylabel('tau along [Pa]', color='#EE7733')
ax.legend(loc='upper left', fontsize=8); ax2.legend(loc='upper right', fontsize=8)
for ax, b in zip(axs[1:], ['D2', 'D1']):
    if b == 'D2':
        ax.plot(tc[wy], 100 * sl_amp[b][wy, 0], color='0.5', lw=1.0, label='slab Q/A')
        ax.plot(tc[wy], 100 * sl_amp[b][wy, 1], '--', color='0.5', lw=1.0, label='B')
    for j, c in zip(BSEL, DCOL):
        jj = np.flatnonzero(fit_b).tolist().index(j)
        ax.plot(tc[wy], 100 * am[b][wy, jj], color=c, lw=1.2, label='model %d-%d m' % (j, j + 1))
        ax.plot(tc[wy], 100 * aa[b][wy, jj], '--', color=c, lw=1.0, label='A %d-%d m' % (j, j + 1))
        dd = am[b][wy, jj] - aa[b][wy, jj]
        i = np.searchsorted(T, tc[wy])
        print('  %s %2d-%2d m: model/A amp mean %.2f; r(model-A, drho) %+.2f, r(model-A, |tau_al|) %+.2f, r(model-A, |tau_cr|) %+.2f'
              % (b, j, j + 1, am[b][wy, jj].mean() / aa[b][wy, jj].mean(), np.corrcoef(dd, DRHO_G[i])[0, 1],
                 np.corrcoef(dd, np.abs(TAU_AL[i]))[0, 1], np.corrcoef(dd, np.abs(TAU_CR[i]))[0, 1]))
    ax.set_ylabel('%s amplitude [cm/s]' % b); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=4, loc='upper left')
axs[2].set_title('D1 band: A has no S1, so the daily wind cycle shows as model above A', fontsize=9)
axs[0].set_title('pc_lj, %d: daily 73 h band amplitudes, model (solid) vs stationary 3D tide A (dashed)' % YEAR, fontweight='bold')
fig.tight_layout()
fig.savefig(out_dir / ('band_amp_%d.png' % YEAR), dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ STEP 4: every flood and ebb at its peak hour
"""
Peaks as 20261117_pc_every_flood_ebb.py: half-cycles = runs of sign(Q) (runs < 3 h are slack jitter),
peak = max |Q|, lunar days = 4 half-cycles F E F E tiled from the picks.csv baseline flood,
greater / lesser = bigger / smaller of each day. Prediction at a peak hour = fitted mean + A (bins
not fitted, i.e. wet < 99% of hours, have none); B = the slab (Q mean + Q_B) / A.
Classes as 20261117 STEP 6, with two changes: the D2 / D1 envelopes are |hilbert| of the band
reconstructed from this script's Q fit (not the cell-by-cell ubar fits; same quantity), and the
stress is the applied model stress from tau_cove.npz.
"""
from scipy.signal import hilbert

MIN_RUN = 3
PAD = np.timedelta64(2, 'D')
BAND = {'D2': ['M2', 'S2', 'N2', 'K2'], 'D1': ['K1', 'O1', 'P1', 'Q1']}
TTH = 0.01
CCOL = {'spring': '#CC3311', 'neap': '#33BBEE', 'tropic': '#EE7733', 'equatorial': '#009988',
        'up-cove': '#EE3377', 'down-cove': '#0077BB', 'calm': 'k', 'high strat': '#AA3377', 'low strat': '#66CCEE',
        'middle third': '0.75', 'other': '0.75'}
pick_fn = Ldir['LOo'] / 'DM_outs' / '20261113_pc_candidate_days' / 'picks.csv'
t0, t1 = np.datetime64('%d-01-01' % YEAR), np.datetime64('%d-01-01' % (YEAR + 1))
ip = np.flatnonzero((T >= t0) & (T < t1 + PAD))                      # hours used for picking
q = Q[ip]


def runs(x):
    k = np.flatnonzero(np.diff(x) != 0) + 1
    return list(zip(np.r_[0, k], np.r_[k, len(x)]))


sg = np.sign(q)
for a, b in runs(sg):
    if b - a < MIN_RUN:
        sg[a:b] = 0
sg = pd.Series(sg).replace(0, np.nan).ffill().bfill().to_numpy()
HC = runs(sg)[1:-1]
hc_sign = np.array([sg[a] for a, b in HC])
hc_pk = ip[np.array([a + np.argmax(np.abs(q[a:b])) for a, b in HC])]    # peak hour, index into T
picks = pd.read_csv(pick_fn, parse_dates=['t0', 't1']).set_index('case')
hc_t0 = T[ip[[a for a, b in HC]]]
ia = np.flatnonzero((hc_t0 == np.datetime64(picks.loc['baseline', 't0'])) & (hc_sign == 1))
assert len(ia) == 1, 'baseline t0 is not a flood start of this Q'
hc_day = (np.arange(len(HC)) - ia[0]) // 4
ROWS = [('flood', 'greater'), ('flood', 'lesser'), ('ebb', 'greater'), ('ebb', 'lesser')]
PK = {}
for phase, sgn in [('flood', 1), ('ebb', -1)]:
    m = hc_sign == sgn
    k, d = hc_pk[m], hc_day[m]
    gr = np.zeros(len(k), dtype=bool)
    for dd in np.unique(d):
        i = np.flatnonzero(d == dd)
        gr[i[np.argmax(np.abs(Q[k[i]]))]] = True
    iny = (T[k] >= t0) & (T[k] < t1)
    PK[(phase, 'greater')], PK[(phase, 'lesser')] = k[gr & iny], k[~gr & iny]
print('STEP 4 peaks: ' + ', '.join('%s %s %d' % (k[1], k[0], len(v)) for k, v in PK.items()))

# classes of every hour
def recon_on(c, cons, t):
    """as recon, on times t"""
    c = pickle.loads(pickle.dumps(c))
    c['mean'] = 0.0
    return utide.reconstruct(t, c, constit=cons, verbose=False).h


CLS = {}
yr4 = (T >= t0) & (T < t1)
tr = np.arange(t0 - np.timedelta64(30, 'D'), t1 + np.timedelta64(30, 'D'), np.timedelta64(1, 'h'))
for sn, band, (c_hi, c_lo) in [('springneap', 'D2', ('spring', 'neap')), ('tropeq', 'D1', ('tropic', 'equatorial'))]:
    env = pd.Series(np.abs(hilbert(recon_on(F['Q'], BAND[band], tr))), index=tr).reindex(T)
    cl = np.full(len(T), 'middle third', dtype=object)
    e = env[yr4]
    for mo, em in e.groupby(e.index.month):                          # terciles within each month
        lo, hi = em.quantile([1 / 3, 2 / 3])
        cl[np.isin(T, em.index[em >= hi].values)] = c_hi
        cl[np.isin(T, em.index[em <= lo].values)] = c_lo
    CLS[sn] = (cl, [c_hi, c_lo, 'middle third'], '%s / %s = top / bottom third by the %s envelope of utide Q, within each month' % (c_hi, c_lo, band))
WC = np.full(len(T), 'other', dtype=object)
WC[TAU_AL > TTH] = 'up-cove'
WC[TAU_AL < -TTH] = 'down-cove'
WC[(np.abs(TAU_AL) <= TTH) & (np.abs(TAU_CR) <= TTH)] = 'calm'
CLS['wind'] = (WC, ['up-cove', 'down-cove', 'calm', 'other'],
               'Godin applied stress: up / down-cove = along > +%.2f / < -%.2f Pa, calm = |along|, |cross| <= %.2f Pa, other = cross only' % (TTH, TTH, TTH))
lo, hi = np.nanpercentile(DRHO_G[yr4], [100 / 3, 200 / 3])
SC = np.full(len(T), 'middle third', dtype=object)
SC[DRHO_G >= hi] = 'high strat'
SC[DRHO_G <= lo] = 'low strat'
CLS['strat'] = (SC, ['high strat', 'low strat', 'middle third'],
                'Godin drho at pc_lj: high / low = top / bottom third of %d hours (> %.2f / < %.2f kg m$^{-3}$)' % (YEAR, hi, lo))

# model, predictions and leftover at the peak hours
PRED_b = R['mean_b'] + UA_b                                          # (t, 30), NaN where not fitted
PRED_f = R['mean_f'] + UA_f
SLAB = (F['Q']['mean'] + R['QB']) / A                                # (t,)
PKD = {}
for rw, k in PK.items():
    PKD[rw] = {'model': (Ub[k], Uf[k]), 'A': (PRED_b[k], PRED_f[k]),
               'B': (np.where(np.isfinite(Ub[k]), SLAB[k, None], np.nan), np.tile(SLAB[k, None], (1, len(dy)))),
               'left': (Ub[k] - PRED_b[k], Uf[k] - PRED_f[k])}
print('peak-hour means [cm/s]: model | A | B   at 0-1 m, 10-11 m, %d-%d m;  then rms of leftover (fitted bins, area-weighted)' % (bl, bl + 1))
for rw, d in PKD.items():
    lb = d['left'][0][:, fit_b]
    print('  %-7s %-5s ' % (rw[1], rw[0]) + '   '.join('%+5.1f %+5.1f %+5.1f' % tuple(100 * np.nanmean(d[x][0][:, j]) for x in ['model', 'A', 'B'])
                                               for j in [0, 10, bl]) + '   leftover rms %.1f' % (100 * np.sqrt(np.nansum(w * np.nanmean(lb ** 2, 0)) / w.sum())))


def dress(axs, title):
    for r, rw in enumerate(ROWS):
        a0, a1 = axs[r]
        a0.set_ylim(EDGES[-1] - 2, 0); a0.set_ylabel('%s %s\ndepth below the surface [m]' % (rw[1].upper(), rw[0].upper()), fontweight='bold')
        a1.set_ylim(xe[-1], 0); a1.set_ylabel('distance across from the north end [km]')
        for a in (a0, a1):
            a.axvline(0, color='k', lw=0.6); a.grid(alpha=0.3)
            if not a.xaxis_inverted():
                a.invert_xaxis()                                     # + = into the cove drawn LEFT
    axs[-1, 0].set_xlabel('u [cm/s]  (+ into the cove, left)'); axs[-1, 1].set_xlabel('u [cm/s]  (+ into the cove, left)')
    axs[0, 0].set_title('Width-mean profile', fontweight='bold'); axs[0, 1].set_title('Depth average at each face', fontweight='bold')
    axs[0, 0].figure.suptitle(title, fontsize=12)


# figure 4a: model vs predictions at every peak
fig, axs = plt.subplots(4, 2, figsize=(14, 18), layout='constrained', sharex='col')
for r, rw in enumerate(ROWS):
    d = PKD[rw]
    for c, (y, kk) in enumerate([(zc, 0), (xc, 1)]):
        ax = axs[r, c]
        ax.plot(100 * d['model'][kk].T, y, '-', color='0.5', lw=0.4, alpha=0.12)
        ax.plot(100 * d['A'][kk].T, y, '-', color=C['A'], lw=0.4, alpha=0.08)
        for x, col, ls, lab in [('model', 'k', '-', 'model'), ('A', C['A'], '-', 'A: mean + 3D tide'), ('B', '0.45', '--', 'B: barotropic slab')]:
            ax.plot(100 * np.nanmean(d[x][kk], 0), y, ls, color=col, lw=2.2, label='%s, mean of %d' % (lab, len(d[x][kk])) if c == 0 else None)
    axs[r, 0].legend(fontsize=8, loc='lower left')
dress(axs, 'pc_lj, every %d flood and ebb at its peak hour: model (grey, mean black) vs utide prediction A (blue) and B (dashed)' % YEAR)
fig.savefig(out_dir / 'peaks_predicted.png', dpi=200, transparent=True)
plt.close(fig)

# figure 4b: peak leftover coloured by class, one figure per set
for sn, (cl, order, sub) in CLS.items():
    fig, axs = plt.subplots(4, 2, figsize=(14, 18), layout='constrained', sharex='col')
    for r, rw in enumerate(ROWS):
        cs = cl[PK[rw]]
        for c, (y, kk) in enumerate([(zc, 0), (xc, 1)]):
            L = PKD[rw]['left'][kk]
            for j in range(len(L)):                                  # time order, no class painted over another
                axs[r, c].plot(100 * L[j], y, '-', color=CCOL[cs[j]], lw=0.6, alpha=0.3)
        for o in order:
            axs[r, 0].plot([], [], '-', color=CCOL[o], lw=2, label='%s (n = %d)' % (o, (cs == o).sum()))
        axs[r, 0].legend(fontsize=8, loc='lower left')
    dress(axs, 'pc_lj, %d peak-hour LEFTOVER = model - (mean + A), every tide coloured by class\n%s' % (YEAR, sub))
    fig.savefig(out_dir / ('peaks_leftover_%s.png' % sn), dpi=200, transparent=True)
    plt.close(fig)

# figure 4c: rms of the peak leftover by class (all four tide rows pooled), profile and faces
fig, axs = plt.subplots(2, len(CLS), figsize=(16, 9), layout='constrained', sharey='row')
for c, (sn, (cl, order, sub)) in enumerate(CLS.items()):
    for o in order:
        Lb = np.concatenate([PKD[rw]['left'][0][cl[PK[rw]] == o] for rw in ROWS])
        Lf = np.concatenate([PKD[rw]['left'][1][cl[PK[rw]] == o] for rw in ROWS])
        axs[0, c].plot(100 * np.sqrt(np.nanmean(Lb ** 2, 0)), zc, color=CCOL[o], lw=2, label='%s (n = %d)' % (o, len(Lb)))
        axs[1, c].plot(xc, 100 * np.sqrt(np.nanmean(Lf ** 2, 0)), color=CCOL[o], lw=2)
        print('  %-10s %-12s n %3d  peak leftover rms: bins (area-wt, fitted) %.1f, faces %.1f cm/s'
              % (sn, o, len(Lb), 100 * np.sqrt(np.nansum(w * np.nanmean(Lb[:, fit_b] ** 2, 0)) / w.sum()),
                 100 * np.sqrt(np.sum(dy * np.nanmean(Lf ** 2, 0)) / dy.sum())))
    axs[0, c].set_title(sn, fontweight='bold'); axs[0, c].legend(fontsize=8); axs[0, c].invert_yaxis() if c == 0 else None
    axs[0, c].set_xlabel('rms peak leftover [cm/s]'); axs[1, c].set_xlabel('distance across from the north end [km]')
    for a in axs[:, c]:
        a.grid(alpha=0.3)
axs[0, 0].set_ylabel('depth below the surface [m]'); axs[1, 0].set_ylabel('rms peak leftover, face depth average [cm/s]')
fig.suptitle('pc_lj, %d: rms of the peak-hour leftover by class (greater/lesser floods and ebbs pooled)' % YEAR, fontweight='bold')
fig.savefig(out_dir / 'peaks_leftover_rms.png', dpi=200, transparent=True)
plt.close(fig)
print('STEP 4 figures in %s' % out_dir)
