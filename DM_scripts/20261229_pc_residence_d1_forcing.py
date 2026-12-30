"""
WHY does pc_lj residence get long?  Step 4a: is the internal diurnal tide (step 3) TIDE-forced or WIND (S1, sea breeze)-forced?
A 72 h fit can't split K1 / S1 (1 cycle per YEAR apart), so instead regress the hourly internal-D1 index on the two forcings
over the 2-yr record; the tidal D1 carrier slides a full cycle per ~29.5 d against the solar day, so they separate across months.

Per section pc_cp / pc_lj / pc_lp, hourly (width-mean sigma-level u from 20261229_pc_residence_internal_tide/profiles.npz):
    y      = D1 band (0.8-1.2 cpd, FFT) of du = u(upper third) - u(lower third), thickness-weighted, + into the cove
    F_T    = astronomical depth-mean D1: utide 2024-25 fit of the depth-mean u (11 tides + S1), reconstructed from K1 O1 P1 Q1
    F_al, F_cr = D1 band of the cove model stress tau_al (+ up-cove), tau_cr ([[use-model-wind-stress]], tau_cove.npz)
    n      = z-scored log own-section xsec N2 (daily, linearly interpolated to hours)
    model  y = sum_f [ a F + b H(F) + c n F + d n H(F) ]     H = Hilbert quadrature, f in {T, al, cr}
           tide part y_T = T terms, wind part y_W = al + cr terms
Per release: rms of y, y_T, y_W over [t0, t0 + WIN); r with log residence; mediation N2 -> residence given rms y_T / y_W.

python 20261229_pc_residence_d1_forcing.py [-res never_efold_all] [-win 3]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import utide
from scipy import signal, stats

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-res', default='never_efold_all')
p.add_argument('-win', type=float, default=3.0)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_residence_d1_forcing'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
CONS = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1', 'M4', 'MS4', 'M6', 'S1']
D1C = ['K1', 'O1', 'P1', 'Q1']
KW = dict(lat=48.23, method='ols', conf_int='none', constit=CONS, nodal=True, trend=False, verbose=False)


def band(x, f0=0.8, f1=1.2):
    """ideal FFT band-pass of an hourly series, NaN-safe (NaN -> 0 for the transform, restored after)"""
    ok = np.isfinite(x)
    F = np.fft.rfft(np.where(ok, x, 0.0))
    f = np.fft.rfftfreq(len(x), d=1 / 24)
    F[(f < f0) | (f > f1)] = 0
    return np.where(ok, np.fft.irfft(F, n=len(x)), np.nan)


def quad(x):
    ok = np.isfinite(x)
    return np.where(ok, np.imag(signal.hilbert(np.where(ok, x, 0.0))), np.nan)


# ------------------------------------------------------------------ BLOCK 1: hourly target y and forcings
Z = np.load(D / '20261229_pc_residence_internal_tide' / 'profiles.npz')
TH = pd.DatetimeIndex(Z['T'])                                   # extractions_avg hour means, on the half hour
TAU = np.load(D / '20261104_pc_forcing_states' / 'tau_cove.npz')
tau = pd.DataFrame({'al': TAU['tau'], 'cr': TAU['tau_cr']}, index=pd.DatetimeIndex(TAU['t']))
tau = tau.reindex(tau.index.union(TH)).interpolate('time').reindex(TH)      # snapshots -> half-hour times
F_al, F_cr = band(tau.al.to_numpy()), band(tau.cr.to_numpy())
N2D = pd.read_csv(D / '20261228_pc_N2_sections_ts' / 'N2_sections_daily.csv', header=[0, 1], index_col=0, parse_dates=True)
HR = {}
for sn in SECTS:
    u, dz = Z['%s_u' % sn], Z['%s_dz' % sn]
    NZ = u.shape[1]
    k3 = NZ // 3                                                # sigma 0 = bottom
    up = (u[:, -k3:] * dz[:, -k3:]).sum(1) / dz[:, -k3:].sum(1)
    lo = (u[:, :k3] * dz[:, :k3]).sum(1) / dz[:, :k3].sum(1)
    ubar = (u * dz).sum(1) / dz.sum(1)
    ok = np.isfinite(ubar)
    c = utide.solve(TH.values[ok], ubar[ok], **KW)
    c['mean'] = 0.0
    F_T = utide.reconstruct(TH.values, c, constit=D1C, verbose=False).h
    ln = np.log(N2D[(sn, 'xsec')])
    ln = ln.reindex(ln.index.union(TH)).interpolate('time').reindex(TH).to_numpy()
    n = (ln - np.nanmean(ln)) / np.nanstd(ln)
    HR[sn] = pd.DataFrame({'y': band(up - lo), 'F_T': F_T, 'F_al': F_al, 'F_cr': F_cr, 'n': n}, index=TH)
    print('%s: rms y %.1f cm/s, F_T %.2f cm/s; corr(F_T, F_al) %+.2f, (F_T, F_cr) %+.2f' % (
        sn, 100 * np.nanstd(HR[sn].y), 100 * np.nanstd(F_T), HR[sn][['F_T', 'F_al']].corr().iloc[0, 1],
        HR[sn][['F_T', 'F_cr']].corr().iloc[0, 1]), flush=True)

# ------------------------------------------------------------------ BLOCK 2: regression, tide vs wind parts
FOR = {'T': ['F_T'], 'W': ['F_al', 'F_cr']}
FIT, PART = [], {}
for sn in SECTS:
    H = HR[sn]
    cols, grp = {}, {}
    for g, fs in FOR.items():
        for f in fs:
            x, hx = H[f].to_numpy(), quad(H[f].to_numpy())
            for nm, v in [(f, x), (f + '_q', hx), (f + '_n', H.n.to_numpy() * x), (f + '_qn', H.n.to_numpy() * hx)]:
                cols[nm], grp[nm] = v, g
    X = pd.DataFrame(cols, index=H.index)
    ok = np.isfinite(X).all(1) & np.isfinite(H.y)
    ok &= (H.index > H.index[0] + pd.Timedelta(days=3)) & (H.index < H.index[-1] - pd.Timedelta(days=3))   # FFT / Hilbert edges
    Xm, yv = X[ok].to_numpy(), H.y[ok].to_numpy()
    b = np.linalg.lstsq(np.c_[np.ones(len(yv)), Xm], yv, rcond=None)[0]
    pred = {g: pd.Series(np.nan, index=H.index) for g in FOR}
    for g in FOR:
        j = [k for k, c in enumerate(X.columns) if grp[c] == g]
        pred[g][ok] = Xm[:, j] @ b[1 + np.array(j)]
    yhat = pred['T'][ok] + pred['W'][ok] + b[0]
    r2 = lambda yh: 1 - np.var(yv - yh) / np.var(yv)
    alone = {}
    for g in FOR:                                                     # each forcing fitted on its own
        j = [k for k, c in enumerate(X.columns) if grp[c] == g]
        bb = np.linalg.lstsq(np.c_[np.ones(len(yv)), Xm[:, j]], yv, rcond=None)[0]
        alone[g] = r2(np.c_[np.ones(len(yv)), Xm[:, j]] @ bb)
    # N2 gain of each forcing: rms of its part at n = +1 vs n = -1 (same forcing series)
    gainN = {}
    for g in FOR:
        j = [k for k, c in enumerate(X.columns) if grp[c] == g]
        base = [k for k in j if not X.columns[k].endswith('n')]
        nn = [k for k in j if X.columns[k].endswith('n')]
        Xb = Xm[:, base]
        Xn = Xm[:, nn] / np.where(H.n[ok].to_numpy() == 0, np.nan, H.n[ok].to_numpy())[:, None]
        hi = np.nanstd(Xb @ b[1 + np.array(base)] + Xn @ b[1 + np.array(nn)])
        lo = np.nanstd(Xb @ b[1 + np.array(base)] - Xn @ b[1 + np.array(nn)])
        gainN[g] = hi / lo
    FIT.append({'sect': sn, 'R2_full': r2(yhat), 'R2_tide_alone': alone['T'], 'R2_wind_alone': alone['W'],
                'rms_y': np.std(yv) * 100, 'rms_tide_part': np.nanstd(pred['T'][ok]) * 100, 'rms_wind_part': np.nanstd(pred['W'][ok]) * 100,
                'N2gain_tide_hi_over_lo': gainN['T'], 'N2gain_wind_hi_over_lo': gainN['W']})
    PART[sn] = pd.DataFrame({'y': H.y, 'yT': pred['T'], 'yW': pred['W'], 'resid': H.y - pred['T'] - pred['W'] - b[0]})
FIT = pd.DataFrame(FIT)
FIT.to_csv(out_dir / 'regression.csv', index=False, float_format='%.4g')
print(FIT.to_string(index=False, float_format='%.3g'))

# ------------------------------------------------------------------ BLOCK 3: per release, vs residence
R = pd.read_csv(D / '20261229_pc_residence_internal_tide' / ('releases_%s.csv' % tag), parse_dates=['t0']).sort_values('t0').reset_index(drop=True)
yres = np.log(R[args.res].to_numpy())


def r1(e):
    return np.corrcoef(e[:-1], e[1:])[0, 1]


def resid(a, c):
    C = np.c_[np.ones(len(a)), c]
    return a - C @ np.linalg.lstsq(C, a, rcond=None)[0]


def rp(a, b):
    r = np.corrcoef(a, b)[0, 1]
    k = max(r1(a) * r1(b), 0)
    ne = len(a) * (1 - k) / (1 + k)
    return r, 2 * stats.t.sf(abs(r) * np.sqrt((ne - 2) / (1 - r ** 2)), ne - 2)


rows = []
for sn in SECTS:
    P = PART[sn]
    for k in ['y', 'yT', 'yW', 'resid']:
        R['%s_rms_%s' % (sn, k)] = [P.loc[(P.index >= t0) & (P.index < t0 + pd.Timedelta(days=args.win)), k].std() for t0 in R.t0]
    lN = np.log(R['%s_N2w' % sn].to_numpy())
    row = {'sect': sn}
    for k in ['y', 'yT', 'yW', 'resid']:
        x = np.log(R['%s_rms_%s' % (sn, k)].to_numpy())
        row['r_res_' + k], row['p_res_' + k] = rp(x, yres)
        row['r_N2_' + k] = rp(x, lN)[0]
        row['r_res_N2_given_' + k] = rp(resid(lN, x), resid(yres, x))[0]
    xT, xW = np.log(R['%s_rms_yT' % sn]), np.log(R['%s_rms_yW' % sn])
    row['r_res_yT_given_yW'] = rp(resid(xT, xW), resid(yres, xW))[0]
    row['r_res_yW_given_yT'] = rp(resid(xW, xT), resid(yres, xT))[0]
    row['share_T_median'] = np.median(R['%s_rms_yT' % sn] ** 2 / (R['%s_rms_yT' % sn] ** 2 + R['%s_rms_yW' % sn] ** 2))
    rows.append(row)
ST = pd.DataFrame(rows)
ST.to_csv(out_dir / ('release_r_%s.csv' % tag), index=False, float_format='%.4g')
R.to_csv(out_dir / ('releases_%s.csv' % tag), index=False, float_format='%.5g')
with pd.option_context('display.width', 250):
    print(ST.set_index('sect').T.to_string(float_format='{:.3g}'.format))

# ------------------------------------------------------------------ BLOCK 4: figure
SCOL = {'pc_cp': '#009E73', 'pc_lj': '#CC79A7', 'pc_lp': '#E69F00'}
PCOL = {'y': 'k', 'yT': '#0072B2', 'yW': '#E69F00', 'resid': '#999999'}
PLAB = {'y': 'internal D1 (all)', 'yT': 'tide-forced part', 'yW': 'wind-forced part', 'resid': 'unexplained'}
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=.4, wspace=.3)
ax = fig.add_subplot(gs[0, 0])
for i, sn in enumerate(SECTS):
    f = FIT.set_index('sect').loc[sn]
    ax.bar(np.arange(3) + (i - 1) * .27, [f.R2_full, f.R2_tide_alone, f.R2_wind_alone], .27, color=SCOL[sn], label=sn)
ax.set_xticks(range(3), ['tide + wind', 'tide alone', 'wind alone'])
ax.set_ylabel('R$^2$, hourly internal-D1 index')
ax.set_title('hourly regression (2024-25)\nN2 +1 sd vs -1 sd gain: tide x%.2f, wind x%.2f (pc_lj)'
             % tuple(FIT.set_index('sect').loc['pc_lj', ['N2gain_tide_hi_over_lo', 'N2gain_wind_hi_over_lo']]), loc='left', fontsize=9)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=.3, axis='y')
ax = fig.add_subplot(gs[0, 1:])
for k in ['y', 'yT', 'yW']:
    ax.plot(R.t0, R['pc_lj_rms_%s' % k] * 100, c=PCOL[k], lw=1.4, label=PLAB[k])
ax2 = ax.twinx()
ax2.plot(R.t0, R[args.res], 'r.', ms=3, alpha=.6)
ax2.set_yscale('log')
ax2.invert_yaxis()
ax2.set_ylabel('%s [d] (red, inverted)' % args.res, color='r')
ax.axvspan(pd.Timestamp(2024, 8, 1), pd.Timestamp(2024, 11, 1), color='0.92', zorder=0)
ax.set_ylabel('pc_lj rms over the release window [cm s$^{-1}$]')
ax.legend(fontsize=8, frameon=False, loc='upper left', ncol=3)
ax.grid(alpha=.3)
ax.set_title('per release: internal D1 and its tide / wind parts at pc_lj; shaded Aug-Oct', loc='left', fontsize=10)
for j, k in enumerate(['yT', 'yW']):
    ax = fig.add_subplot(gs[1, j])
    sc = ax.scatter(R['pc_lj_rms_%s' % k] * 100, R[args.res], c=R.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=14, edgecolor='k', lw=.2)
    s = ST.set_index('sect').loc['pc_lj']
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('pc_lj %s, rms [cm s$^{-1}$]' % PLAB[k])
    ax.set_ylabel('%s [d]' % args.res)
    ax.set_title('r %+.2f; given the other part %+.2f' % (s['r_res_' + k], s['r_res_yT_given_yW' if k == 'yT' else 'r_res_yW_given_yT']),
                 loc='left', fontsize=9)
    ax.grid(alpha=.3, which='both')
fig.colorbar(sc, ax=ax, pad=.02).set_label('month')
ax = fig.add_subplot(gs[1, 2])
KK = ['y', 'yT', 'yW', 'resid']
for i, sn in enumerate(SECTS):
    s = ST.set_index('sect').loc[sn]
    ax.bar(np.arange(4) + (i - 1) * .27, [s['r_res_N2_given_' + k] for k in KK], .27, color=SCOL[sn], label=sn)
ax.axhline(ST.set_index('sect').loc['pc_lj', 'r_res_N2_given_y'] * 0 + np.mean([rp(np.log(R['%s_N2w' % sn]), yres)[0] for sn in SECTS]),
           c='k', ls='--', lw=1, label='residence ~ N2, raw')
ax.axhline(0, c='k', lw=.6)
ax.set_xticks(range(4), ['given ' + PLAB[k] for k in KK], rotation=20, ha='right', fontsize=8)
ax.set_ylabel('partial r, log residence ~ log N2')
ax.set_title('what is left of N2 -> residence once each part is held fixed', loc='left', fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax.grid(alpha=.3, axis='y')
fig.suptitle('Step 4a: is the internal diurnal tide tide-forced or wind (S1)-forced? %s, %g-d windows' % (args.res, args.win), y=.96)
fig.savefig(out_dir / ('d1_forcing_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
