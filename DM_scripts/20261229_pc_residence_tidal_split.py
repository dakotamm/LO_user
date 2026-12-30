"""
WHY does pc_lj residence get long?  Step 2a: what is the tidal-band LAYERED exchange that carries it
(20261229_pc_residence_exchange_terms.py: r -0.85, removes the seasonal cycle)?  wb1_t0_xn11abbur00, 2024 releases.

Split of the tidal-band transport in every (z, p) cell of pc_cp / pc_lj / pc_lp (extractions_avg q, + INTO the cove):
    q_tid = q - Godin(q)
          = A        stationary tide: utide 2024-25 fit of q_tid, 11 tides (M2 S2 N2 K2 K1 O1 P1 Q1 M4 MS4 M6), mean zeroed
          + S1       stationary daily cycle (fitted with the tides so it doesn't leak into K1/P1)
          + L        leftover = the tide NOT doing its 2-yr mean thing + wind; FFT-split into
                     L_D1 (0.8-1.2 cpd), L_D2 (1.7-2.3 cpd), L_oth (the rest; the 3 add up to L exactly)
Each part's layered (and lateral) exchange, 20261106 definitions with hourly dA; per release mean over [t0, t0 + WIN).
If A alone carries residence -> the tide's own modulation (spring/neap, tropic) sets it; if L does -> stratification / wind
change the tidal shear.

python 20261229_pc_residence_tidal_split.py [-res never_efold_all|never_efold_bot] [-win 3]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import utide
import xarray as xr
from scipy import stats

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-res', default='never_efold_all')
p.add_argument('-win', type=float, default=3.0)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
ext_dir = Ldir['LOo'] / 'extract' / args.gtx / 'tef2' / 'extractions_avg_2024.01.01_2025.12.31'
out_dir = D / '20261229_pc_residence_tidal_split'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
INFLOW_SIGN = -1
CONS = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1', 'M4', 'MS4', 'M6', 'S1']
TIDE = [c for c in CONS if c != 'S1']
KW = dict(lat=48.23, method='ols', conf_int='none', constit=CONS, nodal=True, trend=False, verbose=False)
BANDS = {'L_D1': (0.8, 1.2), 'L_D2': (1.7, 2.3)}      # cpd
PARTS = ['tid', 'A', 'S1', 'L', 'L_D1', 'L_D2', 'L_oth']

# ------------------------------------------------------------------ BLOCK 1: residence per release
R = pd.read_csv(D / '20261217_pc_lj_retention_vs_tef' / ('pc_lj_retention_vs_tef_%s_2024.csv' % args.gtx),
                parse_dates=['t0'])
R = R.dropna(subset=[args.res]).sort_values('t0').reset_index(drop=True)
R['month'] = R.t0.dt.month
R['window'] = np.where(R.month.isin([8, 9, 10]), 'Aug-Oct', 'other')
y = np.log(R[args.res].to_numpy())


def lay_lat(q, dA):
    """layered and lateral exchange transport of a (t, z, p) transport field (20261106 definitions)"""
    Qcol, Acol = q.sum(1), dA.sum(1)
    lay = 0.5 * np.abs(q - (Qcol / Acol)[:, None, :] * dA).sum((1, 2))
    lat = 0.5 * np.abs(Qcol - (Qcol.sum(1) / Acol.sum(1))[:, None] * Acol).sum(1)
    return lay, lat


def band(x, f0, f1):
    """ideal FFT band-pass along axis 0 of hourly x (no NaN), f in cpd"""
    F = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], d=1 / 24)
    F[(f < f0) | (f > f1)] = 0
    return np.fft.irfft(F, n=x.shape[0], axis=0)


# ------------------------------------------------------------------ BLOCK 2: per-cell fits, parts, hourly exchange (cached)
cache_fn = out_dir / 'hourly_parts.npz'
if cache_fn.exists():
    Z = np.load(cache_fn)
    TH = pd.DatetimeIndex(Z['T'])
    HT = {sn: pd.DataFrame({k[len(sn) + 1:]: Z[k] for k in Z.files if k.startswith(sn)}, index=TH) for sn in SECTS}
    print('loaded', cache_fn)
else:
    HT, out = {}, {}
    for sn in SECTS:
        X = xr.open_dataset(ext_dir / ('%s.nc' % sn))
        TH = pd.DatetimeIndex(X.time.values)
        q = INFLOW_SIGN * X.q.to_numpy()
        dA = X.DZ.to_numpy() * X.dd.to_numpy()[None, None, :]
        X.close()
        q_tid = q - zfun.lowpass(q, f='godin')
        ok = np.isfinite(q_tid).all((1, 2))
        NT, NZ, NP = q.shape
        A = np.full(q.shape, np.nan)
        S1 = np.full(q.shape, np.nan)
        tt = TH.values
        for iz in range(NZ):
            for ip in range(NP):
                c = utide.solve(tt[ok], q_tid[ok, iz, ip], **KW)
                c['mean'] = 0.0
                A[:, iz, ip] = utide.reconstruct(tt, c, constit=TIDE, verbose=False).h
                S1[:, iz, ip] = utide.reconstruct(tt, c, constit=['S1'], verbose=False).h
            print('  %s z %d/%d' % (sn, iz + 1, NZ), end='\r', flush=True)
        L = q_tid - A - S1
        Lf = np.where(ok[:, None, None], L, 0.0)
        P = {'tid': q_tid, 'A': A, 'S1': S1, 'L': L}
        for k, (f0, f1) in BANDS.items():
            P[k] = np.where(ok[:, None, None], band(Lf, f0, f1), np.nan)
        P['L_oth'] = L - P['L_D1'] - P['L_D2']
        o = {}
        for k in PARTS:
            o[k + '_lay'], o[k + '_lat'] = lay_lat(P[k], dA)
            o[k + '_var'] = np.nansum(P[k] ** 2 / dA, (1, 2)) / dA.sum((1, 2))      # area-weighted u^2
        HT[sn] = pd.DataFrame(o, index=TH)
        print('\n  %s done: rms u tid %.1f, A %.1f, S1 %.1f, L %.1f (D1 %.1f, D2 %.1f, oth %.1f) cm/s'
              % (sn, *[100 * np.sqrt(np.nanmean(o[k + '_var'])) for k in PARTS]), flush=True)
    np.savez(cache_fn, T=TH.values, **{'%s_%s' % (sn, c): HT[sn][c].to_numpy() for sn in SECTS for c in HT[sn].columns})
    print('saved', cache_fn)

# ------------------------------------------------------------------ BLOCK 3: window means + statistics (as step 1)
COLS = [k + '_lay' for k in PARTS] + [k + '_lat' for k in PARTS] + [k + '_var' for k in PARTS]
for sn in SECTS:
    H = HT[sn]
    W = np.array([H.loc[(H.index >= t0) & (H.index < t0 + pd.Timedelta(days=args.win)), COLS].mean().to_numpy() for t0 in R.t0])
    for j, c in enumerate(COLS):
        R['%s_%s' % (sn, c)] = W[:, j]
doy = R.t0.dt.dayofyear.to_numpy() + R.t0.dt.hour.to_numpy() / 24
ph = 2 * np.pi * doy / 366
HARM = np.c_[np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]


def r1(e):
    return np.corrcoef(e[:-1], e[1:])[0, 1]


def harm_test(e):
    e = e - e.mean()
    Xh = np.c_[np.ones(len(e)), HARM]
    res = e - Xh @ np.linalg.lstsq(Xh, e, rcond=None)[0]
    r2 = 1 - np.sum(res ** 2) / np.sum(e ** 2)
    a = max(r1(res), 0)
    ne = len(e) * (1 - a) / (1 + a)
    return r2, stats.f.sf((r2 / 4) / ((1 - r2) / max(ne - 5, 1)), 4, max(ne - 5, 1))


h0 = harm_test(y)
print('raw log-res harmonic R2 %.2f; Aug-Oct %+.0f%%' % (h0[0], 100 * (np.exp((y - y.mean())[R.window == 'Aug-Oct'].mean()) - 1)))
rows = []
for sn in SECTS:
    for k in [p + '_lay' for p in PARTS] + [p + '_lat' for p in PARTS]:
        x = np.log(R['%s_%s' % (sn, k)].to_numpy())
        r = np.corrcoef(x, y)[0, 1]
        a = r1(x) * r1(y)
        ne = len(y) * (1 - a) / (1 + a)
        b = np.polyfit(x, y, 1)
        e = y - np.polyval(b, x)
        rows.append({'sect': sn, 'term': k, 'r': r, 'p': 2 * stats.t.sf(abs(r * np.sqrt((ne - 2) / (1 - r ** 2))), ne - 2),
                     'slope': b[0], 'harm_R2_left': harm_test(e)[0], 'left_Aug-Oct': 100 * (np.exp(e[R.window == 'Aug-Oct'].mean()) - 1),
                     'seas_R2_term': harm_test(x)[0]})
ST = pd.DataFrame(rows)
MPARTS = ['A', 'S1', 'L_D1', 'L_D2', 'L_oth']
MT = []
for sn in SECTS:
    Xm = np.column_stack([np.log(R['%s_%s_lay' % (sn, k)]) for k in MPARTS])
    Xm1 = np.c_[np.ones(len(y)), (Xm - Xm.mean(0)) / Xm.std(0)]
    b = np.linalg.lstsq(Xm1, y, rcond=None)[0]
    e = y - Xm1 @ b
    MT.append({'sect': sn, **{'b_' + k: v / y.std() for k, v in zip(MPARTS, b[1:])},
               'R2': 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), 'harm_R2_left': harm_test(e)[0]})
MT = pd.DataFrame(MT)
ST.to_csv(out_dir / ('single_parts_%s.csv' % tag), index=False, float_format='%.4g')
MT.to_csv(out_dir / ('multi_parts_%s.csv' % tag), index=False, float_format='%.4g')
R.to_csv(out_dir / ('releases_%s.csv' % tag), index=False, float_format='%.5g')
with pd.option_context('display.width', 250):
    print(ST[ST.term.str.endswith('_lay')].to_string(index=False, float_format='%.3g'))
    print(MT.to_string(index=False, float_format='%.3g'))

# ------------------------------------------------------------------ BLOCK 4: figure
LAB = {'tid': 'tidal band (all)', 'A': 'stationary tide A', 'S1': 'stationary S1', 'L': 'leftover L',
       'L_D1': 'L, D1 band', 'L_D2': 'L, D2 band', 'L_oth': 'L, other'}
PCOL = {'A': '#0072B2', 'S1': '#E69F00', 'L_D1': '#CC79A7', 'L_D2': '#009E73', 'L_oth': '#999999'}
SCOL = {'pc_cp': '#009E73', 'pc_lj': '#CC79A7', 'pc_lp': '#E69F00'}
fig = plt.figure(figsize=(16, 13))
gs = fig.add_gridspec(3, 5, height_ratios=[1.1, 1, 1], hspace=.5, wspace=.3)
for j, (col, lab) in enumerate([('r', 'r, log residence vs log layered exchange of each part'),
                                 ('harm_R2_left', 'seasonal harmonic R$^2$ left in residence (raw %.2f, dashed)' % h0[0])]):
    ax = fig.add_subplot(gs[0, [slice(0, 2), slice(2, 5)][j]])
    for i, sn in enumerate(SECTS):
        v = ST[ST.sect == sn].set_index('term').loc[[k + '_lay' for k in PARTS], col]
        ax.bar(np.arange(len(PARTS)) + (i - 1) * .27, v, .27, color=SCOL[sn], label=sn)
    if col == 'harm_R2_left':
        ax.axhline(h0[0], color='k', ls='--', lw=1)
    ax.axhline(0, color='k', lw=.6)
    ax.set_xticks(np.arange(len(PARTS)), [LAB[k] for k in PARTS], rotation=30, ha='right', fontsize=8)
    ax.set_title(lab, loc='left', fontsize=10)
    ax.grid(alpha=.3, axis='y')
    ax.legend(fontsize=8, frameon=False)
for n, k in enumerate(MPARTS):
    ax = fig.add_subplot(gs[1, n])
    x = R['pc_lj_%s_lay' % k]
    sc = ax.scatter(x, R[args.res], c=R.month, cmap='twilight', vmin=.5, vmax=12.5, s=12, edgecolor='k', lw=.2)
    s = ST[(ST.sect == 'pc_lj') & (ST.term == k + '_lay')].iloc[0]
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, np.exp(np.polyval(np.polyfit(np.log(x), y, 1), np.log(xx))), 'k', lw=1.2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('pc_lj layered, %s [m$^3$ s$^{-1}$]' % LAB[k], fontsize=8)
    if n == 0:
        ax.set_ylabel('%s [d]' % args.res)
    ax.set_title('r %+.2f, slope %.2f\nleft harm R$^2$ %.2f' % (s.r, s.slope, s.harm_R2_left), fontsize=9, loc='left')
    ax.grid(alpha=.3, which='both')
fig.colorbar(sc, ax=ax, pad=.02).set_label('month')
ax = fig.add_subplot(gs[2, :])
ax.plot(R.t0, R[args.res] / R[args.res].median(), 'k.-', lw=.8, ms=3, label='residence / median (inverted axis)')
for k in MPARTS:
    x = R['pc_lj_%s_lay' % k]
    ax.plot(R.t0, x / x.median(), c=PCOL[k], lw=1.4, label='pc_lj layered %s / median' % LAB[k])
ax.axvspan(pd.Timestamp(2024, 8, 1), pd.Timestamp(2024, 11, 1), color='0.92', zorder=0)
ax.set_yscale('log')
ax.invert_yaxis()
ax.set_ylabel('relative to median (log; down = less exchange / LONGER residence)', fontsize=8)
ax.legend(fontsize=8, ncol=3, frameon=False, loc='lower left')
ax.grid(alpha=.3, which='both')
ax.set_title('per release (3-d window); residence plotted on an inverted axis so it should overlay the exchange that carries it; shaded Aug-Oct',
             loc='left', fontsize=10)
fig.suptitle('What part of the tidal-band layered exchange carries pc_lj residence? %s, %s, %g d window (n %d)'
             % (args.gtx, args.res, args.win, len(R)), y=.93)
fig.savefig(out_dir / ('tidal_split_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)

# ------------------------------------------------------------------ BLOCK 5: tidal-band layered = stationary tide x gain
# log(tid_lay) = log(A_lay) + log(gain), gain = tid_lay / A_lay: exact, so the two can be weighed against each other
GR = []
fig, axs = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
for i, sn in enumerate(SECTS):
    a = np.log(R['%s_A_lay' % sn])
    g = np.log(R['%s_tid_lay' % sn]) - a
    R['%s_gain' % sn] = np.exp(g)
    Xm1 = np.c_[np.ones(len(y)), (a - a.mean()) / a.std(), (g - g.mean()) / g.std()]
    b = np.linalg.lstsq(Xm1, y, rcond=None)[0]
    e = y - Xm1 @ b
    GR.append({'sect': sn, 'r_A': np.corrcoef(a, y)[0, 1], 'r_gain': np.corrcoef(g, y)[0, 1], 'r_A_gain': np.corrcoef(a, g)[0, 1],
               'b_A': b[1] / y.std(), 'b_gain': b[2] / y.std(), 'R2': 1 - e.var() / y.var(), 'harm_R2_left': harm_test(e)[0]})
    M = R.groupby(R.month)[['%s_A_lay' % sn, '%s_gain' % sn, '%s_tid_lay' % sn, args.res]].median()
    ax = axs[0, i]
    for c, lab, col in [('%s_A_lay' % sn, 'stationary-tide layered A', PCOL['A']), ('%s_gain' % sn, 'gain = tidal-band / A', PCOL['L_D1']),
                        ('%s_tid_lay' % sn, 'tidal-band layered', 'k')]:
        ax.plot(M.index, M[c] / M[c].mean(), 'o-', c=col, lw=2, label=lab)
    ax.plot(M.index, M[args.res].mean() / M[args.res], 's--', c='#D55E00', lw=1.5, label='1 / residence')
    ax.axhline(1, c='k', lw=.6)
    ax.set_xticks(range(1, 13), [pd.Timestamp(2024, m, 1).strftime('%b')[0] for m in range(1, 13)])
    ax.set_title('%s: monthly medians / their mean' % sn, loc='left', fontsize=10)
    ax.grid(alpha=.3)
    if i == 0:
        ax.legend(fontsize=8, frameon=False)
    ax = axs[1, i]
    sc = ax.scatter(R['%s_A_lay' % sn], R['%s_gain' % sn], c=R[args.res], cmap='viridis', norm=matplotlib.colors.LogNorm(.6, 4),
                    s=18, edgecolor='k', lw=.2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('stationary-tide layered exchange A [m$^3$ s$^{-1}$]')
    ax.set_ylabel('gain')
    ax.set_title('r(A, gain) %+.2f; std coef A %+.2f, gain %+.2f, R$^2$ %.2f' % tuple(GR[-1][k] for k in ['r_A_gain', 'b_A', 'b_gain', 'R2']),
                 loc='left', fontsize=9)
    ax.grid(alpha=.3, which='both')
fig.colorbar(sc, ax=axs[1, :], shrink=.8).set_label('%s [d]' % args.res)
fig.suptitle('tidal-band layered exchange = stationary tide x gain; %s, %s, %g d window' % (args.gtx, args.res, args.win))
fig.savefig(out_dir / ('gain_split_%s.png' % tag), dpi=150, transparent=True)
plt.close(fig)
GR = pd.DataFrame(GR)
GR.to_csv(out_dir / ('gain_split_%s.csv' % tag), index=False, float_format='%.4g')
print(GR.to_string(index=False, float_format='%.3g'))
