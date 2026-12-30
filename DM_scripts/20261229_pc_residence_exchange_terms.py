"""
WHY does pc_lj residence get long?  Step 1: WHICH exchange term carries it?  wb1_t0_xn11abbur00, 2024 (226 releases).

If residence ~ V / Q_exchange, the exchange term that sets residence should (a) track it release by release
(log-log slope near -1) and (b) once removed, leave no seasonal cycle in residence, i.e. explain BOTH the Aug-Oct
and the Feb-Apr high-residence windows.

Exchange terms per hour at pc_cp, pc_lj, pc_lp, from extractions_avg (hour-mean q = Huon, + INTO the cove; hour means,
not snapshots, see [[snapshot-aliasing-budgets]]):
    q = q_res + q_tid       q_res = Godin of q in each (z, p) cell, q_tid = q - q_res
    for each of  hr (q), res (q_res), tid (q_tid):
        lay   layered  0.5 sum_zp |q - (Qcol_p / Acol_p) dA|      each cell about its own column mean
        lat   lateral  0.5 sum_p  |Qcol_p - (Q / A) Acol_p|        column transports about the section mean
                       (the 20261106_pc_strat_counterflow definitions)
    Qc       hourly counterflow, transport against that hour's net direction
    Qin_res  residual inflow, sum of inflowing q_res cells (the 20260921 'cell' sign split = Qin_eul)
    Qtide    0.5 |Q|, barotropic tidal transport (control: spring/neap never mattered)
Per release: mean of each term over [t0, t0 + WIN).

python 20261229_pc_residence_exchange_terms.py [-res never_efold_all|never_efold_bot] [-win 3]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-res', default='never_efold_all', help='residence column of the 20261217 csv')
p.add_argument('-win', type=float, default=3.0, help='window after release [d]')
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
ext_dir = Ldir['LOo'] / 'extract' / args.gtx / 'tef2' / 'extractions_avg_2024.01.01_2025.12.31'
out_dir = D / '20261229_pc_residence_exchange_terms'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
INFLOW_SIGN = -1                      # extractions q + = east = out of the cove at all three (20260916_exchange_fun)

# ------------------------------------------------------------------ BLOCK 1: residence per release
R = pd.read_csv(D / '20261217_pc_lj_retention_vs_tef' / ('pc_lj_retention_vs_tef_%s_2024.csv' % args.gtx),
                parse_dates=['t0'])
R = R.dropna(subset=[args.res]).sort_values('t0').reset_index(drop=True)
R['month'] = R.t0.dt.month
R['window'] = np.select([R.month.isin([8, 9, 10]), R.month.isin([2, 3, 4])], ['Aug-Oct', 'Feb-Apr'], 'other')
y = np.log(R[args.res].to_numpy())
print('%s: n %d, median %.2f d' % (args.res, len(R), np.exp(np.median(y))))

# ------------------------------------------------------------------ BLOCK 2: hourly exchange terms per section (cached)
TERMS = ['hr_lay', 'hr_lat', 'res_lay', 'res_lat', 'tid_lay', 'tid_lat', 'Qc', 'Qin_res', 'Qtide']


def lay_lat(q, dA):
    """layered and lateral exchange transport of a (t, z, p) transport field"""
    Qcol, Acol = q.sum(1), dA.sum(1)
    lay = 0.5 * np.abs(q - (Qcol / Acol)[:, None, :] * dA).sum((1, 2))
    lat = 0.5 * np.abs(Qcol - (Qcol.sum(1) / Acol.sum(1))[:, None] * Acol).sum(1)
    return lay, lat


cache_fn = out_dir / 'hourly_terms.npz'
if cache_fn.exists():
    Z = np.load(cache_fn)
    TH = pd.DatetimeIndex(Z['T'])
    HT = {sn: pd.DataFrame({k: Z['%s_%s' % (sn, k)] for k in TERMS}, index=TH) for sn in SECTS}
    print('loaded', cache_fn)
else:
    HT = {}
    for sn in SECTS:
        X = xr.open_dataset(ext_dir / ('%s.nc' % sn))
        TH = pd.DatetimeIndex(X.time.values)
        q = INFLOW_SIGN * X.q.to_numpy()
        dA = X.DZ.to_numpy() * X.dd.to_numpy()[None, None, :]
        X.close()
        q_res = zfun.lowpass(q, f='godin')
        dA_res = zfun.lowpass(dA, f='godin')
        Q = q.sum((1, 2))
        o = {}
        o['hr_lay'], o['hr_lat'] = lay_lat(q, dA)
        o['res_lay'], o['res_lat'] = lay_lat(q_res, dA_res)
        o['tid_lay'], o['tid_lat'] = lay_lat(q - q_res, dA)
        s = np.sign(Q)[:, None, None]
        o['Qc'] = -np.where(q * s < 0, q * s, 0).sum((1, 2))
        o['Qin_res'] = np.where(q_res > 0, q_res, 0).sum((1, 2))
        o['Qtide'] = 0.5 * np.abs(Q)
        HT[sn] = pd.DataFrame(o, index=TH)
        print('  %s done' % sn, flush=True)
    np.savez(cache_fn, T=TH.values, **{'%s_%s' % (sn, k): HT[sn][k].to_numpy() for sn in SECTS for k in TERMS})
    print('saved', cache_fn)

# ------------------------------------------------------------------ BLOCK 3: window means + statistics
for sn in SECTS:
    for k in TERMS:
        R['%s_%s' % (sn, k)] = [HT[sn].loc[(HT[sn].index >= t0) & (HT[sn].index < t0 + pd.Timedelta(days=args.win)), k].mean()
                                for t0 in R.t0]
if args.win == 3:
    print('check pc_lj Qin_res vs csv Qin_eul: r %.3f, max |diff| %.1f m3/s'
          % (np.corrcoef(R.pc_lj_Qin_res, R.Qin_eul)[0, 1], np.abs(R.pc_lj_Qin_res - R.Qin_eul).max()))

doy = R.t0.dt.dayofyear.to_numpy() + R.t0.dt.hour.to_numpy() / 24
ph = 2 * np.pi * doy / 366
HARM = np.c_[np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]


def r1(e):
    return np.corrcoef(e[:-1], e[1:])[0, 1]


def harm_test(e):
    """annual + semiannual harmonic R2 of e and F-test p with n_eff from the residual lag-1 autocorrelation"""
    e = e - e.mean()
    Xh = np.c_[np.ones(len(e)), HARM]
    b = np.linalg.lstsq(Xh, e, rcond=None)[0]
    res = e - Xh @ b
    r2 = 1 - np.sum(res ** 2) / np.sum(e ** 2)
    a = max(r1(res), 0)
    ne = len(e) * (1 - a) / (1 + a)
    F = (r2 / 4) / ((1 - r2) / max(ne - 5, 1))
    return r2, stats.f.sf(F, 4, max(ne - 5, 1))


h0 = harm_test(y)
w0 = {w: 100 * (np.exp((y - y.mean())[R.window == w].mean()) - 1) for w in ['Aug-Oct', 'Feb-Apr']}
print('raw log-res: harmonic R2 %.2f (p %.3g); window offset Aug-Oct %+.0f%%, Feb-Apr %+.0f%%' % (*h0, *w0.values()))
rows = []
for sn in SECTS:
    for k in TERMS:
        x = np.log(R['%s_%s' % (sn, k)].to_numpy())
        r = np.corrcoef(x, y)[0, 1]
        a = r1(x) * r1(y)
        ne = len(y) * (1 - a) / (1 + a)
        t = r * np.sqrt((ne - 2) / (1 - r ** 2))
        b = np.polyfit(x, y, 1)
        e = y - np.polyval(b, x)
        hr2, hp = harm_test(e)
        rows.append({'sect': sn, 'term': k, 'r': r, 'p': 2 * stats.t.sf(abs(t), ne - 2), 'n_eff': ne, 'slope': b[0],
                     'harm_R2_left': hr2, 'harm_p_left': hp,
                     **{'left_' + w: 100 * (np.exp(e[R.window == w].mean()) - 1) for w in ['Aug-Oct', 'Feb-Apr']}})
ST = pd.DataFrame(rows)

# multi-term: the four split terms together, standardized, per section
MT = []
for sn in SECTS:
    K = ['res_lay', 'res_lat', 'tid_lay', 'tid_lat']
    Xm = np.column_stack([np.log(R['%s_%s' % (sn, k)]) for k in K])
    Xm = (Xm - Xm.mean(0)) / Xm.std(0)
    Xm1 = np.c_[np.ones(len(y)), Xm]
    b = np.linalg.lstsq(Xm1, y, rcond=None)[0]
    e = y - Xm1 @ b
    MT.append({'sect': sn, **{'b_' + k: v / y.std() for k, v in zip(K, b[1:])},
               'R2': 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), 'harm_R2_left': harm_test(e)[0],
               **{'left_' + w: 100 * (np.exp(e[R.window == w].mean()) - 1) for w in ['Aug-Oct', 'Feb-Apr']}})
MT = pd.DataFrame(MT)
ST.to_csv(out_dir / ('single_terms_%s.csv' % tag), index=False, float_format='%.4g')
MT.to_csv(out_dir / ('multi_terms_%s.csv' % tag), index=False, float_format='%.4g')
R.to_csv(out_dir / ('releases_%s.csv' % tag), index=False, float_format='%.5g')
with pd.option_context('display.width', 250):
    print(ST.to_string(index=False, float_format='%.3g'))
    print(MT.to_string(index=False, float_format='%.3g'))

# ------------------------------------------------------------------ BLOCK 4: figure
LAB = {'hr_lay': 'hourly layered', 'hr_lat': 'hourly lateral', 'res_lay': 'residual layered', 'res_lat': 'residual lateral',
       'tid_lay': 'tidal-band layered', 'tid_lat': 'tidal-band lateral', 'Qc': 'hourly counterflow',
       'Qin_res': 'residual Qin (cell split)', 'Qtide': 'barotropic 0.5|Q|'}
SCOL = {'pc_cp': '#009E73', 'pc_lj': '#CC79A7', 'pc_lp': '#E69F00'}
fig = plt.figure(figsize=(16, 13))
gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1, 1], hspace=.45, wspace=.3)
for j, (col, lab) in enumerate([('r', 'r, log residence vs log term'),
                                 ('harm_R2_left', 'seasonal harmonic R$^2$ left in residence\n(raw %.2f, dashed)' % h0[0])]):
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
    for i, sn in enumerate(SECTS):
        v = ST[ST.sect == sn].set_index('term').loc[TERMS, col]
        ax.bar(np.arange(len(TERMS)) + (i - 1) * .27, v, .27, color=SCOL[sn], label=sn)
    if col == 'harm_R2_left':
        ax.axhline(h0[0], color='k', ls='--', lw=1)
    ax.axhline(0, color='k', lw=.6)
    ax.set_xticks(np.arange(len(TERMS)), [LAB[k] for k in TERMS], rotation=35, ha='right', fontsize=8)
    ax.set_title(lab, loc='left', fontsize=10)
    ax.grid(alpha=.3, axis='y')
    ax.legend(fontsize=8, frameon=False)
cm = plt.get_cmap('twilight')
for n, k in enumerate(['tid_lay', 'res_lay', 'Qin_res', 'Qtide']):
    ax = fig.add_subplot(gs[1, n])
    x = R['pc_lj_' + k]
    sc = ax.scatter(x, R[args.res], c=R.month, cmap=cm, vmin=.5, vmax=12.5, s=14, edgecolor='k', lw=.2)
    s = ST[(ST.sect == 'pc_lj') & (ST.term == k)].iloc[0]
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, np.exp(np.polyval(np.polyfit(np.log(x), y, 1), np.log(xx))), 'k', lw=1.2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('pc_lj %s [m$^3$ s$^{-1}$]' % LAB[k], fontsize=9)
    if n == 0:
        ax.set_ylabel('%s [d]' % args.res)
    ax.set_title('r %+.2f, slope %.2f\nleft: harm R$^2$ %.2f, Aug-Oct %+.0f%%'
                 % (s.r, s.slope, s.harm_R2_left, s['left_Aug-Oct']), fontsize=9, loc='left')
    ax.grid(alpha=.3, which='both')
cb = fig.colorbar(sc, ax=ax, pad=.02)
cb.set_label('month')
ax = fig.add_subplot(gs[2, :])
ax.plot(R.t0, R[args.res], 'k.-', lw=.6, ms=4, label='particle %s' % args.res)
for k, c_ in [('tid_lay', '#CC79A7'), ('res_lay', '#56B4E9'), ('Qin_res', '#999999')]:
    x = np.log(R['pc_lj_' + k])
    ax.plot(R.t0, np.exp(np.polyval(np.polyfit(x, y, 1), x)), c=c_, lw=1.5, label='fit on pc_lj %s' % LAB[k])
for w, (m0, m1) in {'Feb-Apr': (2, 5), 'Aug-Oct': (8, 11)}.items():
    ax.axvspan(pd.Timestamp(2024, m0, 1), pd.Timestamp(2024, m1, 1), color='0.92', zorder=0)
ax.set_yscale('log')
ax.set_ylabel('[d]')
ax.legend(fontsize=8, ncol=4, frameon=False, loc='upper left')
ax.grid(alpha=.3, which='both')
ax.set_title('residence vs the residence each term predicts (shaded: Feb-Apr, Aug-Oct)', loc='left', fontsize=10)
fig.suptitle('Which exchange term carries pc_lj residence? %s, %s, window %g d after release (n %d)'
             % (args.gtx, args.res, args.win, len(R)), y=.93)
fig.savefig(out_dir / ('exchange_terms_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
