"""
WHY does pc_lj residence get long?  Step 3: why does stratification raise the tidal-band layered exchange?
(step 2b: tid_lay ~ A^0.3 N2^0.5 |tau|^0.1; residence ~ tid_lay^-1.3)

Hypothesis: the depth-varying (internal) tide.  Mode-1 speed c1 ~ (1/pi) int N dz ~ 0.25 m/s and the cove is ~6 km long,
so the quarter-wave period 4 L / c1 ~ 27 h sits on the diurnal band; N2 moves it across.

Per release window [t0, t0 + WIN) at pc_cp / pc_lj / pc_lp, from extractions_avg (hour means):
    u_k(t)    width-mean velocity per sigma level, sum_p q / sum_p dA (+ into the cove), Godin removed
    fits      least squares over the window: mean + D1 (0.9661 cpd = (K1+O1)/2) + D2 (1.9323) + D3 (2.8984) + D4 (3.8645)
    split     complex amplitude U_k = U_bt (thickness-weighted depth mean) + U_bc(z)
              bc = rms over depth of |U_bc|, bt = |U_bt|, ratio = bc / bt; lag = phase(upper third) - phase(lower third)
    c1        WKB mode-1 speed from the window-mean width-mean sigma0 profile; T_res = 4 L / c1 (L = section to head)

python 20261229_pc_residence_internal_tide.py [-res never_efold_all] [-win 3]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import gsw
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
out_dir = D / '20261229_pc_residence_internal_tide'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
COL = {'pc_cp': 15, 'pc_lj': 23, 'pc_lp': 30}                    # column_metrics u-face columns
FREQ = {'D1': 0.9661, 'D2': 1.9323, 'D3': 2.8984, 'D4': 3.8645}  # cpd
G, RHO0, LON, LAT = 9.81, 1025.0, -122.69, 48.23

# ------------------------------------------------------------------ BLOCK 1: releases (residence, tid_lay, A_lay, gain) + geometry
R = pd.read_csv(D / '20261229_pc_residence_tidal_split' / ('releases_%s.csv' % tag), parse_dates=['t0'])
R = R.sort_values('t0').reset_index(drop=True)
for sn in SECTS:
    R['%s_gain' % sn] = R['%s_tid_lay' % sn] / R['%s_A_lay' % sn]
CM = xr.open_dataset(D / '20261110_pc_column_metrics' / 'column_metrics.nc')
xk = CM.x_km.to_numpy()
dxh = 0.5 * abs(xk[1] - xk[0])
LHEAD = {sn: 1e3 * (xk[0] + dxh - xk[COL[sn] - 1]) for sn in SECTS}      # m, section to the head (col 1 + half a column)
CM.close()
print('L to head [km]: ' + ', '.join('%s %.2f' % (sn, LHEAD[sn] / 1e3) for sn in SECTS))

# ------------------------------------------------------------------ BLOCK 2: hourly width-mean profiles (cached)
cache_fn = out_dir / 'profiles.npz'
if cache_fn.exists():
    Z = np.load(cache_fn)
    TH = pd.DatetimeIndex(Z['T'])
    PR = {sn: {k: Z['%s_%s' % (sn, k)] for k in ['u', 'dz', 'sig']} for sn in SECTS}
    print('loaded', cache_fn)
else:
    PR = {}
    for sn in SECTS:
        X = xr.open_dataset(ext_dir / ('%s.nc' % sn))
        TH = pd.DatetimeIndex(X.time.values)
        dd = X.dd.to_numpy()
        dA = X.DZ.to_numpy() * dd[None, None, :]
        u = (-X.q.to_numpy()).sum(2) / dA.sum(2)                         # (t, z) width-mean, + into the cove
        SA = gsw.SA_from_SP(X.salt.to_numpy(), 0, LON, LAT)
        sig = gsw.sigma0(SA, gsw.CT_from_pt(SA, X.temp.to_numpy()))
        PR[sn] = {'u': u - zfun.lowpass(u, f='godin'),
                  'dz': dA.sum(2) / dd.sum(),                             # width-mean layer thickness
                  'sig': (sig * dA).sum(2) / dA.sum(2)}
        X.close()
        print('  %s done' % sn, flush=True)
    np.savez(cache_fn, T=TH.values, **{'%s_%s' % (sn, k): PR[sn][k] for sn in SECTS for k in ['u', 'dz', 'sig']})
    print('saved', cache_fn)

# ------------------------------------------------------------------ BLOCK 3: per-release band fits, bt/bc split, c1, T_res
th = (TH - TH[0]).total_seconds().to_numpy() / 86400.0                   # days
UP = {}                                                                     # per-release complex D1 / D2 profiles, sigma 0 = bottom
for sn in SECTS:
    u, dz, sig = PR[sn]['u'], PR[sn]['dz'], PR[sn]['sig']
    NZ = u.shape[1]
    out = {k: np.full(len(R), np.nan) for k in
           ['bt_D1', 'bc_D1', 'lag_D1', 'bt_D2', 'bc_D2', 'lag_D2', 'bc_D3', 'bc_D4', 'c1', 'H', 'N2w']}
    UP[sn] = {b: np.full((len(R), NZ), np.nan, complex) for b in ('D1', 'D2')}
    for i, t0 in enumerate(R.t0):
        m = (TH >= t0) & (TH < t0 + pd.Timedelta(days=args.win)) & np.isfinite(u).all(1)
        if m.sum() < 48:
            continue
        t = th[m]
        Xf = np.column_stack([np.ones(m.sum())] + [f(2 * np.pi * FREQ[b] * t) for b in FREQ for f in (np.cos, np.sin)])
        cf = np.linalg.lstsq(Xf, u[m], rcond=None)[0]                     # (1 + 2 nb, NZ)
        w = dz[m].mean(0)
        H = w.sum()
        for j, b in enumerate(FREQ):
            U = cf[1 + 2 * j] - 1j * cf[2 + 2 * j]                          # complex amplitude per level
            Ubt = (U * w).sum() / H
            Ubc = U - Ubt
            out['bc_' + b][i] = np.sqrt((np.abs(Ubc) ** 2 * w).sum() / H)
            if b in ('D1', 'D2'):
                UP[sn][b][i] = U
                out['bt_' + b][i] = np.abs(Ubt)
                k3 = NZ // 3                                                # sigma index 0 = bottom
                lo, up = (U[:k3] * w[:k3]).sum(), (U[-k3:] * w[-k3:]).sum()
                out['lag_' + b][i] = np.rad2deg(np.angle(up / lo))          # + = upper layer leads
        s = sig[m].mean(0)
        zc = np.cumsum(w) - w / 2                                           # height above bed of level centres
        N2 = G / RHO0 * -np.diff(s) / np.diff(zc)
        out['c1'][i] = np.sum(np.sqrt(np.maximum(N2, 0)) * np.diff(zc)) / np.pi
        out['H'][i] = H
        out['N2w'][i] = np.sum(N2 * np.diff(zc)) / np.diff(zc).sum()
    for k, v in out.items():
        R['%s_%s' % (sn, k)] = v
    R['%s_ratio_D1' % sn] = R['%s_bc_D1' % sn] / R['%s_bt_D1' % sn]
    R['%s_ratio_D2' % sn] = R['%s_bc_D2' % sn] / R['%s_bt_D2' % sn]
    R['%s_Tres_loc' % sn] = 4 * LHEAD[sn] / R['%s_c1' % sn] / 3600          # h, local c1 over the whole distance to the head
# whole-cove quarter-wave period: travel time head -> pc_cp -> pc_lj -> pc_lp with stretch-mean speeds
Lcp, Llj, Llp = LHEAD['pc_cp'], LHEAD['pc_lj'], LHEAD['pc_lp']
tt = Lcp / R.pc_cp_c1 + (Llj - Lcp) / (0.5 * (R.pc_cp_c1 + R.pc_lj_c1)) + (Llp - Llj) / (0.5 * (R.pc_lj_c1 + R.pc_lp_c1))
R['Tres'] = 4 * tt / 3600
TD1 = 24 / FREQ['D1']
print('c1 median [m/s]: ' + ', '.join('%s %.3f' % (sn, R['%s_c1' % sn].median()) for sn in SECTS))
print('whole-cove T_res [h]: median %.1f, p10-p90 %.1f-%.1f; D1 period %.1f h' % (R.Tres.median(), *R.Tres.quantile([.1, .9]), TD1))
R.to_csv(out_dir / ('releases_%s.csv' % tag), index=False, float_format='%.5g')

# ------------------------------------------------------------------ BLOCK 4: statistics
y = np.log(R[args.res].to_numpy())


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


MET = ['bt_D1', 'bc_D1', 'ratio_D1', 'lag_D1', 'bt_D2', 'bc_D2', 'ratio_D2', 'lag_D2', 'bc_D3', 'bc_D4', 'c1']
LINV = {'lag_D1', 'lag_D2'}
rows, MED = [], []
for sn in SECTS:
    lN = np.log(R['%s_N2w' % sn].to_numpy())
    tl = np.log(R['%s_tid_lay' % sn].to_numpy())
    lA = np.log(R['%s_A_lay' % sn].to_numpy())
    gp = resid(np.log(R['%s_gain' % sn].to_numpy()), lA)
    for k in MET:
        x = R['%s_%s' % (sn, k)].to_numpy()
        x = x if k in LINV else np.log(x)
        row = {'sect': sn, 'metric': k, 'median': R['%s_%s' % (sn, k)].median()}
        for nm, v in [('N2', lN), ('tid_lay', tl), ('res', y)]:
            row['r_' + nm], row['p_' + nm] = rp(x, v)
        row['r_gain_partialA'], row['p_gain_partialA'] = rp(resid(x, lA), gp)
        rows.append(row)
    # mediation: does depth-varying D1 carry N2's effect on residence / tidal-band layered exchange?
    bc = np.log(R['%s_bc_D1' % sn].to_numpy())
    MED.append({'sect': sn, 'r_res_N2': rp(lN, y)[0], 'r_res_N2_given_bcD1': rp(resid(lN, bc), resid(y, bc))[0],
                'r_res_bcD1_given_N2': rp(resid(bc, lN), resid(y, lN))[0],
                'r_tid_N2': rp(lN, tl)[0], 'r_tid_N2_given_bcD1': rp(resid(lN, bc), resid(tl, bc))[0]})
    J = np.column_stack([np.log(R['%s_%s' % (sn, k)]) for k in ['bc_D1', 'bt_D1', 'bc_D2', 'bt_D2']])
    J = (J - J.mean(0)) / J.std(0)
    b = np.linalg.lstsq(np.c_[np.ones(len(tl)), J], tl, rcond=None)[0]
    e = tl - np.c_[np.ones(len(tl)), J] @ b
    MED[-1].update({'tid_lay_b_' + k: v / tl.std() for k, v in zip(['bc_D1', 'bt_D1', 'bc_D2', 'bt_D2'], b[1:])})
    MED[-1]['tid_lay_R2'] = 1 - e.var() / tl.var()
ST, MD = pd.DataFrame(rows), pd.DataFrame(MED)
xr_ = R.Tres / TD1
BIN = [0.85, 0.95, 1.05, 1.15, 1.25, 1.4, 1.6, 2.1]
RC = R.groupby(pd.cut(xr_, BIN), observed=False)[['%s_ratio_D1' % sn for sn in SECTS] + ['%s_bc_D1' % sn for sn in SECTS] + [args.res]].median()
RC['n'] = R.groupby(pd.cut(xr_, BIN), observed=False).size()
ST.to_csv(out_dir / ('metrics_r_%s.csv' % tag), index=False, float_format='%.4g')
MD.to_csv(out_dir / ('mediation_%s.csv' % tag), index=False, float_format='%.4g')
RC.to_csv(out_dir / ('resonance_bins_%s.csv' % tag), float_format='%.4g')
with pd.option_context('display.width', 250):
    print(ST[['sect', 'metric', 'median', 'r_N2', 'r_tid_lay', 'r_gain_partialA', 'r_res']].to_string(index=False, float_format='%.3g'))
    print(MD.to_string(index=False, float_format='%.3g'))
    print(RC.to_string(float_format='%.3g'))

# ------------------------------------------------------------------ BLOCK 5: figure
SCOL = {'pc_cp': '#009E73', 'pc_lj': '#CC79A7', 'pc_lp': '#E69F00'}
TCOL = {'low': '#0072B2', 'mid': '#999999', 'high': '#D55E00'}
fig = plt.figure(figsize=(17, 14))
gs = fig.add_gridspec(3, 6, hspace=.45, wspace=.45)
for i, sn in enumerate(SECTS):
    N = R['%s_N2w' % sn]
    ed = N.quantile([1 / 3, 2 / 3]).to_numpy()
    terc = np.where(N <= ed[0], 'low', np.where(N <= ed[1], 'mid', 'high'))
    U = UP[sn]['D1']
    w = PR[sn]['dz'].mean(0)
    zf = (np.cumsum(w) - w / 2) / w.sum()                                  # height above bed / depth
    Ubt = (U * w).sum(1) / w.sum()
    rel = U / Ubt[:, None]                                                  # relative to the depth-mean D1
    axa, axp = fig.add_subplot(gs[0, 2 * i]), fig.add_subplot(gs[0, 2 * i + 1])
    for t in ['low', 'mid', 'high']:
        m = terc == t
        axa.plot(np.nanmedian(np.abs(U[m]), 0) * 100, zf, c=TCOL[t], lw=2, label='%s N2 (bt %.1f)' % (t, np.nanmedian(np.abs(Ubt[m])) * 100))
        axa.axvline(np.nanmedian(np.abs(Ubt[m])) * 100, c=TCOL[t], ls=':', lw=1)
        axp.plot(np.rad2deg(np.angle(np.nanmean(rel[m] / np.abs(rel[m]), 0))), zf, c=TCOL[t], lw=2)
    axa.set_xlabel('|U$_{D1}$| [cm s$^{-1}$]')
    axa.set_ylabel('height above bed / depth')
    axa.set_title('%s D1 amplitude\n(dotted = depth mean)' % sn, loc='left', fontsize=9)
    axa.legend(fontsize=7, frameon=False)
    axp.set_xlabel('phase vs depth-mean D1 [deg]')
    axp.set_title('%s D1 phase' % sn, loc='left', fontsize=9)
    axp.axvline(0, c='k', lw=.6)
    for ax in (axa, axp):
        ax.grid(alpha=.3)
        ax.set_ylim(0, 1)
ax = fig.add_subplot(gs[1, 0:2])
for sn in SECTS:
    ax.scatter(R['%s_N2w' % sn], R['%s_bc_D1' % sn] * 100, s=10, c=SCOL[sn], alpha=.7,
               label='%s r %+.2f' % (sn, ST[(ST.sect == sn) & (ST.metric == 'bc_D1')].r_N2.iloc[0]))
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('depth-mean N$^2$ [s$^{-2}$]')
ax.set_ylabel('depth-varying D1, rms [cm s$^{-1}$]')
ax.set_title('internal diurnal tide vs stratification', loc='left', fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=.3, which='both')
ax = fig.add_subplot(gs[1, 2:4])
xm = [0.5 * (a + b) for a, b in zip(BIN[:-1], BIN[1:])]
for sn in SECTS:
    ax.scatter(xr_, R['%s_ratio_D1' % sn], s=6, c=SCOL[sn], alpha=.35)
    ax.plot(xm, RC['%s_ratio_D1' % sn], 'o-', c=SCOL[sn], lw=2, label=sn)
ax.axvline(1, c='k', ls='--', lw=1)
ax.set_xlabel('whole-cove quarter-wave period 4$\\int$dx/c$_1$ / D1 period')
ax.set_ylabel('D1 depth-varying / depth-mean')
ax.set_title('approach to internal quarter-wave resonance? (bin medians)', loc='left', fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=.3)
ax = fig.add_subplot(gs[1, 4:6])
sc = ax.scatter(R.pc_lj_bc_D1 * 100, R[args.res], c=R.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=14, edgecolor='k', lw=.2)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('pc_lj depth-varying D1, rms [cm s$^{-1}$]')
ax.set_ylabel('%s [d]' % args.res)
ax.set_title('residence vs internal D1 at pc_lj: r %+.2f' % ST[(ST.sect == 'pc_lj') & (ST.metric == 'bc_D1')].r_res.iloc[0], loc='left', fontsize=10)
ax.grid(alpha=.3, which='both')
fig.colorbar(sc, ax=ax, pad=.02).set_label('month')
ax = fig.add_subplot(gs[2, 0:4])
KM = ['bt_D1', 'bc_D1', 'ratio_D1', 'lag_D1', 'bt_D2', 'bc_D2', 'ratio_D2', 'bc_D3', 'bc_D4']
for j, (c, hatch) in enumerate([('r_N2', ''), ('r_res', '//')]):
    for i, sn in enumerate(SECTS):
        v = ST[ST.sect == sn].set_index('metric').loc[KM, c]
        ax.bar(np.arange(len(KM)) + (j * 3 + i - 2.5) * .13, v, .13, color=SCOL[sn], hatch=hatch, edgecolor='k', lw=.3,
               label='%s, r with %s' % (sn, 'N2' if c == 'r_N2' else 'log residence'))
ax.axhline(0, c='k', lw=.6)
ax.set_xticks(np.arange(len(KM)), KM, fontsize=9)
ax.grid(alpha=.3, axis='y')
ax.legend(fontsize=7, ncol=2, frameon=False)
ax.set_title('per-release band-fit metrics: r with log N2 (plain) and with log residence (hatched)', loc='left', fontsize=10)
ax = fig.add_subplot(gs[2, 4:6])
ax.axis('off')
txt = 'mediation (partial r)\n\n' + '\n'.join(
    '%s: res~N2 %+.2f -> given bc_D1 %+.2f\n        res~bc_D1 given N2 %+.2f\n        tid_lay~N2 %+.2f -> given bc_D1 %+.2f'
    % (r.sect, r.r_res_N2, r.r_res_N2_given_bcD1, r.r_res_bcD1_given_N2, r.r_tid_N2, r.r_tid_N2_given_bcD1) for r in MD.itertuples())
txt += '\n\ntid_lay on (bc_D1, bt_D1, bc_D2, bt_D2), std coefs:\n' + '\n'.join(
    '%s: %+.2f %+.2f %+.2f %+.2f  R$^2$ %.2f' % (r.sect, r.tid_lay_b_bc_D1, r.tid_lay_b_bt_D1, r.tid_lay_b_bc_D2, r.tid_lay_b_bt_D2, r.tid_lay_R2)
    for r in MD.itertuples())
ax.text(0, 1, txt, va='top', family='monospace', fontsize=8)
fig.suptitle('Step 3: the internal diurnal tide. %s, %s, %g-d windows after each release (n %d)' % (args.gtx, args.res, args.win, len(R)), y=.93)
fig.savefig(out_dir / ('internal_tide_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
