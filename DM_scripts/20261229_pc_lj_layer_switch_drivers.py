"""
WHY does pc_lj residence get long?  Step 5: what moves water BETWEEN layers at pc_lj?
(step 4b: share inside pc_lj in the other layer 12 h later, sw12, r -0.67 with residence; water ending up in the UPPER layer after
exit is expelled.  But sw12 tracks the internal D1 (+0.51) and sw24 does not (-0.11): a 12 h lag is half a diurnal cycle, so
part of sw12 may be REVERSIBLE heave by the internal tide.)

Particle side (layer_crossing_<gtx>_2024.p, Mac): frames k in [0, WIN) with the particle inside pc_lj at k, k+12 and k+24:
    rev        other layer at k+12 and back in its own layer at k+24 (heave-like, reversible)
    last       other layer at k+24 (lasting switch)
    dcs12, dcs24   mean |cs(k+L) - cs(k)|; a pure diurnal heave gives dcs24 << dcs12
    near       share within +-0.1 of the divide (cs_div) at k
Eulerian side at pc_lj, hourly:
    heave      fractional height (0 bed, 1 surface) of the isopycnal whose density is the Godin-filtered width-mean sigma0 at 0.55
               of the depth (step 3 profiles.npz); D1 (0.8-1.2 cpd) and D2 (1.7-2.3 cpd) band rms per window
    AKs_div    mid-channel AKs at the w level nearest 0.55 of the depth (20261228_pc_mix_sections_ts mix_hourly.npz)
Per release: correlations with internal D1 (step 3 bc_D1), N2, residence; mediation of residence by rev vs last.

python 20261229_pc_lj_layer_switch_drivers.py [-res never_efold_all] [-win 3] [-cs_div -0.45]
"""
import argparse
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-res', default='never_efold_all')
p.add_argument('-win', type=float, default=3.0)
p.add_argument('-cs_div', type=float, default=-0.45)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_lj_layer_switch_drivers'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
HDIV = 1 + args.cs_div                                     # divide as fractional height above the bed

# ------------------------------------------------------------------ BLOCK 1: particle switching, reversible vs lasting
OUT = pickle.load(open(D / '20261229_pc_lj_layer_crossing' / ('layer_crossing_%s_2024.p' % args.gtx), 'rb'))
nk = int(round(args.win * 24))
rows = []
for st, rec in OUT.items():
    nf, w = rec['nf'], rec['w'].astype(float)
    X = np.unpackbits(rec['Xbits'], axis=0, count=nf).astype(bool)
    cs = np.where(rec['CS'] == -128, np.nan, rec['CS'] / 100.0)
    k = np.arange(min(nk, nf - 24))
    ok = X[k] & X[k + 12] & X[k + 24] & np.isfinite(cs[k]) & np.isfinite(cs[k + 12]) & np.isfinite(cs[k + 24])
    l0, l12, l24 = cs[k] > args.cs_div, cs[k + 12] > args.cs_div, cs[k + 24] > args.cs_div
    W = ok * w[None, :]
    S = W.sum()
    f = lambda m: float((m * W).sum() / S)
    rows.append({'sub_tag': st, 't0': rec['t0'], 'sw12_trip': f(l12 != l0), 'rev': f((l12 != l0) & (l24 == l0)), 'last': f(l24 != l0),
                 'dcs12': float((np.abs(np.nan_to_num(cs[k + 12] - cs[k])) * W).sum() / S),
                 'dcs24': float((np.abs(np.nan_to_num(cs[k + 24] - cs[k])) * W).sum() / S),
                 'near': f(np.abs(np.nan_to_num(cs[k] - args.cs_div, nan=9)) <= 0.1), 'sw12': rec['sw12'], 'sw24': rec['sw24']})
PT = pd.DataFrame(rows).sort_values('t0').reset_index(drop=True)
PT['rev_frac'] = PT.rev / PT.sw12_trip
print('particles: sw12 (triplets) %.3f = rev %.3f + switched-and-stayed %.3f; last (24 h) %.3f; dcs12 %.3f dcs24 %.3f; near %.3f'
      % (PT.sw12_trip.mean(), PT.rev.mean(), (PT.sw12_trip - PT.rev).mean(), PT['last'].mean(), PT.dcs12.mean(), PT.dcs24.mean(),
         PT.near.mean()))

# ------------------------------------------------------------------ BLOCK 2: Eulerian heave + mixing at pc_lj, per release window


def band(x, f0, f1):
    ok = np.isfinite(x)
    F = np.fft.rfft(np.where(ok, x - np.nanmean(x), 0.0))
    fr = np.fft.rfftfreq(len(x), d=1 / 24)
    F[(fr < f0) | (fr > f1)] = 0
    return np.where(ok, np.fft.irfft(F, n=len(x)), np.nan)


Z = np.load(D / '20261229_pc_residence_internal_tide' / 'profiles.npz')
TH = pd.DatetimeIndex(Z['T'])
sig, dz = Z['pc_lj_sig'], Z['pc_lj_dz']                    # (t, z), sigma 0 = bottom
zf = (np.cumsum(dz, 1) - dz / 2) / dz.sum(1, keepdims=True)
s_div = np.array([np.interp(HDIV, zf[t], sig[t]) if np.isfinite(sig[t]).all() else np.nan for t in range(len(TH))])
s_ref = zfun.lowpass(s_div, f='godin')                      # subtidal reference density at the divide
h_iso = np.full(len(TH), np.nan)
for t in range(len(TH)):
    if np.isfinite(s_ref[t]) and np.isfinite(sig[t]).all():
        o = np.argsort(sig[t])                              # density decreases upward; interp on sorted density
        h_iso[t] = np.interp(s_ref[t], sig[t][o], zf[t][o])
hv = h_iso - zfun.lowpass(h_iso, f='godin')
EU = pd.DataFrame({'heave_D1': band(hv, .8, 1.2), 'heave_D2': band(hv, 1.7, 2.3), 'heave_all': hv}, index=TH)
MX = np.load(D / '20261228_pc_mix_sections_ts' / 'mix_hourly.npz')
hab, dep, aks = MX['pc_lj|prof_hab'], MX['pc_lj|prof_dep'], MX['pc_lj|prof_AKs']
fr_ = hab / (hab + dep)
j = np.nanargmin(np.abs(np.nan_to_num(fr_, nan=9) - HDIV), axis=1)            # (t, 2) nearest w level to the divide
a_div = np.take_along_axis(aks, j[:, None, :], 1)[:, 0, :].mean(1)
TM = pd.DatetimeIndex(MX['t'])
for i, t0 in enumerate(PT.t0):
    t1 = t0 + pd.Timedelta(days=args.win)
    m = (TH >= t0) & (TH < t1)
    for c in EU:
        PT.loc[i, c] = np.sqrt(np.nanmean(EU.loc[m, c] ** 2))
    mm = (TM >= t0) & (TM < t1)
    PT.loc[i, 'AKs_div'] = np.nanmean(a_div[mm])
print('pc_lj heave rms (fraction of depth): D1 %.3f, D2 %.3f, all %.3f; AKs at the divide median %.2e m2/s'
      % (PT.heave_D1.median(), PT.heave_D2.median(), PT.heave_all.median(), PT.AKs_div.median()))

# ------------------------------------------------------------------ BLOCK 3: statistics
IT = pd.read_csv(D / '20261229_pc_residence_internal_tide' / ('releases_%s.csv' % tag))
PT = PT.merge(IT[['sub_tag', args.res, 'pc_lj_bc_D1', 'pc_lj_bt_D1', 'pc_lj_bc_D2', 'pc_lj_N2w', 'pc_lj_tid_lay']], on='sub_tag')
PT['lres'] = np.log(PT[args.res])
for c in ['pc_lj_bc_D1', 'pc_lj_bt_D1', 'pc_lj_bc_D2', 'pc_lj_N2w', 'AKs_div', 'heave_D1', 'heave_D2', 'heave_all']:
    PT['l_' + c] = np.log(PT[c])


def r1(e):
    return np.corrcoef(e[:-1], e[1:])[0, 1]


def rp(a, b):
    r = np.corrcoef(a, b)[0, 1]
    k = max(r1(a) * r1(b), 0)
    ne = len(a) * (1 - k) / (1 + k)
    return r, 2 * stats.t.sf(abs(r) * np.sqrt((ne - 2) / (1 - r ** 2)), max(ne - 2, 1))


def resid(a, c):
    C = np.c_[np.ones(len(a)), c]
    return a - C @ np.linalg.lstsq(C, a, rcond=None)[0]


PV = ['sw12_trip', 'rev', 'last', 'dcs12', 'dcs24', 'near']
EV = ['l_pc_lj_bc_D1', 'l_pc_lj_bt_D1', 'l_pc_lj_bc_D2', 'l_heave_D1', 'l_heave_D2', 'l_AKs_div', 'l_pc_lj_N2w', 'lres']
RM = pd.DataFrame([[rp(PT[a].to_numpy(), PT[b].to_numpy())[0] for b in EV] for a in PV], index=PV, columns=EV)
PM = pd.DataFrame([[rp(PT[a].to_numpy(), PT[b].to_numpy())[1] for b in EV] for a in PV], index=PV, columns=EV)
y = PT.lres.to_numpy()
MED = {}
for v in PV:
    x = PT[v].to_numpy()
    MED[v] = {'r_res': rp(x, y)[0], 'r_res_given_bcD1': rp(resid(x, PT.l_pc_lj_bc_D1), resid(y, PT.l_pc_lj_bc_D1))[0]}
bc = PT.l_pc_lj_bc_D1.to_numpy()
for v in ['rev', 'last', 'near']:
    MED[v]['bcD1_res_given_' + v] = rp(resid(bc, PT[v]), resid(y, PT[v]))[0]
MED = pd.DataFrame(MED).T
RM.to_csv(out_dir / ('r_matrix_%s.csv' % tag), float_format='%.3f')
MED.to_csv(out_dir / ('mediation_%s.csv' % tag), float_format='%.3f')
PT.to_csv(out_dir / ('releases_%s.csv' % tag), index=False, float_format='%.5g')
with pd.option_context('display.width', 250):
    print(RM.to_string(float_format='%+.2f'))
    print(MED.to_string(float_format='%+.2f'))

# ------------------------------------------------------------------ BLOCK 4: figure
LAB = {'sw12_trip': 'switched at 12 h', 'rev': 'reversible (back by 24 h)', 'last': 'lasting (other layer at 24 h)',
       'dcs12': '|$\\Delta$cs| 12 h', 'dcs24': '|$\\Delta$cs| 24 h', 'near': 'near the divide (|cs - div| $\\leq$ 0.1)',
       'l_pc_lj_bc_D1': 'internal D1', 'l_pc_lj_bt_D1': 'depth-mean D1', 'l_pc_lj_bc_D2': 'internal D2', 'l_heave_D1': 'heave D1',
       'l_heave_D2': 'heave D2', 'l_AKs_div': 'AKs at divide', 'l_pc_lj_N2w': 'N2', 'lres': 'log residence'}
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 3, hspace=.4, wspace=.35)
ax = fig.add_subplot(gs[0, 0:2])
im = ax.imshow(RM.to_numpy(), cmap='RdBu_r', vmin=-.8, vmax=.8, aspect='auto')
for a in range(len(PV)):
    for b in range(len(EV)):
        ax.text(b, a, '%+.2f%s' % (RM.iloc[a, b], '' if PM.iloc[a, b] < .05 else '\n(ns)'), ha='center', va='center', fontsize=8)
ax.set_xticks(range(len(EV)), [LAB[c] for c in EV], rotation=25, ha='right', fontsize=8)
ax.set_yticks(range(len(PV)), [LAB[c] for c in PV], fontsize=8)
fig.colorbar(im, ax=ax, shrink=.8).set_label('r (per release; logs for the Eulerian side; ns = p >= .05 with n_eff)')
ax.set_title('particle layer switching inside pc_lj vs Eulerian drivers, first %g d after release (2024, n %d)' % (args.win, len(PT)),
             loc='left', fontsize=10)
ax = fig.add_subplot(gs[0, 2])
ax.plot(PT.t0, PT.rev, c='#56B4E9', lw=1.2, label='reversible')
ax.plot(PT.t0, PT['last'], c='#D55E00', lw=1.2, label='lasting (24 h)')
ax.plot(PT.t0, PT.near, c='k', lw=1, ls='--', label='near the divide')
ax.axvspan(pd.Timestamp(2024, 8, 1), pd.Timestamp(2024, 11, 1), color='0.92', zorder=0)
ax.set_ylabel('share of inside particle-hours')
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=.3)
ax.tick_params(axis='x', labelrotation=30)
ax.set_title('through the year (shaded Aug-Oct)', loc='left', fontsize=10)
for n, (xv, yv) in enumerate([('l_pc_lj_bc_D1', 'last'), ('l_AKs_div', 'last'), ('last', 'lres')]):
    ax = fig.add_subplot(gs[1, n])
    sc = ax.scatter(PT[xv], PT[yv], c=PT.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=14, edgecolor='k', lw=.2)
    ax.set_xlabel(LAB[xv] + (' (log)' if xv.startswith('l') else ''))
    ax.set_ylabel(LAB[yv] + (' (log, d)' if yv == 'lres' else ''))
    ax.set_title('r %+.2f' % rp(PT[xv].to_numpy(), PT[yv].to_numpy())[0], loc='left', fontsize=10)
    ax.grid(alpha=.3)
fig.colorbar(sc, ax=ax, pad=.02).set_label('month')
fig.suptitle('Step 5: what moves water between layers at pc_lj? divide cs %.2f, %s' % (args.cs_div, args.res), y=.96)
fig.savefig(out_dir / ('layer_switch_drivers_%s.png' % tag), dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved', out_dir)
