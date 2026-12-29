"""
Penn Cove DO consumption time series (step 1 of a consumption-terciles analysis, like
20261229_pc_lj_residence_terciles.py).

consumption = -(water-column consumption + SOD) > 0, i.e. nitrification + remineralization
              + sediment oxygen demand, from the fennel.h segment terms already on the Mac:
              DM_outs/20261228_do_zbudget_segments/daily_<seg>.p (Godin filtered, daily 12:30,
              dict Z -> DataFrame, terms in mmol O2 s-1, V in m3, DO in mg/L)

regions   cove   = pc_cp_m + pc_cp_p + pc_lp_m   (all of Penn Cove, west of pc_lp)
          lj     = pc_cp_m + pc_cp_p             (west of pc_lj, the residence-terciles region)
          inner  = pc_cp_m                       (inner cove, west of pc_cp)
depths    Z = 0 (whole column) and Z = -zb (below zb m, default 10)

OUTPUT  LO_output/DM_outs/20261229_pc_do_consumption_ts/
    consumption_daily.csv     per region and Z: SOD, wc, total [kmol/d], per volume [mmol m-3 d-1], DO
    consumption_ts.png        cove | inner columns: kmol/d stack, per-volume rate, DO
    consumption_regions.png   per-volume rate, all three regions on one axis (whole column, below zb)

python 20261229_pc_do_consumption_ts.py
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-zb', type=float, default=10.0, help='bottom-layer depth [m] (one of 5 10 15 20)')
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
in_dir = D / '20261228_do_zbudget_segments'
out_dir = D / '20261229_pc_do_consumption_ts'
Lfun.make_dir(out_dir)

REG = {'cove': ['pc_cp_m', 'pc_cp_p', 'pc_lp_m'], 'lj': ['pc_cp_m', 'pc_cp_p'], 'inner': ['pc_cp_m']}
RLAB = {'cove': 'Penn Cove (west of pc_lp)', 'lj': 'west of pc_lj', 'inner': 'inner cove (west of pc_cp)'}
RCOL = {'cove': '#0072B2', 'lj': '#999999', 'inner': '#D55E00'}
ZS = [0.0, args.zb]
ZLAB = {0.0: 'whole column', args.zb: 'below %g m' % args.zb}
K = 86400 / 1e6          # mmol/s -> kmol/d

seg = {s: pickle.load(open(in_dir / ('daily_%s.p' % s), 'rb')) for s in ['pc_cp_m', 'pc_cp_p', 'pc_lp_m']}

# ------------------------------------------------------------------ build regions ---
rows = []
for r, sl in REG.items():
    for z in ZS:
        dd = [seg[s][z] for s in sl]
        idx = dd[0].index
        for d in dd[1:]:
            idx = idx.intersection(d.index)
        tot = lambda c: sum(d.loc[idx, c] for d in dd)
        V = tot('V')
        O2 = sum(d.loc[idx, 'DO'] * d.loc[idx, 'V'] for d in dd) / V          # volume-weighted DO, mg/L
        out = pd.DataFrame({'SOD': -tot('SOD') * K, 'wc': -tot('cons_wc') * K}, index=idx)
        out['total'] = out.SOD + out.wc
        out['rate'] = out.total * 1e6 / V                                     # mmol m-3 d-1
        out['V_km3'] = V / 1e9
        out['DO'] = O2
        out['region'] = r
        out['Z'] = z
        rows.append(out)
A = pd.concat(rows)
A.index.name = 'date'
A.to_csv(out_dir / 'consumption_daily.csv')


def get(r, z):
    return A[(A.region == r) & (A.Z == z)]


# ------------------------------------------------------------------ numbers ---
print('record means 2024-25 (kmol/d | mmol m-3 d-1 | SOD share | DO mg/L)')
for r in REG:
    for z in ZS:
        a = get(r, z)
        mo = a.rate.groupby(a.index.month).mean()
        print('  %-6s %-13s total %6.0f  rate %5.2f  SOD %3.0f%%  DO %4.2f   monthly rate min %4.2f (m%d) max %4.2f (m%d)'
              % (r, ZLAB[z], a.total.mean(), a.rate.mean(), 100 * a.SOD.sum() / a.total.sum(), a.DO.mean(),
                 mo.min(), mo.idxmin(), mo.max(), mo.idxmax()))

# ------------------------------------------------------------------ figure 1 ---
fig, axs = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
for j, r in enumerate(['cove', 'inner']):
    a0, ab = get(r, 0.0), get(r, args.zb)
    ax = axs[0, j]
    ax.fill_between(a0.index, 0, a0.SOD, color='#8c6d31', alpha=.8, lw=0, label='SOD')
    ax.fill_between(a0.index, a0.SOD, a0.total, color='#6baed6', alpha=.8, lw=0, label='water column')
    ax.set_title('%s, %.3f km$^3$' % (RLAB[r], a0.V_km3.mean()))
    ax.set_ylabel('consumption [kmol O$_2$ d$^{-1}$]')
    ax.legend(loc='upper left', fontsize=8)
    ax = axs[1, j]
    for a, ls in [(a0, '-'), (ab, '--')]:
        ax.plot(a.index, a.rate, ls, color=RCOL[r], lw=1, label=ZLAB[a.Z.iloc[0]])
    ax.set_ylabel('consumption [mmol m$^{-3}$ d$^{-1}$]')
    ax.legend(loc='upper left', fontsize=8)
    ax = axs[2, j]
    for a, ls in [(a0, '-'), (ab, '--')]:
        ax.plot(a.index, a.DO, ls, color='k', lw=1, label=ZLAB[a.Z.iloc[0]])
    ax.axhline(2, color='r', lw=.8, alpha=.6)
    ax.set_ylabel('DO [mg L$^{-1}$]')
    ax.legend(loc='lower left', fontsize=8)
for ax in axs.flat:
    ax.grid(alpha=.3)
for i in [1, 2]:
    lo = min(axs[i, 0].get_ylim()[0], axs[i, 1].get_ylim()[0])
    hi = max(axs[i, 0].get_ylim()[1], axs[i, 1].get_ylim()[1])
    for j in range(2):
        axs[i, j].set_ylim(lo, hi)
fig.suptitle('Penn Cove DO consumption (nitrification + remineralization + SOD), daily Godin, wb1_t0_xn11abbur00')
fig.tight_layout()
fig.savefig(out_dir / 'consumption_ts.png', dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ figure 2 ---
fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
for ax, z in zip(axs, ZS):
    for r in REG:
        a = get(r, z)
        ax.plot(a.index, a.rate, color=RCOL[r], lw=1, label=RLAB[r])
    ax.set_title(ZLAB[z])
    ax.set_ylabel('consumption [mmol m$^{-3}$ d$^{-1}$]')
    ax.grid(alpha=.3)
axs[0].legend(loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(out_dir / 'consumption_regions.png', dpi=150, bbox_inches='tight', transparent=True)
plt.close(fig)
print('saved to', out_dir)
