"""
Whole-segment DO budgets of the Penn Cove source release area, drawn like the
terminal-inlet budget figure (Lynch Cove / all thirteen inlets): a daily time series
of every term per segment, window-mean bars per segment in mg/L per day, and the
mean +- spread over the four segments, full and collapsed.

    d/dt int DO dV = In + Out + Photo + Cons + AirSea + Rivs + Error

  segments  pc_cp_m (inner cove), pc_cp_p (mid cove), pc_lp_m (outer cove),
            pc_lp_p (upper Saratoga); whole column (Z = 0)
  In, Out   salinity-TEF O2 transport of the inflowing / outflowing layers
            (tef2 bulk_avg, Godin, daily 12:30), summed over the segment's
            sections with the seg_info_dict signs (_p side: + q inward, _m: - q).
            Penn Cove TEF in/out magnitudes sit on a large numerical floor
            (frozen-field control, 2026-09-16); their sum (net exchange) is robust.
  Photo     P_new + P_reg;  Cons = nitrification + remineralization + SOD
  AirSea    air-sea flux;  Rivs = Whidbey east (pc_lp_p only, climatology)
  storage, Photo, Cons, AirSea, Rivs from 20261228_do_zbudget_segments.py
  Error     residual = storage - all other terms (includes TEF net vs direct
            lateral flux, printed below)

  Bars      mean over the window (default Jul 15 - Sep 15) of both years, in mg/L
            per day = term / segment volume; +- = std of the daily values.
  All four  mean of the four segments' window means +- std across segments.
            Collapsed: physical resupply = In + Out, NEM = Photo + Cons.

  -cv cove_sp: two control volumes instead of four, Penn Cove west of Long Point
            (pc_cp_m + pc_cp_p + pc_lp_m, open at pc_lp) and upper Saratoga Passage
            (pc_lp_p, open at pc_lp, sp_mid, skagit_sp); sections inside a control
            volume (pc_cp, pc_lj) cancel. Panels per volume: time series, bars,
            collapsed bars.
  Bar panels in a row share one y-axis (segments: the four segment panels and the
  all-four full panel), so the volumes compare directly.

OUTPUT  LO_output/DM_outs/20261228_do_budget_bars_segments/
    budget_bars_<cv>.png, budget_bars_<cv>.csv

RUN on the Mac:
    python 20261228_do_budget_bars_segments.py
    python 20261228_do_budget_bars_segments.py -cv cove_sp
    python 20261228_do_budget_bars_segments.py -w0 08-01 -w1 09-30
"""

import argparse
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

parser = argparse.ArgumentParser()
parser.add_argument('-w0', type=str, default='07-15')     # window start, MM-DD
parser.add_argument('-w1', type=str, default='09-15')     # window end, MM-DD
parser.add_argument('-cv', type=str, default='segments')  # segments | cove_sp
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
SLAB = {'pc_cp_m': 'Inner cove', 'pc_cp_p': 'Mid cove', 'pc_lp_m': 'Outer cove',
        'pc_lp_p': 'Upper Saratoga'}
MGL = 32 / 1000
TERMS = ['storage', 'In', 'Out', 'Photo', 'Cons', 'AirSea', 'Rivs', 'Error']
TLAB = {'storage': r'$\frac{d}{dt}\int_V$DO dV', 'In': 'In', 'Out': 'Out', 'Photo': 'Photo',
        'Cons': 'Cons', 'AirSea': 'AirSea', 'Rivs': 'Rivs', 'Error': 'Error'}
BLAB = dict(TLAB, storage=r'$\frac{d}{dt}$DO', In='Inflow', Out='Outflow', Rivs='Rivers')
COL = {'storage': 'k', 'In': '#1f3b73', 'Out': '#94b6ee', 'Photo': '#6b1a3a',
       'Cons': '#ebb5d0', 'AirSea': '#2e5320', 'Rivs': '#8dbb3c', 'Error': '#e3832f',
       'phys': '#4a74c9', 'NEM': '#d0609a'}
CTERMS = ['storage', 'phys', 'NEM', 'AirSea', 'Rivs', 'Error']
CLAB = {'storage': r'$\frac{d}{dt}$DO', 'phys': 'Physical Resupply', 'NEM': 'NEM',
        'AirSea': 'AirSea', 'Rivs': 'Rivers', 'Error': 'Error'}

Ldir = Lfun.Lstart(gridname='wb1')
bud_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments'
bulk_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('bulk_avg_' + DSTR)
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_budget_bars_segments'
out_dir.mkdir(parents=True, exist_ok=True)
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))

# ------------------------------------------------------------------ TEF in / out per section
bulk = {}


def tef(sect):
    """daily (12:30) TEF O2 transport of + q layers and - q layers [mmol/s]"""
    if sect not in bulk:
        bk = xr.open_dataset(bulk_dir / (sect + '.nc'))
        q, ox = bk.q.values, bk.oxygen.values
        qo = q * ox
        bulk[sect] = pd.DataFrame({'Fp': np.nansum(np.where(q > 0, qo, 0), axis=1),
                                   'Fm': np.nansum(np.where(q < 0, qo, 0), axis=1)},
                                  index=pd.to_datetime(bk.time.values))
        bk.close()
    return bulk[sect]


# ------------------------------------------------------------------ control volumes
if args.cv == 'segments':
    CVS = {sg: [sg] for sg in SEGS}
    CLABS = SLAB
else:                                          # cove_sp
    CVS = {'cove': ['pc_cp_m', 'pc_cp_p', 'pc_lp_m'], 'pc_lp_p': ['pc_lp_p']}
    CLABS = {'cove': 'Penn Cove (west of Long Point)', 'pc_lp_p': 'Upper Saratoga Passage'}

# ------------------------------------------------------------------ daily terms per control volume [mmol/s]
BCOLS = ['storage', 'photo', 'cons_wc', 'SOD', 'Air', 'riv', 'lat', 'V']
D = {}
for cv, segs in CVS.items():
    b = sum(pickle.load(open(bud_dir / ('daily_' + sg + '.p'), 'rb'))[0.0][BCOLS] for sg in segs)
    sns = [sn for sg in segs for sn in sid[sg]['sns_list']]
    nsec = pd.Series([sn[:-2] for sn in sns]).value_counts()
    Fin, Fout = 0.0, 0.0
    for sn in sns:
        if nsec[sn[:-2]] > 1:                  # section inside the control volume: cancels
            continue
        t = tef(sn[:-2])
        if sn[-1] == 'p':                      # + q is into the volume
            Fin, Fout = Fin + t.Fp, Fout + t.Fm
        else:                                  # - q is into the volume
            Fin, Fout = Fin - t.Fm, Fout - t.Fp
    tt = Fin.index
    if b.index.isin(tt).sum() > 0.9 * len(b):
        bb = b.reindex(tt)                     # Godin budget: same 12:30 clock as bulk_avg
        clock = 'Godin, daily 12:30'
    else:                                      # older 48-h triangle budget stamped 00:00
        bb = b.reindex(tt.floor('D'), method='nearest', tolerance=pd.Timedelta(hours=13))
        bb.index = tt
        clock = 'PREVIEW: budget on the 48-h triangle clock, matched to TEF days'
    d = pd.DataFrame({'storage': bb.storage, 'In': Fin, 'Out': Fout, 'Photo': bb.photo,
                      'Cons': bb.cons_wc + bb.SOD, 'AirSea': bb.Air, 'Rivs': bb.riv,
                      'lat': bb.lat, 'V': bb.V}, index=tt).dropna()
    d['Error'] = d.storage - d[['In', 'Out', 'Photo', 'Cons', 'AirSea', 'Rivs']].sum(axis=1)
    D[cv] = d
    K = 86400 / 1e6
    print('%-8s (%s; open sections %s) %s\n   TEF net vs direct lateral: r %.4f, mean diff %.1f kmol/d, '
          'rms %.1f; mean In %.0f Out %.0f kmol/d'
          % (cv, '+'.join(segs), ','.join(nsec.index[nsec == 1]), clock,
             np.corrcoef(d.In + d.Out, d.lat)[0, 1], (d.In + d.Out - d.lat).mean() * K,
             np.sqrt(((d.In + d.Out - d.lat)**2).mean()) * K, d.In.mean() * K, d.Out.mean() * K))

# ------------------------------------------------------------------ window means, mg/L per day
md = lambda s: s.dt.strftime('%m-%d')
rows = []
for cv, d in D.items():
    w = d[(md(d.index.to_series()) >= args.w0) & (md(d.index.to_series()) <= args.w1)]
    x = w[TERMS].mul(86400 * MGL / w.V, axis=0)
    x['phys'] = x.In + x.Out
    x['NEM'] = x.Photo + x.Cons
    for c in TERMS + ['phys', 'NEM']:
        rows.append({'cv': cv, 'term': c, 'mean': x[c].mean(), 'std': x[c].std(), 'ndays': len(x)})
W = pd.DataFrame(rows)
W.to_csv(out_dir / ('budget_bars_%s.csv' % args.cv), index=False)
print('\nwindow %s to %s, mg/L per day (mean, std of daily values)' % (args.w0, args.w1))
print(W.pivot(index='term', columns='cv', values='mean').reindex(TERMS + ['phys', 'NEM'])[list(CVS)]
      .to_string(float_format=lambda v: '%7.3f' % v))


# ------------------------------------------------------------------ figure
def bars(ax, names, mean, std, labels, letter, lim):
    x = np.arange(len(names))
    ax.bar(x, mean, width=0.9, color=[COL[n] for n in names], label=[labels[n] for n in names])
    ax.axhline(0, color='0.5', lw=0.8, ls='--')
    ax.set_ylim(-lim, lim)
    for xi, m, s in zip(x, mean, std):
        txt = '%.2f\n$\\pm$%.2f' % (round(m, 2) + 0.0, round(s, 2) + 0.0)   # + 0.0: no '-0.00'
        ax.text(xi, -0.06 * lim if m >= 0 else 0.06 * lim, txt, ha='center',
                va='top' if m >= 0 else 'bottom', fontsize=7)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel('mg L$^{-1}$ d$^{-1}$')
    ax.text(0.02, 0.95, letter, transform=ax.transAxes, fontweight='bold', va='top', fontsize=9)


def series(ax, d, letter):
    for c in TERMS:
        ax.plot(d.index, d[c] / 1e6, color=COL[c], lw=1.4 if c in ['In', 'Out', 'storage'] else 1.0,
                label=TLAB[c])
    for yr in sorted(set(d.index.year)):
        for md_ in (args.w0, args.w1):
            ax.axvline(pd.Timestamp('%d-%s' % (yr, md_)), color='k', lw=0.8)
    ax.axhline(0, color='0.5', lw=0.5)
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.set_xlim(d.index[0], d.index[-1])
    ax.set_ylabel('DO transport\n[kmol O$_2$ s$^{-1}$]')
    ax.text(0.02, 0.95, letter, transform=ax.transAxes,
            fontweight='bold', va='top', fontsize=9, bbox=dict(fc='w', ec='none', alpha=0.7))


def shared_lim(names, cvs, extra=()):
    """one y-limit for a row of bar panels: 1.9 x the largest |mean| among them"""
    v = [abs(W[(W.cv == cv) & (W.term == n)]['mean']).max() for cv in cvs for n in names]
    return 1.9 * np.nanmax(list(v) + [abs(e) for e in extra])


letters = iter('abcdefghij')
if args.cv == 'segments':
    A = W.groupby('term')['mean'].agg(['mean', 'std'])     # across the four segments
    LIMF = shared_lim(TERMS, SEGS, A.loc[TERMS, 'mean'].values)   # segment bars + all-four bars
    mosaic = [['a1', 'b1'], ['a2', 'b2'], ['a3', 'b3'], ['a4', 'b4'], ['c', 'd']]
    fig, axd = plt.subplot_mosaic(mosaic, figsize=(9, 14), layout='constrained',
                                  gridspec_kw={'width_ratios': [1.35, 1]})
    for k, sg in enumerate(SEGS):
        ax = axd['a%d' % (k + 1)]
        series(ax, D[sg], '(%s) %s' % (next(letters), SLAB[sg]))
        if k < 3:
            ax.set_xticklabels([])
        w = W[W.cv == sg].set_index('term')
        bars(axd['b%d' % (k + 1)], TERMS, w.loc[TERMS, 'mean'].values, w.loc[TERMS, 'std'].values,
             BLAB, '(%s) %s' % (next(letters), SLAB[sg]), LIMF)
    axd['a4'].tick_params(axis='x', labelrotation=30)
    bars(axd['c'], TERMS, A.loc[TERMS, 'mean'].values, A.loc[TERMS, 'std'].values, BLAB,
         '(%s) All four segments' % next(letters), LIMF)
    bars(axd['d'], CTERMS, A.loc[CTERMS, 'mean'].values, A.loc[CTERMS, 'std'].values, CLAB,
         '(%s) All four segments' % next(letters), 1.9 * np.nanmax(np.abs(A.loc[CTERMS, 'mean'].values)))
    tsax, fullax, colax = axd['a1'], axd['c'], axd['d']
    title = 'DO budgets by segment'
else:
    cvs = list(CVS)
    LIMF, LIMC = shared_lim(TERMS, cvs), shared_lim(CTERMS, cvs)   # one y-axis per bar row
    mosaic = [['t0', 't1'], ['f0', 'f1'], ['c0', 'c1']]
    fig, axd = plt.subplot_mosaic(mosaic, figsize=(9, 9.5), layout='constrained',
                                  gridspec_kw={'height_ratios': [1.2, 1, 1]})
    for k, cv in enumerate(cvs):
        series(axd['t%d' % k], D[cv], '(%s) %s' % ('ab'[k], CLABS[cv]))
        axd['t%d' % k].tick_params(axis='x', labelrotation=30)
        w = W[W.cv == cv].set_index('term')
        bars(axd['f%d' % k], TERMS, w.loc[TERMS, 'mean'].values, w.loc[TERMS, 'std'].values,
             BLAB, '(%s) %s' % ('cd'[k], CLABS[cv]), LIMF)
        bars(axd['c%d' % k], CTERMS, w.loc[CTERMS, 'mean'].values, w.loc[CTERMS, 'std'].values,
             CLAB, '(%s) %s' % ('ef'[k], CLABS[cv]), LIMC)
    axd['t1'].set_ylabel('')
    tsax, fullax, colax = axd['t0'], axd['f0'], axd['c0']
    title = 'DO budgets, Penn Cove and upper Saratoga Passage'
h, l = tsax.get_legend_handles_labels()
tsax.legend(h, l, ncol=4, fontsize=7, loc='lower left', framealpha=0.8)
h, l = fullax.get_legend_handles_labels()
h2, l2 = colax.get_legend_handles_labels()
fig.legend(h + h2[1:3], l + l2[1:3], loc='outside lower center', ncol=5, fontsize=8)
fig.suptitle('%s, %s; bars: %s to %s mean of 2024 and 2025 (+- std of daily values)'
             % (title, GTAGEX, args.w0, args.w1), fontsize=10)
fig.savefig(out_dir / ('budget_bars_%s.png' % args.cv), dpi=500, bbox_inches='tight', transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
