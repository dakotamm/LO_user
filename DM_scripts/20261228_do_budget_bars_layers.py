"""
DO budget of Penn Cove west of Long Point (pc_cp_m + pc_cp_p + pc_lp_m) split at a
fixed depth, drawn like budget_bars (20261228_do_budget_bars_segments.py): the layer
above z = -Z next to the layer below it, to see whether the cove's surface
production reaches its bottom water.

    d/dt int DO dV = In + Out + Vertical + Photo + Cons(wc) + SOD [+ AirSea, top only]

  layers    top = 0 to Z m (whole column minus below Z), bottom = below Z (default 10 m),
            fixed geopotential cut as in 20261228_do_zbudget_segments.py
  In, Out   lateral O2 transport through pc_lp in that layer, subtidal Eulerian split:
            q * f and q * f * O2 (f = fraction of each face cell in the layer) are
            Godin filtered PER FACE CELL, then split by the sign of filtered q (into
            the cove = - q, the cove is on the minus side of pc_lp). TEF classes are
            salinity, not depth, so they cannot be cut at Z; this split is larger
            than the TEF one (gross, not net; see pc_Q_three_methods) and the two
            in/out pairs are not comparable. Their sum (net lateral) is the same.
  Adv       advection across z = -Z: W * DO(-Z), W = net volume transport across the cut
            from the layer volume budget (dV/dt - Q_lat; checked against the area
            integral of w from the pc_cove box, 20261228_pc_w_map.py: 108 vs 105 m3/s
            upward Jul-Sep), DO(-Z) = mean of the layer DO just above and just below
            the cut (approximate; daily W x daily DO misses their covariance)
  Mix       residual - Adv: mixing across z = -Z plus the error of the Adv estimate
            and the whole-cove closure error
  Photo, Cons (nitrification + remineralization), SOD (in the layer that holds the
            bottom; shallow cells put some SOD in the top layer), AirSea (top only),
            from the daily segment budgets (20261228_do_zbudget_segments.py)

  Bars      mean over the window (default Jul 15 - Sep 15) of both years, mg/L per day
            = term / layer volume; +- = std of the daily values. Each bar row shares
            one y-axis. Collapsed: physical resupply = In + Out + Vertical,
            NEM = Photo + Cons + SOD.

OUTPUT  LO_output/DM_outs/20261228_do_budget_bars_layers/budget_bars_cove_Z<Z>.png, .csv

RUN on the Mac:
    python 20261228_do_budget_bars_layers.py
    python 20261228_do_budget_bars_layers.py -Z 15
"""

import argparse
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

parser = argparse.ArgumentParser()
parser.add_argument('-Z', type=float, default=10.0)       # one of the budget Z levels
parser.add_argument('-w0', type=str, default='07-15')
parser.add_argument('-w1', type=str, default='09-15')
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m']
SECT, SGN = 'pc_lp', -1.0                                  # cove is on the minus side of pc_lp
MGL = 32 / 1000
Z = args.Z
LAY = {'top': '0-%g m' % Z, 'bot': 'below %g m' % Z}
TERMS = ['storage', 'In', 'Out', 'Adv', 'Mix', 'Photo', 'Cons', 'SOD', 'AirSea']
TLAB = {'storage': r'$\frac{d}{dt}\int_V$DO dV', 'In': 'In', 'Out': 'Out',
        'Adv': 'Advection across %g m' % Z, 'Mix': 'Mixing + error', 'Photo': 'Photo', 'Cons': 'Cons (water column)',
        'SOD': 'SOD', 'AirSea': 'AirSea'}
BLAB = dict(TLAB, storage=r'$\frac{d}{dt}$DO', In='Inflow', Out='Outflow')
COL = {'storage': 'k', 'In': '#1f3b73', 'Out': '#94b6ee', 'Adv': '#2a9d8f', 'Mix': '#9bd3cb',
       'Photo': '#6b1a3a',
       'Cons': '#ebb5d0', 'SOD': '#c2185b', 'AirSea': '#2e5320',
       'phys': '#4a74c9', 'NEM': '#d0609a'}
CTERMS = ['storage', 'phys', 'NEM', 'AirSea']
CLAB = {'storage': r'$\frac{d}{dt}$DO', 'phys': 'Physical Resupply (In + Out + Adv + Mix)',
        'NEM': 'NEM (Photo + Cons + SOD)', 'AirSea': 'AirSea'}

Ldir = Lfun.Lstart(gridname='wb1')
bud_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments'
ex_fn = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('extractions_avg_' + DSTR) / (SECT + '.nc')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_budget_bars_layers'
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ lateral in / out per layer at pc_lp
ex = xr.open_dataset(ex_fn)
th = pd.to_datetime(ex.time.values)
q = SGN * ex.q.values.astype(float)                        # (t, z, p) m3/s into the cove
ox = ex.oxygen.values.astype(float)
DZ = ex.DZ.values.astype(float)
zw = -ex.h.values[None, None, :] + np.concatenate(
    [np.zeros((len(th), 1, DZ.shape[2])), np.cumsum(DZ, axis=1)], axis=1)
ex.close()
fbot = np.clip((-Z - zw[:, :-1, :]) / DZ, 0, 1)            # fraction of each face cell below -Z
pos = np.nonzero((th.hour == 12) & (th.minute == 30))[0]   # daily samples on the bulk/Godin clock
tday = th[pos]
LATQ = {}
for ly, f in (('bot', fbot), ('top', 1 - fbot)):
    qf = np.nan_to_num(q * f)
    Q = zfun.lowpass(qf, f='godin')[pos]                    # (day, z, p) subtidal q per cell
    F = zfun.lowpass(qf * np.nan_to_num(ox), f='godin')[pos]
    LATQ[ly] = pd.DataFrame({'In': np.where(Q > 0, F, 0).sum(axis=(1, 2)),
                             'Out': np.where(Q < 0, F, 0).sum(axis=(1, 2)),
                             'Qin': np.where(Q > 0, Q, 0).sum(axis=(1, 2))}, index=tday)
print('pc_lp lateral, subtidal Eulerian split per face cell (%d faces)' % q.shape[2])

# ------------------------------------------------------------------ layer budgets [mmol/s]
BCOLS = ['storage', 'photo', 'cons_wc', 'SOD', 'Air', 'riv', 'lat', 'V', 'O2', 'W']
ZL = sorted(pickle.load(open(bud_dir / 'daily_pc_cp_m.p', 'rb')).keys())
ka = ZL.index(Z)
Za, Zb = ZL[ka - 1], ZL[ka + 1]                            # neighbouring cuts, for DO at z = -Z
B = {z: sum(pickle.load(open(bud_dir / ('daily_' + sg + '.p'), 'rb'))[z][BCOLS] for sg in SEGS)
     for z in (0.0, Za, Z, Zb)}
lay = {'bot': B[Z], 'top': B[0.0] - B[Z]}
# DO at z = -Z: mean of the layer DO just above (Za-Z) and just below (Z-Zb) [mmol/m3]
DOcut = 0.5 * ((B[Za].O2 - B[Z].O2) / (B[Za].V - B[Z].V) + (B[Z].O2 - B[Zb].O2) / (B[Z].V - B[Zb].V))
ADV = B[Z].W * DOcut                                       # mmol/s into the bottom layer (W + = down)
print('DO at z = -%g m from the %g-%g and %g-%g m layers; net W %.1f m3/s (+ down)'
      % (Z, Za, Z, Z, Zb, B[Z].W.mean()))
D = {}
for ly, b in lay.items():
    if b.index.isin(tday).sum() > 0.9 * len(b):
        bb = b.reindex(tday)
        clock = 'Godin, daily 12:30'
    else:
        bb = b.reindex(tday.floor('D'), method='nearest', tolerance=pd.Timedelta(hours=13))
        bb.index = tday
        clock = 'PREVIEW: budget on the 48-h triangle clock, matched to the 12:30 samples'
    L = LATQ[ly]
    adv = (ADV if ly == 'bot' else -ADV).reindex(bb.index) if clock.startswith('Godin') else \
        (ADV if ly == 'bot' else -ADV).reindex(tday.floor('D'), method='nearest',
                                               tolerance=pd.Timedelta(hours=13)).set_axis(tday)
    d = pd.DataFrame({'storage': bb.storage, 'In': L.In, 'Out': L.Out, 'Photo': bb.photo,
                      'Cons': bb.cons_wc, 'SOD': bb.SOD, 'AirSea': bb.Air, 'riv': bb.riv,
                      'lat': bb.lat, 'V': bb.V, 'O2': bb.O2, 'Qin': L.Qin, 'Adv': adv},
                     index=tday).dropna()
    vert = d.storage - d[['In', 'Out', 'Photo', 'Cons', 'SOD', 'AirSea', 'riv']].sum(axis=1)
    d['Mix'] = vert - d.Adv                                 # mixing across -Z + closure error
    d['DO'] = d.O2 / d.V * MGL
    D[ly] = d
    K = 86400 / 1e6
    print('%s (%s) %s\n   In + Out vs direct lateral: r %.4f, mean diff %.1f kmol/d; mean In %.0f Out %.0f '
          'kmol/d, Qin %.0f m3/s; V %.4f km3'
          % (ly, LAY[ly], clock, np.corrcoef(d.In + d.Out, d.lat)[0, 1], (d.In + d.Out - d.lat).mean() * K,
             d.In.mean() * K, d.Out.mean() * K, d.Qin.mean(), d.V.mean() / 1e9))

# ------------------------------------------------------------------ window means, mg/L per day
md = lambda s: s.dt.strftime('%m-%d')
rows = []
for ly, d in D.items():
    w = d[(md(d.index.to_series()) >= args.w0) & (md(d.index.to_series()) <= args.w1)]
    x = w[TERMS].mul(86400 * MGL / w.V, axis=0)
    x['phys'] = x.In + x.Out + x.Adv + x.Mix
    x['NEM'] = x.Photo + x.Cons + x.SOD
    for c in TERMS + ['phys', 'NEM']:
        rows.append({'layer': ly, 'term': c, 'mean': x[c].mean(), 'std': x[c].std(), 'ndays': len(x)})
    rows.append({'layer': ly, 'term': 'DO_mgL', 'mean': w.DO.mean(), 'std': w.DO.std(), 'ndays': len(w)})
W = pd.DataFrame(rows)
W.to_csv(out_dir / ('budget_bars_cove_Z%g.csv' % Z), index=False)
print('\nwindow %s to %s, mg/L per day' % (args.w0, args.w1))
print(W.pivot(index='term', columns='layer', values='mean')
      .reindex(TERMS + ['phys', 'NEM', 'DO_mgL'])[['top', 'bot']].to_string(float_format=lambda v: '%7.3f' % v))


# ------------------------------------------------------------------ figure
def bars(ax, names, mean, std, labels, letter, lim):
    x = np.arange(len(names))
    ax.bar(x, mean, width=0.9, color=[COL[n] for n in names], label=[labels[n] for n in names])
    ax.axhline(0, color='0.5', lw=0.8, ls='--')
    ax.set_ylim(-lim, lim)
    for xi, m, s in zip(x, mean, std):
        txt = '%.2f\n$\\pm$%.2f' % (round(m, 2) + 0.0, round(s, 2) + 0.0)
        ax.text(xi, -0.06 * lim if m >= 0 else 0.06 * lim, txt, ha='center',
                va='top' if m >= 0 else 'bottom', fontsize=7)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel('mg L$^{-1}$ d$^{-1}$')
    ax.text(0.02, 0.95, letter, transform=ax.transAxes, fontweight='bold', va='top', fontsize=9)


def lim(names):
    return 1.9 * W[W.term.isin(names)]['mean'].abs().max()


LIMF, LIMC = lim(TERMS), lim(CTERMS)
fig, axd = plt.subplot_mosaic([['t0', 't1'], ['f0', 'f1'], ['c0', 'c1']], figsize=(9, 9.5),
                              layout='constrained', gridspec_kw={'height_ratios': [1.2, 1, 1]})
for k, ly in enumerate(['top', 'bot']):
    d = D[ly]
    w = W[W.layer == ly].set_index('term')
    name = 'Penn Cove %s (window DO %.1f mg/L)' % (LAY[ly], w.loc['DO_mgL', 'mean'])
    ax = axd['t%d' % k]
    for c in TERMS:
        if c == 'AirSea' and ly == 'bot':
            continue
        ax.plot(d.index, d[c] / 1e6, color=COL[c], lw=1.4 if c in ['In', 'Out', 'Adv', 'storage'] else 1.0,
                label=TLAB[c])
    for yr in sorted(set(d.index.year)):
        for md_ in (args.w0, args.w1):
            ax.axvline(pd.Timestamp('%d-%s' % (yr, md_)), color='k', lw=0.8)
    ax.axhline(0, color='0.5', lw=0.5)
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.set_xlim(d.index[0], d.index[-1])
    ax.tick_params(axis='x', labelrotation=30)
    ax.set_ylabel('DO transport\n[kmol O$_2$ s$^{-1}$]' if k == 0 else '')
    ax.text(0.02, 0.95, '(%s) %s' % ('ab'[k], name), transform=ax.transAxes, fontweight='bold',
            va='top', fontsize=8.5, bbox=dict(fc='w', ec='none', alpha=0.7))
    bars(axd['f%d' % k], TERMS, w.loc[TERMS, 'mean'].values, w.loc[TERMS, 'std'].values, BLAB,
         '(%s) Penn Cove %s' % ('cd'[k], LAY[ly]), LIMF)
    bars(axd['c%d' % k], CTERMS, w.loc[CTERMS, 'mean'].values, w.loc[CTERMS, 'std'].values, CLAB,
         '(%s) Penn Cove %s' % ('ef'[k], LAY[ly]), LIMC)
# time-series colours are the same as the bars: one legend at the bottom serves both
h, l = axd['f0'].get_legend_handles_labels()
h2, l2 = axd['c0'].get_legend_handles_labels()
fig.legend(h + h2[1:3], l + l2[1:3], loc='outside lower center', ncol=4, fontsize=8)
fig.suptitle('DO budget of Penn Cove west of Long Point above and below %g m, %s; bars: %s to %s mean '
             'of 2024 and 2025 (+- std of daily values)' % (Z, GTAGEX, args.w0, args.w1), fontsize=9)
fig.savefig(out_dir / ('budget_bars_cove_Z%g.png' % Z), dpi=500, bbox_inches='tight', transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
