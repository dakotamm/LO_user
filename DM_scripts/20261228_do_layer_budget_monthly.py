"""
Monthly DO budgets of FIXED-DEPTH LAYERS for each segment of the Penn Cove source
release area, per m3 so the cove and upper Saratoga compare directly.

Reads the below-Z daily budgets from 20261228_do_zbudget_segments.py. A layer
between two cuts is the difference of the two below-Z budgets, e.g. 10-15 m =
(below 10) - (below 15); the last layer of a segment is simply below its deepest cut.

  physical supply = storage - (photosynthesis + consumption + air-sea + river)
                  = lateral exchange + transport across the layer's top and bottom
                    (lateral and vertical are each large and cancel, so only their
                    sum is shown; it also carries the closure error, which is small:
                    see closure_Z0.png)
  SOD sits in the layer that holds the bottom; air-sea and the river (Whidbey east,
  pc_lp_p, h 6.8 m) only in the top layers.
  per m3 = monthly mean of the term / monthly mean layer volume, in mg/L per day.
  Layers holding < 0.001 km3 in a segment are left out (inner cove 20-30 m holds
  0.0004 km3: a few deep cells where the per-m3 rate is meaningless).

OUTPUT  LO_output/DM_outs/20261228_do_layer_budget_monthly/
    layer_budget_monthly.png   rows = layers, columns = segments, shared y per row
    layer_DO_monthly.png       monthly layer-mean DO, one panel per layer
    layer_budget_monthly.csv, layer_budget_means.csv

RUN on the Mac:
    python 20261228_do_layer_budget_monthly.py
"""

import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun

SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
SLAB = {'pc_cp_m': 'inner cove', 'pc_cp_p': 'mid cove', 'pc_lp_m': 'outer cove',
        'pc_lp_p': 'upper Saratoga'}
SCOL = {'pc_cp_m': '#7a0f3a', 'pc_cp_p': '#d6336c', 'pc_lp_m': '#f08c00',
        'pc_lp_p': '#1c7ed6'}
TCOL = {'phys': '#2a9d8f', 'photo': '#2b8a3e', 'cons_wc': '#f4a6c6', 'SOD': '#c2185b',
        'Air': '#868e96', 'storage': 'k'}
TLAB = {'phys': 'physical supply (lateral + vertical)', 'photo': 'photosynthesis',
        'cons_wc': 'water-column consumption', 'SOD': 'SOD', 'Air': 'air-sea',
        'storage': 'storage'}
VMIN = 1e6                                    # m3: 0.001 km3
MGL = 32 / 1000

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_layer_budget_monthly'
out_dir.mkdir(parents=True, exist_ok=True)

TERMS = ['storage', 'lat', 'riv', 'photo', 'cons_wc', 'SOD', 'Air', 'vert', 'V', 'O2']
rows = []
for sg in SEGS:
    B = pickle.load(open(in_dir / ('daily_' + sg + '.p'), 'rb'))
    Z = sorted(B.keys())
    for k, za in enumerate(Z):
        top = B[za][TERMS]
        if k + 1 < len(Z):
            L = top - B[Z[k + 1]][TERMS]
            name = '%g-%g m' % (za, Z[k + 1])
        else:
            L = top.copy()
            name = '>%g m' % za
        if L.V.mean() < VMIN:
            print('%s %s: %.5f km3, left out' % (sg, name, L.V.mean() / 1e9))
            continue
        L['phys'] = L.lat + L.vert
        L['other'] = L.riv                         # river, shown with physical supply below
        L['phys'] = L.phys + L.riv
        mo = L.resample('MS').mean()
        for t, r in mo.iterrows():
            rec = {'seg': sg, 'layer': name, 'month': t, 'V_km3': r.V / 1e9, 'DO': r.O2 / r.V * MGL}
            for c in ['storage', 'phys', 'photo', 'cons_wc', 'SOD', 'Air']:
                rec[c] = r[c] * 86400 / r.V * MGL      # mg/L O2 per day
            rows.append(rec)
M = pd.DataFrame(rows)
M.to_csv(out_dir / 'layer_budget_monthly.csv', index=False)
LAYERS = list(dict.fromkeys(M.sort_values('layer', key=lambda s: s.str.extract(r'([\d.]+)')[0].astype(float)).layer))

# record and Jul-Sep means (volume weighted: mean term / mean volume, from the monthly table)
def vw(df, c):
    return (df[c] * df.V_km3).sum() / df.V_km3.sum()


mean_rows = []
for (sg, ln), df in M.groupby(['seg', 'layer']):
    for per, sel in [('2024-25', df), ('Jul-Sep', df[df.month.dt.month.isin([7, 8, 9])])]:
        r = {'seg': sg, 'layer': ln, 'period': per, 'V_km3': sel.V_km3.mean(), 'DO': vw(sel, 'DO')}
        for c in ['phys', 'photo', 'cons_wc', 'SOD', 'Air', 'storage']:
            r[c] = vw(sel, c)
        mean_rows.append(r)
T = pd.DataFrame(mean_rows)
T.to_csv(out_dir / 'layer_budget_means.csv', index=False)
for per in ['2024-25', 'Jul-Sep']:
    print('\n%s means per layer [mg/L per day; DO mg/L]' % per)
    t = T[T.period == per].set_index(['layer', 'seg'])
    t = t.reindex(pd.MultiIndex.from_product([LAYERS, SEGS])).dropna(how='all')
    print(t[['V_km3', 'DO', 'phys', 'photo', 'cons_wc', 'SOD', 'Air', 'storage']]
          .to_string(float_format=lambda x: '%7.3f' % x))

# ------------------------------------------------------------------ fig 1: budget grid
SHOW = ['phys', 'photo', 'cons_wc', 'SOD', 'Air', 'storage']
fig, axs = plt.subplots(len(LAYERS), len(SEGS), figsize=(16, 2.3 * len(LAYERS)),
                        sharex=True, sharey='row', layout='constrained')
for r, ln in enumerate(LAYERS):
    for c, sg in enumerate(SEGS):
        ax = axs[r, c]
        d = M[(M.seg == sg) & (M.layer == ln)]
        if len(d) == 0:
            ax.text(0.5, 0.5, 'no water', transform=ax.transAxes, ha='center', va='center',
                    color='0.6')
        for t in SHOW:
            if t == 'Air' and (d.Air == 0).all():
                continue
            ax.plot(d.month + pd.Timedelta(days=14), d[t], color=TCOL[t],
                    lw=1.6 if t in ['phys', 'SOD'] else 1.1, ls='--' if t == 'storage' else '-',
                    label=TLAB[t])
        ax.axhline(0, color='k', lw=0.5)
        ax.grid(True, alpha=0.3)
        if r == 0:
            ax.set_title(SLAB[sg] + ' (' + sg + ')', fontsize=11)
        if c == 0:
            ax.set_ylabel(ln + '\n' + r'mg L$^{-1}$ d$^{-1}$', fontsize=9)
        if r == len(LAYERS) - 1:
            ax.tick_params(axis='x', labelrotation=45)
h_, l_ = [], []
for ax in axs.ravel():
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l_:
            h_.append(hh)
            l_.append(ll)
fig.legend(h_, l_, loc='outside lower center', ncol=6, fontsize=9)
fig.suptitle('Monthly DO budget per m$^3$ of fixed-depth layers (+ = O$_2$ gain), wb1_t0_xn11abbur00',
             fontsize=12)
fig.savefig(out_dir / 'layer_budget_monthly.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 2: layer DO
nc_ = 4
nr = int(np.ceil(len(LAYERS) / nc_))
fig, axs = plt.subplots(nr, nc_, figsize=(15, 3.4 * nr), sharex=True, sharey=True,
                        layout='constrained')
axs = axs.ravel()
for k, ln in enumerate(LAYERS):
    ax = axs[k]
    for sg in SEGS:
        d = M[(M.seg == sg) & (M.layer == ln)]
        if len(d):
            ax.plot(d.month + pd.Timedelta(days=14), d.DO, color=SCOL[sg], lw=1.4, label=SLAB[sg])
    ax.axhline(2, color='#e8000d', lw=0.8, ls='--')
    ax.set_title(ln)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', labelrotation=45)
for ax in axs[len(LAYERS):]:
    ax.axis('off')
axs[0].set_ylabel('layer-mean DO [mg/L]')
axs[0].legend(fontsize=8)
fig.suptitle('Monthly layer-mean DO by fixed-depth layer')
fig.savefig(out_dir / 'layer_DO_monthly.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
