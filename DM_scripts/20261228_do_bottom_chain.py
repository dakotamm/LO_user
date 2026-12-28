"""
Penn Cove bottom water as a flow-through layer: DO budgets BELOW z = -Z (default 10 m)
for each cove segment, from the mouth to the head, and a test of whether the DO
deficit builds up along the path as (net local sink) x (replacement time).

  segments  outer cove pc_lp_m (pc_lj - Long Point), mid cove pc_cp_p (pc_cp - pc_lj),
            inner cove pc_cp_m (west of pc_cp)
  terms     as 20261228_do_budget_bars_layers.py, per segment, below Z:
            In, Out   lateral, through each of the segment's sections, subtidal Eulerian
                      split per face cell (Godin q*f and q*f*O2 per cell, split by the
                      sign of filtered q); + = into the segment
            Adv       W * DO(-Z): W across the cut from the segment's volume budget,
                      DO(-Z) = mean DO of the layers just above and just below
            Mix       residual - Adv (mixing across -Z + estimate and closure errors)
            Photo, Cons (water column), SOD
  test      replacement time  tau = V / Q_sea, Q_sea = net subtidal volume inflow below Z
                      through the segment's SEAWARD section (pc_lp, pc_lj, pc_cp)
            inflow DO  DO_sea = In / Qin at the seaward section (flux weighted)
            net local sink  s = -(Photo + Cons + SOD + Mix)   [mg/L per day]
            predicted  DO_pred = DO_sea - s * tau, vs the layer-mean DO
            (a rough flow-through picture: lateral exchange also returns water both
            ways, and the water leaving upward has the DO at the cut, not the mean)

  exchange  the same test with the GROSS exchange time tau_x = V / (gross subtidal inflow
            through all the segment's sections + downward W), and the flux-weighted DO
            of all that inflow (DOx_in). With the budget closed, DOx_in - DOx_out =
            sink x tau_x almost by construction (well-mixed box, Qin ~ Qout); the test is
            whether the LAYER-MEAN DO equals the DO it exports (DOx_out), i.e. whether
            local sink x exchange time explains the layer's offset from its sources.
            Gross per-cell subtidal inflow also counts the cove's own water returning,
            so tau_x is a lower bound.

  window    Jul 15 - Sep 15 of 2024 and 2025 (default); bars +- std of daily values

OUTPUT  LO_output/DM_outs/20261228_do_bottom_chain/bottom_chain_Z<Z>.png, .csv

RUN on the Mac:
    python 20261228_do_bottom_chain.py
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
parser.add_argument('-Z', type=float, default=10.0)
parser.add_argument('-w0', type=str, default='07-15')
parser.add_argument('-w1', type=str, default='09-15')
args = parser.parse_args()

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
Z = args.Z
SEGS = ['pc_lp_m', 'pc_cp_p', 'pc_cp_m']                  # mouth -> head
SLAB = {'pc_lp_m': 'Outer cove', 'pc_cp_p': 'Mid cove', 'pc_cp_m': 'Inner cove'}
SEA = {'pc_lp_m': 'pc_lp', 'pc_cp_p': 'pc_lj', 'pc_cp_m': 'pc_cp'}   # seaward section
MGL = 32 / 1000
TERMS = ['storage', 'In', 'Out', 'Adv', 'Mix', 'Photo', 'Cons', 'SOD']
BLAB = {'storage': r'$\frac{d}{dt}$DO', 'In': 'Inflow', 'Out': 'Outflow',
        'Adv': 'Advection across %g m' % Z, 'Mix': 'Mixing + error', 'Photo': 'Photo',
        'Cons': 'Cons (water column)', 'SOD': 'SOD'}
COL = {'storage': 'k', 'In': '#1f3b73', 'Out': '#94b6ee', 'Adv': '#2a9d8f', 'Mix': '#9bd3cb',
       'Photo': '#6b1a3a', 'Cons': '#ebb5d0', 'SOD': '#c2185b', 'phys': '#4a74c9', 'NEM': '#d0609a'}
CTERMS = ['storage', 'phys', 'NEM']
CLAB = {'storage': r'$\frac{d}{dt}$DO', 'phys': 'Physical Resupply (In + Out + Adv + Mix)',
        'NEM': 'NEM (Photo + Cons + SOD)'}

Ldir = Lfun.Lstart(gridname='wb1')
bud_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_zbudget_segments'
ex_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('extractions_avg_' + DSTR)
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_bottom_chain'
out_dir.mkdir(parents=True, exist_ok=True)
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))

# ------------------------------------------------------------------ lateral flux below Z per section
LAT = {}


def lat_below(sect):
    """daily (12:30) subtidal Eulerian split below Z at a section, in its + q direction:
    Fp/Fm = O2 flux of + q / - q face cells [mmol/s], Qp/Qm = their volume flux [m3/s]"""
    if sect in LAT:
        return LAT[sect]
    ex = xr.open_dataset(ex_dir / (sect + '.nc'))
    th = pd.to_datetime(ex.time.values)
    q = ex.q.values.astype(float)
    ox = ex.oxygen.values.astype(float)
    DZ = ex.DZ.values.astype(float)
    zw = -ex.h.values[None, None, :] + np.concatenate(
        [np.zeros((len(th), 1, DZ.shape[2])), np.cumsum(DZ, axis=1)], axis=1)
    ex.close()
    f = np.clip((-Z - zw[:, :-1, :]) / DZ, 0, 1)
    pos = np.nonzero((th.hour == 12) & (th.minute == 30))[0]
    qf = np.nan_to_num(q * f)
    Q = zfun.lowpass(qf, f='godin')[pos]
    F = zfun.lowpass(qf * np.nan_to_num(ox), f='godin')[pos]
    LAT[sect] = pd.DataFrame({'Fp': np.where(Q > 0, F, 0).sum(axis=(1, 2)),
                              'Fm': np.where(Q < 0, F, 0).sum(axis=(1, 2)),
                              'Qp': np.where(Q > 0, Q, 0).sum(axis=(1, 2)),
                              'Qm': np.where(Q < 0, Q, 0).sum(axis=(1, 2))}, index=th[pos])
    print('  section %s read' % sect)
    return LAT[sect]


def inward(sect, side):
    """In / Out / Qin / Qout below Z into the segment on `side` of the section"""
    t = lat_below(sect)
    if side == 'p':                                        # + q is inward
        return pd.DataFrame({'In': t.Fp, 'Out': t.Fm, 'Qin': t.Qp, 'Qout': t.Qm})
    return pd.DataFrame({'In': -t.Fm, 'Out': -t.Fp, 'Qin': -t.Qm, 'Qout': -t.Qp})


# ------------------------------------------------------------------ bottom-layer budgets per segment
BCOLS = ['storage', 'photo', 'cons_wc', 'SOD', 'riv', 'lat', 'V', 'O2', 'W']
D, SEAQ = {}, {}
for sg in SEGS:
    P = pickle.load(open(bud_dir / ('daily_' + sg + '.p'), 'rb'))
    ZL = sorted(P.keys())
    ka = ZL.index(Z)
    Za, Zb = ZL[ka - 1], ZL[ka + 1]
    b = P[Z][BCOLS]
    DOcut = 0.5 * ((P[Za].O2 - P[Z].O2) / (P[Za].V - P[Z].V)
                   + (P[Z].O2 - P[Zb].O2) / (P[Z].V - P[Zb].V).where(P[Z].V - P[Zb].V > 1e3))
    DOcut = DOcut.fillna((P[Za].O2 - P[Z].O2) / (P[Za].V - P[Z].V))   # no water below Zb: use above
    b = b.assign(Adv=b.W * DOcut, DOcut=DOcut)
    lat = 0
    for sn in sid[sg]['sns_list']:
        lat = lat + inward(sn[:-2], sn[-1])
        if sn[:-2] == SEA[sg]:
            SEAQ[sg] = inward(sn[:-2], sn[-1])
    tday = lat.index
    if b.index.isin(tday).sum() > 0.9 * len(b):
        bb, clock = b.reindex(tday), 'Godin, daily 12:30'
    else:
        bb = b.reindex(tday.floor('D'), method='nearest', tolerance=pd.Timedelta(hours=13)).set_axis(tday)
        clock = 'PREVIEW: budget on the 48-h triangle clock'
    d = pd.DataFrame({'storage': bb.storage, 'In': lat.In, 'Out': lat.Out, 'Adv': bb.Adv,
                      'Photo': bb.photo, 'Cons': bb.cons_wc, 'SOD': bb.SOD, 'riv': bb.riv,
                      'lat': bb.lat, 'V': bb.V, 'O2': bb.O2, 'W': bb.W, 'DOcut': bb.DOcut,
                      'Qin': lat.Qin, 'Qout': lat.Qout}, index=tday).dropna()
    d['Mix'] = d.storage - d[['In', 'Out', 'Adv', 'Photo', 'Cons', 'SOD', 'riv']].sum(axis=1)
    d['DO'] = d.O2 / d.V * MGL
    D[sg] = d
    print('%s (%s) %s: In + Out vs direct lateral r %.3f, mean diff %.1f kmol/d; V %.4f km3'
          % (sg, SLAB[sg], clock, np.corrcoef(d.In + d.Out, d.lat)[0, 1],
             (d.In + d.Out - d.lat).mean() * 86400 / 1e6, d.V.mean() / 1e9))

# ------------------------------------------------------------------ window means and the chain test
md = lambda ix: ix.strftime('%m-%d')
rows, chain = [], []
for sg in SEGS:
    d = D[sg]
    w = d[(md(d.index) >= args.w0) & (md(d.index) <= args.w1)]
    x = w[TERMS].mul(86400 * MGL / w.V, axis=0)
    x['phys'] = x.In + x.Out + x.Adv + x.Mix
    x['NEM'] = x.Photo + x.Cons + x.SOD
    for c in TERMS + ['phys', 'NEM']:
        rows.append({'seg': sg, 'term': c, 'mean': x[c].mean(), 'std': x[c].std()})
    s = SEAQ[sg].reindex(w.index)
    Qsea = (s.Qin + s.Qout).mean()                          # net inflow below Z, seaward section
    DOsea = s.In.sum() / s.Qin.sum() * MGL
    tau = w.V.mean() / Qsea / 86400 if Qsea > 5 else np.nan   # no net through-flow: tau undefined
    sink = -(x.Photo + x.Cons + x.SOD + x.Mix).mean()
    chain.append({'seg': sg, 'V_km3': w.V.mean() / 1e9, 'Q_sea_m3s': Qsea, 'tau_d': tau,
                  'Qup_m3s': -w.W.mean(), 'DO_sea': DOsea, 'DO_layer': w.DO.mean(),
                  'sink_mgL_d': sink, 'deficit_pred': sink * tau, 'deficit_obs': DOsea - w.DO.mean(),
                  'DO_pred': DOsea - sink * tau})
    # exchange version: every subtidal inflow path (all sections + downward W), gross
    Wd, Wu = w.W.clip(lower=0), (-w.W).clip(lower=0)
    Qx_in = w.Qin + Wd                                      # m3/s into the layer
    Fx_in = w.In + Wd * w.DOcut                             # mmol/s
    Qx_out = -w.Qout + Wu
    Fx_out = -w.Out + Wu * w.DOcut
    tau_x = (w.V / Qx_in).mean() / 86400
    DOx_in = Fx_in.sum() / Qx_in.sum() * MGL
    DOx_out = Fx_out.sum() / Qx_out.sum() * MGL
    chain[-1].update({'Qx_in_m3s': Qx_in.mean(), 'tau_x_d': tau_x, 'DOx_in': DOx_in, 'DOx_out': DOx_out,
                      'defx_pred': sink * tau_x, 'defx_obs_layer': DOx_in - w.DO.mean(),
                      'defx_obs_out': DOx_in - DOx_out, 'DOx_pred': DOx_in - sink * tau_x})
W = pd.DataFrame(rows)
C = pd.DataFrame(chain).set_index('seg')
W.to_csv(out_dir / ('bottom_chain_Z%g_terms.csv' % Z), index=False)
C.to_csv(out_dir / ('bottom_chain_Z%g.csv' % Z))
print('\nwindow %s to %s, below %g m, mg/L per day' % (args.w0, args.w1, Z))
print(W.pivot(index='term', columns='seg', values='mean').reindex(TERMS + ['phys', 'NEM'])[SEGS]
      .to_string(float_format=lambda v: '%7.3f' % v))
print('\nCHAIN (mouth -> head)')
print(C.to_string(float_format=lambda v: '%8.3f' % v))


# ------------------------------------------------------------------ figure
def bars(ax, names, mean, std, labels, letter, lim):
    xx = np.arange(len(names))
    ax.bar(xx, mean, width=0.9, color=[COL[n] for n in names], label=[labels[n] for n in names])
    ax.axhline(0, color='0.5', lw=0.8, ls='--')
    ax.set_ylim(-lim, lim)
    for xi, m, sd in zip(xx, mean, std):
        ax.text(xi, -0.06 * lim if m >= 0 else 0.06 * lim,
                '%.2f\n$\\pm$%.2f' % (round(m, 2) + 0.0, round(sd, 2) + 0.0), ha='center',
                va='top' if m >= 0 else 'bottom', fontsize=6)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.text(0.03, 0.96, letter, transform=ax.transAxes, fontweight='bold', va='top', fontsize=8.5)


LIMF = 1.9 * W[W.term.isin(TERMS)]['mean'].abs().max()
LIMC = 1.9 * W[W.term.isin(CTERMS)]['mean'].abs().max()
mosaic = [['t0', 't1', 't2'], ['f0', 'f1', 'f2'], ['c0', 'c1', 'c2'], ['k', 'k', 'k'], ['x', 'x', 'x']]
fig, axd = plt.subplot_mosaic(mosaic, figsize=(9, 13.5), layout='constrained',
                              gridspec_kw={'height_ratios': [1, 1, 0.8, 1, 1]})
L = iter('abcdefghijk')
for k, sg in enumerate(SEGS):
    d = D[sg]
    ax = axd['t%d' % k]
    for c in TERMS:
        ax.plot(d.index, d[c] / 1e6, color=COL[c], lw=1.2 if c in ['In', 'Out', 'Adv'] else 0.9)
    for yr in sorted(set(d.index.year)):
        for m_ in (args.w0, args.w1):
            ax.axvline(pd.Timestamp('%d-%s' % (yr, m_)), color='k', lw=0.6)
    ax.axhline(0, color='0.5', lw=0.5)
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.set_xlim(d.index[0], d.index[-1])
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator([1, 7]))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m'))
    ax.tick_params(axis='x', labelrotation=30, labelsize=7)
    ax.text(0.03, 0.96, '(%s) %s below %g m\nwindow DO %.1f mg/L' % (next(L), SLAB[sg], Z, C.loc[sg, 'DO_layer']),
            transform=ax.transAxes, fontweight='bold', va='top', fontsize=8,
            bbox=dict(fc='w', ec='none', alpha=0.7))
    w_ = W[W.seg == sg].set_index('term')
    bars(axd['f%d' % k], TERMS, w_.loc[TERMS, 'mean'].values, w_.loc[TERMS, 'std'].values, BLAB,
         '(%s) %s' % (next(L), SLAB[sg]), LIMF)
    bars(axd['c%d' % k], CTERMS, w_.loc[CTERMS, 'mean'].values, w_.loc[CTERMS, 'std'].values, CLAB,
         '(%s) %s' % (next(L), SLAB[sg]), LIMC)
axd['t0'].set_ylabel('DO transport\n[kmol O$_2$ s$^{-1}$]')
axd['f0'].set_ylabel('mg L$^{-1}$ d$^{-1}$')
axd['c0'].set_ylabel('mg L$^{-1}$ d$^{-1}$')
# chain panel: DO along the path, observed vs flow-through prediction
ax = axd['k']
xx = np.arange(len(SEGS))
ax.plot(xx - 0.15, C.DO_sea, 'o', color='#1f3b73', ms=7, label='inflow DO at the seaward section (below %g m)' % Z)
ax.plot(xx, C.DO_layer, 's', color='k', ms=8, label='layer-mean DO (model)')
ax.plot(xx + 0.15, C.DO_pred, 'D', color='#e3832f', ms=7, label='inflow DO $-$ net sink $\\times$ $\\tau$')
for xi, sg in zip(xx, SEGS):
    ax.annotate('', xy=(xi + 0.15, C.loc[sg, 'DO_pred']), xytext=(xi - 0.15, C.loc[sg, 'DO_sea']),
                arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
    ax.text(xi, np.nanmin(list(C.DO_pred) + list(C.DO_layer)) - 0.6,
            '$\\tau$ %.1f d, sink %.2f mg/L/d\nnet Q in %.0f m$^3$/s, up %.0f m$^3$/s'
            % (C.loc[sg, 'tau_d'], C.loc[sg, 'sink_mgL_d'], C.loc[sg, 'Q_sea_m3s'], C.loc[sg, 'Qup_m3s']),
            ha='center', va='top', fontsize=7)
ax.set_xticks(xx, ['%s\n(%s from %s)' % (SLAB[s], s, SEA[s]) for s in SEGS], fontsize=8)
ax.set_ylim(np.nanmin(list(C.DO_pred) + list(C.DO_layer)) - 1.6, max(C.DO_sea.max(), C.DO_layer.max()) + 0.6)
ax.set_xlim(-0.5, len(SEGS) - 0.5)
ax.set_ylabel('DO below %g m [mg L$^{-1}$]' % Z)
ax.grid(color='lightgray', linestyle='--', alpha=0.5)
ax.legend(fontsize=7.5, loc='upper right')
ax.text(0.01, 0.96, '(%s) Mouth $\\rightarrow$ head: flow-through test' % next(L), transform=ax.transAxes,
        fontweight='bold', va='top', fontsize=8.5)
# exchange panel
ax = axd['x']
ax.plot(xx - 0.15, C.DOx_in, 'o', color='#6a3d9a', ms=7, label='DO of all inflow (lateral + downward), flux weighted')
ax.plot(xx, C.DO_layer, 's', color='k', ms=8, label='layer-mean DO (model)')
ax.plot(xx + 0.08, C.DOx_out, 'v', color='#94b6ee', ms=7, label='DO of all outflow, flux weighted')
ax.plot(xx + 0.2, C.DOx_pred, 'D', color='#e3832f', ms=7, label='inflow DO $-$ net sink $\\times$ $\\tau_x$')
for xi, sg in zip(xx, SEGS):
    ax.annotate('', xy=(xi + 0.2, C.loc[sg, 'DOx_pred']), xytext=(xi - 0.15, C.loc[sg, 'DOx_in']),
                arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
lo = np.nanmin(list(C.DOx_pred) + list(C.DO_layer))
for xi, sg in zip(xx, SEGS):
    ax.text(xi, lo - 0.25, '$\\tau_x$ %.1f d (gross inflow %.0f m$^3$/s), sink %.2f mg/L/d'
            % (C.loc[sg, 'tau_x_d'], C.loc[sg, 'Qx_in_m3s'], C.loc[sg, 'sink_mgL_d']),
            ha='center', va='top', fontsize=7)
ax.set_xticks(xx, [SLAB[s] for s in SEGS], fontsize=8)
ax.set_ylim(lo - 0.9, max(C.DOx_in.max(), C.DO_layer.max()) + 0.7)
ax.set_xlim(-0.5, len(SEGS) - 0.5)
ax.set_ylabel('DO below %g m [mg L$^{-1}$]' % Z)
ax.grid(color='lightgray', linestyle='--', alpha=0.5)
ax.legend(fontsize=7, loc='upper right')
ax.text(0.01, 0.96, '(%s) Exchange test: gross exchange time' % next(L), transform=ax.transAxes,
        fontweight='bold', va='top', fontsize=8.5)
h, l = axd['f0'].get_legend_handles_labels()
h2, l2 = axd['c0'].get_legend_handles_labels()
fig.legend(h + h2[1:], l + l2[1:], loc='outside lower center', ncol=4, fontsize=7.5)
fig.suptitle('Penn Cove bottom water below %g m, mouth to head, %s; window %s to %s of 2024 and 2025'
             % (Z, GTAGEX, args.w0, args.w1), fontsize=9.5)
fig.savefig(out_dir / ('bottom_chain_Z%g.png' % Z), dpi=500, bbox_inches='tight', transparent=True)
plt.close(fig)
print('\nsaved to ' + str(out_dir))
