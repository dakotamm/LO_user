"""
Does near-bed water stay in Penn Cove longer than the deep water above it?

Particle test of the bypass hypothesis from 20261228_do_bottom_chain.py: the
1-3 d subtidal exchange below Z may flush the upper part of the deep layer and
leave the water on the bed behind.

DATA  the pcmap reduce files (20261005_pcmap_reduce.py), 2025, E + F releases,
  226 releases x ~2600 particles seeded through the whole column in every cove
  cell. Each file has the starting position (j0, i0, z0, hab0) and the hourly
  inside-the-cove record of every particle (inside_bits, 14 d).
  "Inside" = inside the cove (pc_cp_m + pc_cp_p + pc_lp_m, landward of pc_lp),
  so the times here are COVE residence times by starting position, not times
  in a layer or a segment.

STARTING CLASSES per segment (from the starting cell, seg_info_dict ji_list)
  near-bed     z0 < -Z and hab0 <= -hab   (bottom -hab m of the deep layer)
  upper deep   z0 < -Z and hab0 >  -hab
  above Z      z0 >= -Z                    (for reference)

METRICS per class, per release
  still(t)     fraction inside the cove at hour t (re-entry counted)
  T_e          first hour still(t) <= 1/e (NaN if never within 14 d)
  exp14        mean hours inside the cove over 14 d [d]
  exit         median first-exit time [d]

Figure: top row = median still(t) over releases in the window (-w0 to -w1),
shading = 25-75th pctl across releases; bottom row = monthly median exp14.
Also writes a CSV of per-release class metrics and prints the window table.

Output: LO_output/DM_outs/20261228_pc_nearbed_residence/

run 20261228_pc_nearbed_residence.py
run 20261228_pc_nearbed_residence.py -Z 15 -hab 3
"""
import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', type=str, default='wb1_t0_xn11abbur00')
parser.add_argument('-Z', type=float, default=10.)
parser.add_argument('-hab', type=float, default=3.)
parser.add_argument('-w0', type=str, default='07-15')
parser.add_argument('-w1', type=str, default='09-15')
args = parser.parse_args()
Ldir = Lfun.Lstart()
in_dir = Ldir['LOo'] / 'DM_outs' / '20261005_pcmap_reduce' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_nearbed_residence'
out_dir.mkdir(parents=True, exist_ok=True)

SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m']
SNAME = dict(pc_cp_m='inner (pc_cp_m)', pc_cp_p='mid (pc_cp_p)', pc_lp_m='outer (pc_lp_m)')
CLS = ['near-bed', 'upper deep', 'above Z']
CCOL = {'near-bed': '#c92a2a', 'upper deep': '#1971c2', 'above Z': '#868e96'}

# -------------------------------------------------------- segment of each cell ---
sid = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p')
SEG_OF = {tuple(ji): s for s in SEGS for ji in sid[s]['ji_list']}

# ------------------------------------------------------------ per release ---
fns = sorted(in_dir.glob('pcmap_3d_*.p'))
rows, curves = [], {}
for fn in fns:
    r = pickle.load(open(fn, 'rb'))
    P, nf = r['P'], r['meta']['nf']
    t0 = pd.Timestamp(r['meta']['t0'])
    inside = np.unpackbits(r['inside_bits'], axis=0)[:nf].astype(bool)
    seg = np.array([SEG_OF.get((a, b), '') for a, b in zip(P.j0, P.i0)])
    deep = P.z0.values < -args.Z
    cls = np.where(~deep, 'above Z', np.where(P.hab0.values <= args.hab, 'near-bed', 'upper deep'))
    for s in SEGS:
        for c in CLS:
            m = (seg == s) & (cls == c)
            if m.sum() < 5:
                continue
            still = inside[:, m].mean(axis=1)
            k = np.nonzero(still <= np.exp(-1))[0]
            curves[(t0, s, c)] = still
            rows.append(dict(t0=t0, seg=s, cls=c, n=int(m.sum()),
                             T_e=k[0] / 24 if len(k) else np.nan,
                             exp14=P.exp_14d_h.values[m].mean() / 24,
                             exit=np.median(P.first_exit_h.values[m]) / 24,
                             hab=P.hab0.values[m].mean(), z=P.z0.values[m].mean(),
                             DO0=P.DO0.values[m].mean()))
D = pd.DataFrame(rows)
D.to_csv(out_dir / ('nearbed_residence_Z%g_hab%g.csv' % (args.Z, args.hab)), index=False)
print('%d releases, %s to %s' % (D.t0.nunique(), D.t0.min().date(), D.t0.max().date()))

# ------------------------------------------------------------- window table ---
yr = D.t0.dt.year.mode()[0]
w0, w1 = pd.Timestamp('%d-%s' % (yr, args.w0)), pd.Timestamp('%d-%s' % (yr, args.w1))
W = D[(D.t0 >= w0) & (D.t0 <= w1)]
print('\nwindow %s to %s (%d releases), medians over releases; Z %g m, near-bed hab <= %g m'
      % (w0.date(), w1.date(), W.t0.nunique(), args.Z, args.hab))
print('%-9s %-11s %5s %6s %6s %7s %7s %6s %6s' % ('seg', 'class', 'n', 'hab', 'z', 'T_e[d]', 'exp14', 'exit', 'DO0'))
for s in SEGS:
    for c in CLS:
        x = W[(W.seg == s) & (W.cls == c)]
        print('%-9s %-11s %5d %6.1f %6.1f %7.2f %7.2f %6.2f %6.2f'
              % (s, c, x.n.median(), x.hab.median(), x.z.median(), x.T_e.median(),
                 x.exp14.median(), x.exit.median(), x.DO0.median()))

# ------------------------------------------------------------------ figure ---
hrs = np.arange(len(next(iter(curves.values())))) / 24
fig, axs = plt.subplots(2, 3, figsize=(9, 5.5), sharey='row')
L = iter('abcdef')
for col, s in enumerate(SEGS):
    ax = axs[0, col]
    for c in CLS:
        keys = [k for k in curves if k[1] == s and k[2] == c and w0 <= k[0] <= w1]
        if not keys:
            continue
        A = np.array([curves[k] for k in keys])
        q25, q50, q75 = np.percentile(A, [25, 50, 75], axis=0)
        ax.fill_between(hrs, q25, q75, color=CCOL[c], alpha=0.2, lw=0)
        ax.plot(hrs, q50, color=CCOL[c], lw=1.5, label=c)
    ax.axhline(np.exp(-1), color='k', lw=0.6, ls=':')
    ax.set_xlim(0, hrs[-1]); ax.set_ylim(0, 1)
    ax.set_xlabel('days since release')
    ax.text(0.97, 0.95, '(%s) %s' % (next(L), SNAME[s]), transform=ax.transAxes,
            ha='right', va='top', fontsize=9)
    ax.grid(color='lightgray', lw=0.5)

    ax = axs[1, col]
    for c in CLS:
        x = D[(D.seg == s) & (D.cls == c)]
        mo = x.groupby(x.t0.dt.month).exp14.median()
        ax.plot(mo.index, mo.values, 'o-', color=CCOL[c], ms=3, lw=1.2, label=c)
    ax.axvspan(w0.month + (w0.day - 1) / 31, w1.month + (w1.day - 1) / 31, color='0.9', zorder=0)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels('JFMAMJJASOND')
    ax.set_xlim(0.5, 12.5)
    ax.text(0.03, 0.95, '(%s)' % next(L), transform=ax.transAxes, ha='left', va='top', fontsize=9)
    ax.grid(color='lightgray', lw=0.5)
axs[0, 0].set_ylabel('fraction still in cove')
axs[1, 0].set_ylabel('days in cove of first 14 d')
axs[1, 0].set_ylim(bottom=0)
h, l = axs[0, 0].get_legend_handles_labels()
lab = {'near-bed': 'near-bed (below %g m, <= %g m above bed)' % (args.Z, args.hab),
       'upper deep': 'upper deep (below %g m, > %g m above bed)' % (args.Z, args.hab),
       'above Z': 'above %g m' % args.Z}
fig.legend(h, [lab[x] for x in l], loc='lower center', ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.04), fontsize=8)
fig.suptitle('Penn Cove residence by starting position, 2025 releases; top row %s to %s'
             % (w0.strftime('%b %d'), w1.strftime('%b %d')), fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / ('nearbed_residence_Z%g_hab%g.png' % (args.Z, args.hab)),
            dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
