"""
Is the DO consumption rate the same across the Penn Cove source-particle release
area (Penn Cove + upper Saratoga)? Compared at THE SAME DEPTHS.

Reads the per-cell daily output of 20261224_do_rate_maps.py (fennel.h terms below
fixed z = -Z, recomputed offline; verified identical to the pc_lj step-2 terms).

CONSUMPTION (shown positive = O2 loss) = nitrification + water-column
remineralization + SOD. Fixed-depth layers come from differences of the below-Z
totals, e.g. 10-15 m = (below 10) - (below 15). SOD belongs to the layer that holds
the bottom, so in a layer it only counts in the columns whose bottom lies inside it.
Per-m3 rate of a group of cells = sum(rate * area) / sum(layer thickness * area),
i.e. volume weighted, and the same for a month (sums over the days).
UNITS  per-volume rates in mg/L O2 per day (1 mmol m-3 = 0.032 mg/L); per-area
rates (whole column per m2, SOD) in g O2 m-2 d-1.
Layers holding < 0.001 km3 in a segment are left out (inner cove 20-30 m, 0.0002 km3).

Groups, inner cove to Saratoga (tef2 wb1_pc1 segments; the pcsrc 'spu' region is
cell-for-cell pc_lp_p):
    pc_cp_m  inner cove (west of pc_cp)
    pc_cp_p  mid cove (pc_cp to pc_lj)
    pc_lp_m  outer cove (pc_lj to pc_lp, the mouth)
    pc_lp_p  upper Saratoga

FIGURES  LO_output/DM_outs/20261228_do_rate_compare/
    rate_by_layer_monthly.png  monthly per-m3 consumption, one panel per layer,
                               per segment water column (solid) and SOD (dashed)
    rate_by_layer_mean.png     2024-25 mean and Jul-Sep mean per layer and segment,
                               split into water column vs SOD
    maps_seasonal.png          per-cell seasonal maps: whole-column consumption per m2
                               and per m3, water-column consumption per m3 in 0-5 m and
                               10-15 m, and SOD per m2; log colour scale per column
                               spanning all seasons; pale blue = no 10-15 m layer
    rate_by_layer.csv          the numbers behind the first two figures

RUN on the Mac:
    python 20261228_do_rate_compare.py
"""

import argparse
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', type=str, default='wb1_t0_xn11abbur00')
parser.add_argument('-fn', type=str, default='do_rate_maps_cove-spu_2024.01.01_2025.12.31.nc')
args = parser.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
in_fn = Ldir['LOo'] / 'DM_outs' / '20261224_do_rate_maps' / args.gtagex / args.fn
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_rate_compare'
out_dir.mkdir(parents=True, exist_ok=True)

SEGS = ['pc_cp_m', 'pc_cp_p', 'pc_lp_m', 'pc_lp_p']
SLAB = {'pc_cp_m': 'inner cove', 'pc_cp_p': 'mid cove', 'pc_lp_m': 'outer cove',
        'pc_lp_p': 'upper Saratoga'}
SCOL = {'pc_cp_m': '#7a0f3a', 'pc_cp_p': '#d6336c', 'pc_lp_m': '#f08c00',
        'pc_lp_p': '#1c7ed6'}
VMIN_KM3 = 0.001
MG = 32 / 1000                                   # mmol O2 m-3 -> mg/L; mmol m-2 -> g m-2
SEASONS = {'Jan-Mar': [1, 2, 3], 'Apr-Jun': [4, 5, 6], 'Jul-Sep': [7, 8, 9],
           'Oct-Dec': [10, 11, 12]}

# ------------------------------------------------------------------ load
ds = xr.open_dataset(in_fn)
Z = ds.Z.values
nZ = len(Z)
A = ds.area.values
h = ds.h.values
seg = ds.seg.values.astype(object)
seg[seg == ''] = 'pc_lp_p'                       # spu == pc_lp_p (checked 2026-12-24)
days = pd.to_datetime(ds.day.values)
wc = (ds.Nit + ds.Rem).values                    # (day, Z, cell) mmol m-2 d-1 below Z, < 0
thick = ds.thick.values                          # (day, Z, cell) m below Z
sod = ds.SOD.values                              # (day, cell) mmol m-2 d-1, < 0

# layers between cuts: [Z_k, Z_k+1), the last one is everything below Z[-1]
LAYERS = ['%g-%g m' % (Z[k], Z[k + 1]) for k in range(nZ - 1)] + ['>%g m' % Z[-1]]


def layer(x):
    """below-Z totals (day, Z, cell) -> layer totals (day, layer, cell)"""
    return np.concatenate([x[:, :-1] - x[:, 1:], x[:, -1:]], axis=1)


wc_L = layer(wc)
th_L = layer(thick)
deep = (h[None, :] > Z[:, None]).astype(float)   # (Z, cell) bottom below Z
sod_L = sod[:, None, :] * layer(deep[None])      # SOD only in the layer holding the bottom
print('loaded %s: %d days, %d cells, layers %s' % (in_fn.name, len(days), len(A), LAYERS))

# ------------------------------------------------------------------ segment x layer sums per day
recs = []
for s in SEGS:
    m = seg == s
    V = (th_L[:, :, m] * A[m]).sum(axis=2)                     # (day, layer) m3
    W = -(wc_L[:, :, m] * A[m]).sum(axis=2)                    # mmol/d, + = consumption
    B = -(sod_L[:, :, m] * A[m]).sum(axis=2)
    for k, ln in enumerate(LAYERS):
        recs.append(pd.DataFrame({'seg': s, 'layer': ln, 'V': V[:, k], 'wc': W[:, k],
                                  'sod': B[:, k]}, index=days))
D = pd.concat(recs)
D.index.name = 'day'
D['month'] = D.index.to_period('M')


def rates(df):
    """volume-weighted per-m3 rates of a block of days [mg/L O2 per day]"""
    V = df.V.sum()
    if V <= 0:
        return pd.Series({'wc': np.nan, 'sod': np.nan, 'total': np.nan, 'V_km3': 0.0})
    return pd.Series({'wc': MG * df.wc.sum() / V, 'sod': MG * df.sod.sum() / V,
                      'total': MG * (df.wc.sum() + df.sod.sum()) / V,
                      'V_km3': df.V.mean() / 1e9})


MON = D.groupby(['seg', 'layer', 'month']).apply(rates).reset_index()
REC = D.groupby(['seg', 'layer']).apply(rates)
JAS = D[D.index.month.isin([7, 8, 9])].groupby(['seg', 'layer']).apply(rates)

# layers holding < 0.001 km3 in a segment are left out (as in the layer budget): a few
# deep cells where SOD per m3 is set by the tiny volume, not by the sediment
small = REC.index[(REC.V_km3 > 0) & (REC.V_km3 < VMIN_KM3)]
for s, ln in small:
    print('%s %s: %.5f km3, left out' % (s, ln, REC.loc[(s, ln), 'V_km3']))
    for X in (REC, JAS):
        X.loc[(s, ln), ['wc', 'sod', 'total']] = np.nan
    MON.loc[(MON.seg == s) & (MON.layer == ln), ['wc', 'sod', 'total']] = np.nan
tab = pd.concat({'2024-25': REC, 'Jul-Sep': JAS}, axis=1)
tab = tab.reindex(pd.MultiIndex.from_product([SEGS, LAYERS]))
tab.to_csv(out_dir / 'rate_by_layer.csv')
print('\nCONSUMPTION [mg/L O2 per day], volume-weighted; V = mean layer volume [km3]')
for per in ['2024-25', 'Jul-Sep']:
    print('\n' + per + ' (total = water column + SOD)')
    t = tab[per]['total'].unstack(0).reindex(index=LAYERS, columns=SEGS)
    v = tab[per]['V_km3'].unstack(0).reindex(index=LAYERS, columns=SEGS)
    out = t.map(lambda x: '%6.3f' % x if np.isfinite(x) else '     -')
    out = out + v.map(lambda x: ' (%.3f)' % x if x > 0 else '        ')
    print(out.rename(columns=SLAB).to_string())

# ------------------------------------------------------------------ fig 1: monthly by layer
fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharex=True, layout='constrained')
axs = axs.ravel()
for k, ln in enumerate(LAYERS):
    ax = axs[k]
    for s in SEGS:
        d = MON[(MON.seg == s) & (MON.layer == ln)]
        if not np.isfinite(d.total).any():
            continue
        tm = d.month.dt.to_timestamp() + pd.Timedelta(days=14)
        ax.plot(tm, d.wc, color=SCOL[s], lw=1.4, ls='-')
        if (d.sod > 0).any():                  # dashed only where the layer holds seabed
            ax.plot(tm, d.sod, color=SCOL[s], lw=1.4, ls='--')
    ax.set_title(ln, fontsize=11)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', labelrotation=45)
axs[0].set_ylabel('consumption\n[mg L$^{-1}$ d$^{-1}$]')
axs[4].set_ylabel('consumption\n[mg L$^{-1}$ d$^{-1}$]')
axs[-1].axis('off')
hl = [plt.Line2D([], [], color=SCOL[s], lw=2) for s in SEGS]
hl += [plt.Line2D([], [], color='k', lw=1.4, ls='-'), plt.Line2D([], [], color='k', lw=1.4, ls='--')]
axs[-1].legend(hl, [SLAB[s] for s in SEGS] + ['water column', 'SOD'], fontsize=11, loc='center')
fig.suptitle('O$_2$ consumption per m$^3$, monthly, by fixed-depth layer: water column '
             '(nitrification + remineralization, solid) and SOD (dashed), ' + args.gtagex)
fig.savefig(out_dir / 'rate_by_layer_monthly.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 2: means, wc vs SOD
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True, layout='constrained')
yy = np.arange(len(LAYERS))
bw = 0.2
for ax, per in zip(axs, ['2024-25', 'Jul-Sep']):
    for n, s in enumerate(SEGS):
        t = tab[per].loc[s].reindex(LAYERS)
        y = yy + (n - 1.5) * bw
        ax.barh(y, t.wc, height=bw, color=SCOL[s], label=SLAB[s] + ' water column')
        ax.barh(y, t.sod, left=t.wc, height=bw, color=SCOL[s], alpha=0.35,
                hatch='///', edgecolor='w', lw=0, label=SLAB[s] + ' SOD')
    ax.set_title(per + ' mean')
    ax.set_xlabel('consumption [mg L$^{-1}$ d$^{-1}$]')
    ax.grid(True, axis='x', alpha=0.3)
axs[0].set_yticks(yy, LAYERS)
axs[0].invert_yaxis()
h_, l_ = axs[0].get_legend_handles_labels()
axs[1].legend(h_, l_, fontsize=8, loc='lower right', ncol=2)
fig.suptitle('O$_2$ consumption per m$^3$ by fixed-depth layer: water column (solid) + SOD (hatched)')
fig.savefig(out_dir / 'rate_by_layer_mean.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ fig 3: seasonal maps
g = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
j, i = ds.j.values, ds.i.values
pad = 6
j0, j1, i0, i1 = j.min() - pad, j.max() + pad + 1, i.min() - pad, i.max() + pad + 1
glon = g.lon_rho.values[j0:j1, i0:i1]
glat = g.lat_rho.values[j0:j1, i0:i1]
land = np.where(g.mask_rho.values[j0:j1, i0:i1] == 0, 1.0, np.nan)
k0, k5, k10, k15 = [list(Z).index(z) for z in (0, 5, 10, 15)]


def to_grid(v):
    a = np.full(glon.shape, np.nan)
    a[j - j0, i - i0] = v
    return a


def per_m3(num, den):
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


COLS = [('whole column per m$^2$\n[g O$_2$ m$^{-2}$ d$^{-1}$]', 'col_m2'),
        ('whole column per m$^3$\n[mg L$^{-1}$ d$^{-1}$]', 'col_m3'),
        ('water column 0-5 m\n[mg L$^{-1}$ d$^{-1}$]', 'wc05'),
        ('water column 10-15 m\n[mg L$^{-1}$ d$^{-1}$]', 'wc1015'),
        ('SOD per m$^2$\n[g O$_2$ m$^{-2}$ d$^{-1}$]', 'sod')]
fields = {}
for sn, months in SEASONS.items():
    t = days.month.isin(months)
    wc0, th0 = wc[t, k0].sum(0), thick[t, k0].sum(0)
    sd = sod[t].sum(0)
    nd = t.sum()
    fields[sn] = {
        'col_m2': -(wc0 + sd) / nd,
        'col_m3': -per_m3(wc0 + sd, th0),
        'wc05': -per_m3(wc0 - wc[t, k5].sum(0), th0 - thick[t, k5].sum(0)),
        'wc1015': np.where(h > 10, -per_m3(wc[t, k10].sum(0) - wc[t, k15].sum(0),
                                           thick[t, k10].sum(0) - thick[t, k15].sum(0)), np.nan),
        'sod': -sd / nd}
    fields[sn] = {k: MG * v for k, v in fields[sn].items()}
# log colour scale per column spanning all seasons, so winter and summer share one bar
# and the spatial contrast stays visible in both
LIM = {c: (np.nanmin(np.concatenate([fields[s][c] for s in SEASONS])),
           np.nanmax(np.concatenate([fields[s][c] for s in SEASONS]))) for _, c in COLS}
TICKS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
shallow = to_grid(np.where(h <= 10, 1.0, np.nan))       # domain cells with no 10-15 m layer

secs = {}
for sn in ['pc_cp', 'pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']:
    fn = Ldir['LOo'] / 'section_lines' / (sn + '.p')
    if fn.is_file():
        secs[sn] = pd.read_pickle(fn)

fig, axs = plt.subplots(len(SEASONS), len(COLS), figsize=(17, 13), layout='constrained')
for r, sn in enumerate(SEASONS):
    for c, (lab, key) in enumerate(COLS):
        ax = axs[r, c]
        ax.pcolormesh(glon, glat, land, cmap='Greys', vmin=0, vmax=8, shading='nearest')
        if key == 'wc1015':
            ax.pcolormesh(glon, glat, shallow, cmap=ListedColormap(['#a5d8ff']), shading='nearest')
        pm = ax.pcolormesh(glon, glat, to_grid(fields[sn][key]), cmap='magma_r',
                           norm=LogNorm(*LIM[key]), shading='nearest')
        for d in secs.values():
            ax.plot(d.x, d.y, color='k', lw=0.8)
        ax.set_aspect(1 / np.cos(np.deg2rad(48.25)))
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(lab, fontsize=10)
        if c == 0:
            ax.set_ylabel(sn, fontsize=12)
        if r == len(SEASONS) - 1:
            cb = fig.colorbar(pm, ax=ax, orientation='horizontal', shrink=0.85)
            tk = [v for v in TICKS if LIM[key][0] <= v <= LIM[key][1]]
            cb.ax.xaxis.set_minor_locator(NullLocator())
            cb.set_ticks(tk, labels=['%g' % v for v in tk])
            cb.ax.tick_params(labelsize=9)
fig.suptitle('O$_2$ consumption (positive = loss), 2024-25 seasonal means, log colour scale, ' + args.gtagex
             + '\nsections: pc_cp, pc_lj, pc_lp, sp_mid, skagit_sp  |  pale blue: no water at 10-15 m (h $\\leq$ 10 m)')
fig.savefig(out_dir / 'maps_seasonal.png', dpi=200, transparent=True)
plt.close(fig)
print('\nsaved figures to ' + str(out_dir))
