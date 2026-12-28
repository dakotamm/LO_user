"""
Plots of pycnocline / halocline / thermocline / oxycline depth (z_50) in the
Penn Cove segments + head of Saratoga Passage, from 20261228_pc_clines_reduce.py
(run on apogee, scp the npz here). Mac only. Definitions: see the reduce script.

Segments: pc_cp_m inner cove, pc_cp_p mid cove, pc_lp_m outer cove,
pc_lp_p head of Saratoga Passage. A cell-day with total contrast W below WEAK
(sigma0 0.5 kg m-3, salt 0.5 g kg-1, temp 0.5 degC, DO 1 mg L-1) has no cline
and is left out of every mean.

Figures -> LO_output/DM_outs/20261228_pc_clines/<gtx>_<ds0>_<ds1>/
  maps_<win>.png        rows: the four clines; cols: all days, DJF, MAM, JJA,
                        SON; mean z_50 (m below surface); win = all | cove
  ts_segments.png       daily area-weighted segment mean z_50 + monthly cycle
  monthly_segments.png  per segment: the four clines' monthly cycles + mean depth
  seg_daily.csv         the daily segment numbers

run 20261228_pc_clines_plot.py
run 20261228_pc_clines_plot.py -gtx wb1_r0_xn11b -0 2017.09.04 -1 2017.09.10
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cmocean.cm as cmo

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

parser = argparse.ArgumentParser()
parser.add_argument('-gtx', '--gtagex', default='wb1_t0_xn11abbur00', type=str)
parser.add_argument('-0', '--ds0', default='2024.01.01', type=str)
parser.add_argument('-1', '--ds1', default='2025.12.31', type=str)
args = parser.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
tag = '%s_%s_%s' % (args.gtagex, args.ds0, args.ds1)
in_fn = Ldir['LOo'] / 'DM_outs' / '20261228_pc_clines' / ('clines_%s.npz' % tag)
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_clines' / tag
Lfun.make_dir(out_dir)

SEG_NAME = {'pc_cp_m': 'inner cove', 'pc_cp_p': 'mid cove',
            'pc_lp_m': 'outer cove', 'pc_lp_p': 'Saratoga head'}
SEG_COL = ['#257de0', '#f47230', '#00b894', '#f2a600']    # same as hyp_thick
LINES = ['pc_cp', 'pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']   # segment bounds
NAME = {'sigma0': 'pycnocline', 'salt': 'halocline', 'temp': 'thermocline',
        'DO': 'oxycline'}
WEAK = {'sigma0': 0.5, 'salt': 0.5, 'temp': 0.5, 'DO': 1.0}
CP = {'sigma0': 'k', 'salt': '#0072B2', 'temp': '#D55E00', 'DO': '#009E73'}
SEAS = {'all days': range(1, 13), 'DJF': [12, 1, 2], 'MAM': [3, 4, 5],
        'JJA': [6, 7, 8], 'SON': [9, 10, 11]}
plt.rcParams.update({'font.size': 9})

# ------------------------------------------------------------------- load ---
Z = np.load(in_fn)
t = pd.to_datetime(Z['t'])
PROPS = list(Z['props'])
W = Z['W']
z50 = np.where(W >= np.array([WEAK[p] for p in PROPS])[None, :, None], Z['z50'], np.nan)
h, area, seg = Z['h'], Z['area'], Z['seg']
cj, ci = Z['cj'], Z['ci']
SEGS = list(Z['segs'])
nt = len(t)
print('%s: %d days, %s to %s' % (in_fn.name, nt, t[0].date(), t[-1].date()))
print('cell-days with no cline (weak contrast), % of segment cells: '
      + ', '.join('%s %.1f' % (NAME[p], 100 * np.isnan(z50[:, k][:, seg >= 0]).mean())
                  for k, p in enumerate(PROPS)))

# --------------------------------------------------------- segment stats ---
SD = pd.DataFrame(index=t)
for s, sk in enumerate(SEGS):
    m = seg == s
    a = area[m]
    SD[sk + '_h'] = (h[m] * a).sum() / a.sum()
    for k, p in enumerate(PROPS):
        z = z50[:, k][:, m]
        w = np.where(np.isfinite(z), a, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            SD['%s_%s' % (sk, p)] = np.where(w.sum(1) > 0,
                                             np.nansum(np.nan_to_num(z) * w, 1) / w.sum(1), np.nan)
SD.to_csv(out_dir / 'seg_daily.csv', float_format='%.4f')
print('\nmean z_50 [m] (sd), area-weighted per segment')
print('%-14s %6s ' % ('segment', 'mean h') + ' '.join('%13s' % NAME[p] for p in PROPS))
for sk in SEGS:
    print('%-14s %6.1f ' % (SEG_NAME[sk], SD[sk + '_h'].iloc[0])
          + ' '.join('%7.1f (%3.1f)' % (SD['%s_%s' % (sk, p)].mean(), SD['%s_%s' % (sk, p)].std())
                     for p in PROPS))
mo = SD.groupby(SD.index.month).mean()
print('\nmonthly mean z_50 [m], shallowest / deepest month')
for sk in SEGS:
    print('%-14s ' % SEG_NAME[sk] + '  '.join('%s %4.1f(m%d)/%4.1f(m%d)' % (
        NAME[p][:5], mo['%s_%s' % (sk, p)].min(), mo['%s_%s' % (sk, p)].idxmin(),
        mo['%s_%s' % (sk, p)].max(), mo['%s_%s' % (sk, p)].idxmax()) for p in PROPS))

# ------------------------------------------------------------------- maps ---
j0, j1, i0, i1 = Z['box']
dsg = xr.open_dataset(Ldir['grid'] / 'grid.nc')
LON = dsg.lon_rho.values[j0:j1, i0:i1]
LAT = dsg.lat_rho.values[j0:j1, i0:i1]
dsg.close()
assert np.allclose(LON[cj - j0, ci - i0], Z['lon'])     # same horizontal grid
SL = {nm: pd.read_pickle(Ldir['LOo'] / 'section_lines' / (nm + '.p'))
      for nm in LINES}


def to2d(v):
    """stored-cell vector -> box array (NaN off the stored cells)"""
    a = np.full(LON.shape, np.nan)
    a[cj - j0, ci - i0] = v
    return a


def window(which, pad=4):
    """[lon0, lon1, lat0, lat1] around all segments or the three cove ones"""
    m = seg >= 0 if which == 'all' else (seg >= 0) & (seg <= 2)
    jj, ii = cj[m] - j0, ci[m] - i0
    jj = np.clip([jj.min() - pad, jj.max() + pad], 0, LON.shape[0] - 1)
    ii = np.clip([ii.min() - pad, ii.max() + pad], 0, LON.shape[1] - 1)
    return [LON[0, ii[0]], LON[0, ii[1]], LAT[jj[0], 0], LAT[jj[1], 0]]


WATER2D = to2d(np.ones(len(cj)))


def map_panel(ax, v, aa, cmap, vmax, label):
    """one map: grey water, field on top, segment lines, own colorbar"""
    ax.pcolormesh(LON, LAT, WATER2D, cmap=matplotlib.colors.ListedColormap(['0.85']),
                  shading='nearest')
    cs = ax.pcolormesh(LON, LAT, to2d(v), cmap=cmap, vmin=0, vmax=vmax,
                       shading='nearest')
    for nm, p in SL.items():
        ax.plot(p.x, p.y, '-k', lw=0.8)
    pfun.add_coast(ax, color='k', linewidth=0.5)
    pfun.dar(ax)
    ax.axis(aa)
    ax.tick_params(labelsize=7)
    cb = plt.colorbar(cs, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)


def in_window(aa):
    return ((Z['lon'] >= aa[0]) & (Z['lon'] <= aa[1])
            & (Z['lat'] >= aa[2]) & (Z['lat'] <= aa[3]))


def vtop(v, aa, floor=1.0):
    """98th percentile of a field inside the window (colour-scale top)"""
    x = np.asarray(v)[..., in_window(aa)]
    x = x[np.isfinite(x)]
    return max(np.percentile(x, 98), floor) if x.size else floor


# map_panel from hyp_thick takes vmin=0; clines need their own range
def map_panel2(ax, v, aa, cmap, vmin, vmax, label):
    ax.pcolormesh(LON, LAT, WATER2D, cmap=matplotlib.colors.ListedColormap(['0.85']),
                  shading='nearest')
    cs = ax.pcolormesh(LON, LAT, to2d(v), cmap=cmap, vmin=vmin, vmax=vmax,
                       shading='nearest')
    for nm, p in SL.items():
        ax.plot(p.x, p.y, '-k', lw=0.8)
    pfun.add_coast(ax, color='k', linewidth=0.5)
    pfun.dar(ax)
    ax.axis(aa)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    return cs


with warnings.catch_warnings():
    warnings.simplefilter('ignore')                        # all-NaN cells -> NaN
    MAPS = {sn: np.nanmean(z50[np.isin(t.month, list(mm))], axis=0)  # (4, nc)
            for sn, mm in SEAS.items() if np.isin(t.month, list(mm)).any()}
for win in ['all', 'cove']:
    aa = window(win)
    iw = in_window(aa)
    fig, axs = plt.subplots(len(PROPS), len(MAPS), figsize=(3.2 * len(MAPS), 11),
                            squeeze=False)
    for r, p in enumerate(PROPS):
        allv = np.concatenate([M[r][iw] for M in MAPS.values()])
        allv = allv[np.isfinite(allv)]
        vmin, vmax = np.percentile(allv, [2, 98]) if allv.size else (0, 1)
        for c, (sn, M) in enumerate(MAPS.items()):
            cs = map_panel2(axs[r, c], M[r], aa, cmo.deep, vmin, vmax, '')
            if r == 0:
                axs[r, c].set_title(sn, fontsize=10)
            if c == 0:
                axs[r, c].set_ylabel(NAME[p], fontsize=10)
        cb = fig.colorbar(cs, ax=axs[r, :], fraction=0.02, pad=0.01)
        cb.set_label('%s $z_{50}$\n(m below surface)' % NAME[p], fontsize=8)
    fig.suptitle('%s  %s to %s: mean cline depth $z_{50}$  (grey = no cline: '
                 'weak contrast every day)' % (args.gtagex, t[0].date(), t[-1].date()),
                 fontsize=10)
    fig.savefig(out_dir / ('maps_%s.png' % win), dpi=200, transparent=True,
                bbox_inches='tight')
    plt.close(fig)

# ------------------------------------------------- time series + monthly ---
fig, axs = plt.subplots(len(PROPS), 2, figsize=(15, 12), sharey=True,
                        gridspec_kw=dict(width_ratios=[4, 1]))
for r, p in enumerate(PROPS):
    ax, axm = axs[r]
    for s, sk in enumerate(SEGS):
        y = SD['%s_%s' % (sk, p)]
        ax.plot(SD.index, y, color=SEG_COL[s], lw=1.1, label=SEG_NAME[sk])
        m = y.groupby(SD.index.month).mean()
        axm.plot(m.index, m.values, color=SEG_COL[s], marker='o', ms=3, lw=1.3)
    ax.set_title('%s. %s depth $z_{50}$ (daily lowpassed, area-weighted)'
                 % ('abcd'[r], NAME[p]), loc='left', fontsize=11)
    axm.set_title('monthly mean', loc='left', fontsize=10)
    ax.set_ylabel('depth below surface [m]')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axm.set_xticks([1, 4, 7, 10])
    for a in (ax, axm):
        a.grid(True, color='0.85', lw=0.6)
yl = np.nanpercentile(SD[[c for c in SD if not c.endswith('_h')]].values, 99.5)
axs[0, 0].set_ylim(5 * np.ceil(yl / 5), 0)
axs[0, 0].legend(ncol=4, fontsize=9, loc='lower left')
axs[-1, 1].set_xlabel('month')
fig.suptitle('%s: cline depths per segment (cells with weak contrast excluded)'
             % args.gtagex, fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / 'ts_segments.png', dpi=150, transparent=True)
plt.close(fig)

# --------------------------------------- per segment, four clines together ---
fig, axs = plt.subplots(1, len(SEGS), figsize=(3.4 * len(SEGS), 4.6))
for ax, sk in zip(axs, SEGS):
    g = SD.groupby(SD.index.month)
    for p in PROPS:
        c = '%s_%s' % (sk, p)
        ax.fill_between(g[c].mean().index, g[c].quantile(0.25), g[c].quantile(0.75),
                        color=CP[p], alpha=0.12, lw=0)
        ax.plot(g[c].mean().index, g[c].mean().values, color=CP[p], marker='o',
                ms=3, lw=1.5, label=NAME[p])
    hm = SD[sk + '_h'].iloc[0]
    ax.axhline(hm, color='0.4', ls=':', lw=1.2)
    ax.text(12, hm, 'mean depth', ha='right', va='bottom', fontsize=7, color='0.4')
    ax.set_ylim(hm * 1.05, 0)
    ax.set_title(SEG_NAME[sk], loc='left', fontsize=11)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel('month')
    ax.grid(True, color='0.85', lw=0.6)
axs[0].set_ylabel('depth below surface [m]')
axs[0].legend(fontsize=8, loc='lower left')
fig.suptitle('%s: monthly mean area-weighted $z_{50}$ (band = 25th-75th pctl of days)'
             % args.gtagex, fontsize=11)
fig.tight_layout()
fig.savefig(out_dir / 'monthly_segments.png', dpi=150, transparent=True)
plt.close(fig)
print('\nsaved to %s' % out_dir)
