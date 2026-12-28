"""
Plots of hypoxic-layer thickness and position from 20261228_hyp_thick_reduce.py
(run that on apogee, scp the npz here). Mac only.

Segments: pc_cp_m inner cove, pc_cp_p mid cove, pc_lp_m outer cove,
pc_lp_p head of Saratoga Passage. Thresholds 2, 3, 5 mg/L.

Definitions (per water column, per day):
  thickness      summed height of cells with DO < thresh
  top depth      depth of the top of the shallowest hypoxic cell below the surface
  top height     height of that top above the bed
  lifted off     the deepest hypoxic cell is not the bottom cell
Segment means are area-weighted over the HYPOXIC columns only; the hypoxic
area fraction is shown separately.

Figures -> LO_output/DM_outs/20261228_hyp_thick/<gtx>_<ds0>_<ds1>/
  maps_<win>.png            rows: % days hypoxic, mean thickness, mean top
                            depth, % of hypoxic days lifted off;
                            cols: 2/3/5 mg/L. win = all | cove
  monthly_thick_<th>_<yr>_<win>.png   monthly mean thickness (0 counted)
  ts_<th>.png               area fraction, thickness (mean, max),
                            top height, top depth; one line per segment
  depth_time_<th>.png       share of the water area that is hypoxic at each
                            depth, per segment, with the mean top depth
  profile_mean.png          the same share averaged over the run
  seg_daily.csv             the daily segment numbers behind ts_*.png

run 20261228_hyp_thick_plot.py
run 20261228_hyp_thick_plot.py -gtx wb1_r0_xn11b -0 2017.08.01 -1 2017.09.10
"""
import argparse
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
in_fn = Ldir['LOo'] / 'DM_outs' / '20261228_hyp_thick' / ('hyp_thick_%s.npz' % tag)
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_hyp_thick' / tag
Lfun.make_dir(out_dir)

SEG_NAME = {'pc_cp_m': 'inner cove', 'pc_cp_p': 'mid cove',
            'pc_lp_m': 'outer cove', 'pc_lp_p': 'Saratoga head'}
SEG_COL = ['#257de0', '#f47230', '#00b894', '#f2a600']    # fixed order
LINES = ['pc_cp', 'pc_lj', 'pc_lp', 'sp_mid', 'skagit_sp']   # segment bounds
LIFT_TOL = 0.01                 # m; z_bot above the bed by more = lifted off
plt.rcParams.update({'font.size': 9})

# ------------------------------------------------------------------- load ---
Z = np.load(in_fn)
t = pd.to_datetime(Z['t'])
thick, z_top, z_bot, zeta = Z['thick'], Z['z_top'], Z['z_bot'], Z['zeta']
h, area, seg = Z['h'], Z['area'], Z['seg']
cj, ci = Z['cj'], Z['ci']
SEGS, THRESH, zedges = list(Z['segs']), list(Z['thresh']), Z['zedges']
Vw, Vh = Z['Vw'], Z['Vh']                    # (nt, nseg, nb), (nt, nseg, nth, nb)
nt, nth = len(t), len(THRESH)
print('%s: %d days, %s to %s' % (in_fn.name, nt, t[0].date(), t[-1].date()))

on = np.isfinite(thick)                       # (nt, nth, nc) hypoxic column
htop = z_top + h                              # m above bed
dtop = zeta[:, None, :] - z_top               # m below surface
lifted = on & (z_bot > -h + LIFT_TOL)

# --------------------------------------------------------- segment stats ---
rows = []
for s, sk in enumerate(SEGS):
    m = seg == s
    a = area[m]
    for it, th in enumerate(THRESH):
        o = on[:, it][:, m]
        Aon = (o * a).sum(axis=1)

        def amean(x):
            """area-weighted mean over hypoxic columns (NaN on no-hypoxia days)"""
            with np.errstate(invalid='ignore', divide='ignore'):
                return np.where(Aon > 0,
                                (np.where(o, x[:, it][:, m], 0) * a).sum(axis=1)
                                / Aon, np.nan)

        d = pd.DataFrame(dict(
            time=t, seg=sk, thresh=th,
            area_frac=Aon / a.sum(),
            thick_mean=amean(thick), thick_max=np.nanmax(
                np.where(o, thick[:, it][:, m], np.nan), axis=1,
                initial=-np.inf),
            top_height=amean(htop), top_depth=amean(dtop),
            lifted_frac=np.where(Aon > 0, (lifted[:, it][:, m] * a).sum(axis=1)
                                 / np.maximum(Aon, 1), np.nan)))
        d.loc[Aon == 0, 'thick_max'] = np.nan
        rows.append(d)
SD = pd.concat(rows, ignore_index=True)
SD.to_csv(out_dir / 'seg_daily.csv', index=False, float_format='%.4g')

print('\n%-14s %5s %8s %10s %9s %10s %10s %8s'
      % ('segment', 'mg/L', '% days', 'area frac', 'thick', 'top hgt',
         'top depth', 'lifted'))
for (sk, th), d in SD.groupby(['seg', 'thresh'], sort=False):
    hy = d.area_frac > 0
    print('%-14s %5g %7.0f%% %9.0f%% %8.1f m %8.1f m %8.1f m %7.0f%%'
          % (SEG_NAME[sk], th, 100 * hy.mean(), 100 * d.area_frac[hy].mean(),
             d.thick_mean[hy].mean(), d.top_height[hy].mean(),
             d.top_depth[hy].mean(), 100 * d.lifted_frac[hy].mean()))
print('(means over days with any hypoxia in the segment)')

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


with np.errstate(invalid='ignore', divide='ignore'):
    nhyp = on.sum(axis=0)                                  # (nth, nc)
    RUNF = {
        'pdays': (100 * nhyp / nt, cmo.amp, '% of days hypoxic', 100),
        'thick': (np.where(nhyp > 0, np.nansum(thick, 0) / nhyp, np.nan),
                  cmo.deep, 'mean thickness (m)', None),
        'dtop': (np.where(nhyp > 0, np.nansum(np.where(on, dtop, 0), 0) / nhyp,
                          np.nan), cmo.deep, 'mean top depth\nbelow surface (m)', None),
        'lift': (np.where(nhyp > 0, 100 * lifted.sum(0) / nhyp, np.nan),
                 cmo.matter, '% of hypoxic days\nlifted off bed', 100)}
    for k in ['pdays']:                                     # 0 = never: grey
        f = RUNF[k][0].copy()
        f[nhyp == 0] = np.nan
        RUNF[k] = (f,) + RUNF[k][1:]

for win in ['all', 'cove']:
    aa = window(win)
    fig, axs = plt.subplots(4, nth, figsize=(3.6 * nth, 12), squeeze=False)
    for r, (k, (F, cmap, lab, vmax)) in enumerate(RUNF.items()):
        for it, th in enumerate(THRESH):
            vm = vmax if vmax else vtop(F[it], aa)
            map_panel(axs[r, it], F[it], aa, cmap, vm, lab)
            if r == 0:
                axs[r, it].set_title('DO < %g mg/L' % th, fontsize=10)
    fig.suptitle('%s  %s to %s  (grey = never below threshold)'
                 % (args.gtagex, t[0].date(), t[-1].date()), fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / ('maps_%s.png' % win), dpi=200, transparent=True,
                bbox_inches='tight')
    plt.close(fig)

# monthly mean thickness, 0 counted on non-hypoxic days; one scale per figure
th0 = np.nan_to_num(thick)                                  # (nt, nth, nc)
for it, th in enumerate(THRESH):
    for yr in sorted(set(t.year)):
        months = [mo for mo in range(1, 13) if ((t.year == yr) & (t.month == mo)).any()]
        MM = {mo: th0[(t.year == yr) & (t.month == mo), it].mean(axis=0)
              for mo in months}
        for win in ['all', 'cove']:
            aa = window(win)
            vm = vtop(np.array(list(MM.values())), aa)
            fig, axs = plt.subplots(3, 4, figsize=(14, 10.5))
            for ax in axs.flat:
                ax.set_visible(False)
            for mo, F in MM.items():
                ax = axs.flat[mo - 1]
                ax.set_visible(True)
                Fm = F.copy()
                Fm[Fm == 0] = np.nan
                map_panel(ax, Fm, aa, cmo.deep, vm, 'thickness (m)')
                ax.set_title('%d-%02d (%d d)' % (yr, mo, ((t.year == yr) & (t.month == mo)).sum()),
                             fontsize=9)
            fig.suptitle('%s  monthly mean thickness, DO < %g mg/L (non-hypoxic days count as 0; grey = never)'
                         % (args.gtagex, th), fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / ('monthly_thick_%g_%d_%s.png' % (th, yr, win)),
                        dpi=150, transparent=True, bbox_inches='tight')
            plt.close(fig)
print('maps done')

# ------------------------------------------------------------ time series ---
tday = pd.date_range(t[0].normalize(), t[-1].normalize(), freq='D') + pd.Timedelta(hours=12)


def daily(d, col):
    """segment series on a full daily axis, NaN on missing days (gaps show)"""
    return d.set_index('time')[col].reindex(tday)


def date_axis(ax):
    loc = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


TS_ROWS = [('area_frac', 100, 'hypoxic area\n(% of segment)'),
           ('thick_mean', 1, 'mean thickness (m)'),
           ('thick_max', 1, 'max thickness (m)'),
           ('top_height', 1, 'mean top height\nabove bed (m)'),
           ('top_depth', 1, 'mean top depth\nbelow surface (m)')]
for it, th in enumerate(THRESH):
    fig, axs = plt.subplots(len(TS_ROWS), 1, figsize=(11, 12), sharex=True)
    for r, (col, fac, lab) in enumerate(TS_ROWS):
        ax = axs[r]
        for s, sk in enumerate(SEGS):
            d = SD[(SD.seg == sk) & (SD.thresh == th)]
            ax.plot(tday, fac * daily(d, col), '-', color=SEG_COL[s], lw=1.2,
                    label=SEG_NAME[sk])
        ax.set_ylabel(lab)
        ax.grid(True, color='0.9', lw=0.6)
        ax.set_axisbelow(True)
        if col == 'top_depth':
            ax.invert_yaxis()
        if col == 'area_frac':
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0) if col != 'top_depth' else ax.set_ylim(top=0)
    axs[0].legend(ncol=4, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0))
    date_axis(axs[-1])
    axs[0].set_title('%s  DO < %g mg/L  (thickness/top: area-weighted over hypoxic columns)'
                     % (args.gtagex, th), fontsize=10, pad=22)
    fig.tight_layout()
    fig.savefig(out_dir / ('ts_%g.png' % th), dpi=200, transparent=True,
                bbox_inches='tight')
    plt.close(fig)

# ------------------------------------------------- where in the column ---
zc = 0.5 * (zedges[:-1] + zedges[1:])
dep_edges = -zedges                                      # depth (m, + down)
iday = pd.Index(tday).get_indexer(t.normalize() + pd.Timedelta(hours=12))
tedges = pd.date_range(tday[0] - pd.Timedelta(hours=12), periods=len(tday) + 1,
                       freq='D').values
with np.errstate(invalid='ignore', divide='ignore'):
    for it, th in enumerate(THRESH):
        fig, axs = plt.subplots(len(SEGS), 1, figsize=(11, 11), sharex=True)
        for s, sk in enumerate(SEGS):
            ax = axs[s]
            vw = Vw[:, s]                                 # (nt, nb)
            share = np.full((len(tday), len(zc)), np.nan)
            ok = vw > 1e-3 * vw.max()                     # skip near-empty bins
            share[iday] = np.where(ok, 100 * Vh[:, s, it] / vw, np.nan)
            # grey layer for no water / no data (a facecolor would be cleared
            # by transparent=True)
            ax.pcolormesh(tedges, dep_edges, np.where(np.isnan(share.T), 1.0, np.nan),
                          cmap=matplotlib.colors.ListedColormap(['0.85']),
                          shading='flat')
            cs = ax.pcolormesh(tedges, dep_edges, share.T, cmap=cmo.amp,
                               vmin=0, vmax=100, shading='flat')
            d = SD[(SD.seg == sk) & (SD.thresh == th)]
            ax.plot(tday, daily(d, 'top_depth'), '-k', lw=0.9,
                    label='mean top depth of hypoxic water')
            hmax = h[seg == s].max()
            ax.set_ylim(np.ceil(hmax), 0)
            ax.set_ylabel('depth (m)')
            ax.text(0.01, 0.06, SEG_NAME[sk], transform=ax.transAxes,
                    fontsize=9, fontweight='bold')
            cb = plt.colorbar(cs, ax=ax, fraction=0.03, pad=0.01)
            cb.set_label('% of water area\nhypoxic at depth', fontsize=8)
        axs[0].legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1.0),
                      fontsize=8)
        date_axis(axs[-1])
        axs[0].set_title('%s  DO < %g mg/L' % (args.gtagex, th), fontsize=10,
                         loc='left')
        fig.tight_layout()
        fig.savefig(out_dir / ('depth_time_%g.png' % th), dpi=200,
                    transparent=True, bbox_inches='tight')
        plt.close(fig)

    # run-mean share by depth: hypoxic volume / water volume in each bin
    fig, axs = plt.subplots(1, nth, figsize=(3.4 * nth, 5), sharey=True)
    for it, th in enumerate(THRESH):
        ax = axs[it]
        for s, sk in enumerate(SEGS):
            vw = Vw[:, s].sum(axis=0)
            prof = np.where(vw > 1e-3 * vw.max(), 100 * Vh[:, s, it].sum(axis=0) / vw,
                            np.nan)
            ax.plot(prof, -zc, '-', color=SEG_COL[s], lw=1.5, label=SEG_NAME[sk])
        ax.set_xlim(0, 100)
        ax.set_title('DO < %g mg/L' % th, fontsize=10)
        ax.set_xlabel('% of water area hypoxic\n(run mean)')
        ax.grid(True, color='0.9', lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_ylim(np.ceil(h[seg >= 0].max()), 0)
    axs[0].set_ylabel('depth (m)')
    axs[-1].legend(frameon=False, loc='lower right', fontsize=8)
    fig.suptitle('%s  %s to %s' % (args.gtagex, t[0].date(), t[-1].date()),
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'profile_mean.png', dpi=200, transparent=True,
                bbox_inches='tight')
    plt.close(fig)
print('saved to %s' % out_dir)
