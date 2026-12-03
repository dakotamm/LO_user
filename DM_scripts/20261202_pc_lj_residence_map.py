"""
Residence time inside Lovejoy (pc_lj) by STARTING cell: 2x2 heat maps like
20261202_pc_lj_retention_tracks.py (rows = surface third / bottom third at
release, columns = winter F_2024.01.21 / low DO F_2024.08.30). Each cell is
the mean over the particles that start in it, in that layer.

  -metric first  time to the FIRST exit from pc_lj (cove cells with i <= 60);
                 a particle still inside at the end of tracking counts as the
                 full tracking length (lower bound)
  -metric total  total time inside pc_lj over the tracking window
                 (re-entries counted)
  -metric exit   DO at the FIRST exit [mg/L] (needs exit_do.p, written by
                 20261202_pc_lj_retention_tracks.py -color exit)
  -metric anom_sect / anom_layer
                 first-exit DO minus the mean inflowing DO at pc_lj (whole
                 section / the third the particle exits in), red = lower
  -metric anom_out
                 first-exit DO minus the mean OUTFLOWING DO at pc_lj in the
                 third the particle exits in (flux-weighted over the cells
                 flowing out, over the tracking window), red = lower
  -metric all    all six figures
Particles with no first exit inside the tracking window / box are left out of
the exit metrics.

Reads retention_tracks.p (20261202_pc_lj_retention_tracks.py), so it runs
on the Mac.

Output: LO_output/DM_outs/20261202_pc_lj_residence_map/<gtx>/residence_map_<first|total>.png

run 20261202_pc_lj_residence_map.py
run 20261202_pc_lj_residence_map.py -bot_only True
"""
import argparse
import pickle

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-metric', default='all', choices=['first', 'total', 'exit', 'anom_sect', 'anom_layer', 'anom_out', 'all'])
p.add_argument('-cmax', type=float, default=7.0, help='top of the colour scale [d]')
p.add_argument('-bot_only', type=Lfun.boolean_string, default=False,
               help='bottom third only, winter above low DO; outputs get _bot')
p.add_argument('-vmax', type=float, default=3.0, help='anomaly colour limit +- [mg/L]')
args = p.parse_args()

LAYERS = [('surf', 'surface third'), ('bot', 'bottom third')]
I_LJ = 60
Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_retention_tracks' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261202_pc_lj_residence_map' / args.gtx
Lfun.make_dir(out_dir)
C = pickle.load(open(in_dir / 'retention_tracks.p', 'rb'))
SEASONS = list(dict.fromkeys(s for s, _ in C))

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)
inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
dlon = float(np.diff(lon[0, :]).mean()); dlat = float(np.diff(lat[:, 0]).mean())
aa = [lon[inside].min() - 3 * dlon, lon[inside].max() + 8 * dlon,
      lat[inside].min() - 3 * dlat, lat[inside].max() + 3 * dlat]
s_lj = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1' / 'pc_lj.p', 'rb'))
LAND_COLOR = '#e8e4dc'

fn_ex = in_dir / 'exit_do.p'
EX = pickle.load(open(fn_ex, 'rb')) if fn_ex.exists() else None

# per-particle residence times [d]
for c in C.values():
    ins, nf = c['ins'], c['nf']
    gone = ~ins
    left = gone.any(axis=0)
    c['first'] = np.where(left, np.argmax(gone, axis=0), nf - 1) / 24      # censored at the end
    c['total'] = (c['T_in'][-1] + ins[-1]) / 24
    c['censored'] = ~left
if EX is not None:
    for key, c in C.items():
        d, ref = EX[key], EX['refs'][key[0]]
        c['exit'] = d['DO']
        c['anom_sect'] = d['DO'] - ref['sect']
        c['anom_layer'] = d['DO'] - np.array([ref.get(x, np.nan) for x in d['lay']])
        c['anom_out'] = d['DO'] - np.array([ref.get('out_' + x, np.nan) for x in d['lay']])

import pclj_do_bg as dob
SCALE = {'first': (plt.cm.viridis, Normalize(0, args.cmax), 'max'),
         'total': (plt.cm.viridis, Normalize(0, args.cmax), 'max'),
         'exit': dob.do_cmap() + ('both',),
         'anom_sect': (plt.cm.RdBu, Normalize(-args.vmax, args.vmax), 'both'),
         'anom_layer': (plt.cm.RdBu, Normalize(-args.vmax, args.vmax), 'both'),
         'anom_out': (plt.cm.RdBu, Normalize(-args.vmax, args.vmax), 'both')}
CBLAB = {'first': 'time to first exit from Lovejoy (pc_lj) [d]',
         'total': 'total time inside Lovejoy (pc_lj) [d]',
         'exit': 'DO at first exit from Lovejoy (pc_lj) [mg/L]',
         'anom_sect': 'DO at first exit - mean inflowing DO (whole pc_lj) [mg/L]',
         'anom_layer': 'DO at first exit - mean inflowing DO (same third) [mg/L]',
         'anom_out': 'DO at first exit - mean outflowing DO (same third) [mg/L]'}
METRICS = ['first', 'total', 'exit', 'anom_sect', 'anom_layer', 'anom_out'] if args.metric == 'all' else [args.metric]
if EX is None:
    if args.metric not in ['first', 'total', 'all']:
        raise SystemExit('no exit_do.p: run 20261202_pc_lj_retention_tracks.py -color exit first')
    METRICS = [m for m in METRICS if m in ['first', 'total']]

for metric in METRICS:
    CMAP, NORM, EXT = SCALE[metric]
    if args.bot_only:               # bottom third only, seasons stacked
        PANELS = [(r_, 0, 'bot', 'bottom third', sn) for r_, sn in enumerate(SEASONS)]
        fig, axs = plt.subplots(2, 1, figsize=(7.6, 7.4), layout='constrained', squeeze=False)
    else:
        PANELS = [(r_, c_, lay, lname, sn) for r_, (lay, lname) in enumerate(LAYERS)
                  for c_, sn in enumerate(SEASONS)]
        fig, axs = plt.subplots(2, 2, figsize=(13, 7.4), layout='constrained', squeeze=False)
    if True:
        for r_, c_, lay, lname, season in PANELS:
            ax = axs[r_, c_]
            c = C[(season, lay)]
            j0, i0 = c['J'][0].astype(int), c['I'][0].astype(int)
            num = np.zeros(lon.shape); den = np.zeros(lon.shape)
            v = c[metric]
            ok = np.isfinite(v)
            np.add.at(num, (j0[ok], i0[ok]), c['w'][ok] * v[ok])
            np.add.at(den, (j0[ok], i0[ok]), c['w'][ok])
            M = np.ma.masked_where(den == 0, num / np.where(den > 0, den, 1))
            ax.pcolormesh(lon, lat, np.ma.masked_where(mask == 1, mask), cmap=ListedColormap([LAND_COLOR]),
                          shading='nearest', zorder=0, rasterized=True)
            ax.pcolormesh(lon, lat, M, cmap=CMAP, norm=NORM, shading='nearest', zorder=2)
            pfun.add_coast(ax, color='k', linewidth=0.5)
            ax.plot(s_lj.x.values.astype(float), s_lj.y.values.astype(float), '-', color='#e8000d', lw=3, zorder=10)
            mean = np.average(v[ok], weights=c['w'][ok])
            txt = ('mean %.1f d' if metric in ['first', 'total'] else 'mean %+.2f mg/L' if 'anom' in metric
                   else 'mean %.2f mg/L') % mean
            if metric == 'first':
                txt += '\nstill inside at %.0f d: %.0f%%' % ((c['nf'] - 1) / 24,
                                                           100 * np.average(c['censored'], weights=c['w']))
            elif metric == 'exit':
                txt += '\nno exit with DO: %.0f%%' % (100 * np.average(~ok, weights=c['w']))
            ax.text(0.98, 0.03, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
                    bbox=dict(fc='w', ec='none', alpha=0.8), zorder=11)
            pfun.dar(ax)
            ax.axis(aa)
            ax.tick_params(labelsize=8)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            if r_ == 0:
                ax.set_xticklabels([])
            if args.bot_only:
                ax.set_ylabel('%s (%s)' % (season, c['sub_tag']), fontsize=12)
                if r_ == 0:
                    ax.set_title('bottom third', fontsize=12)
            else:
                if r_ == 0:
                    ax.set_title('%s (%s)' % (season, c['sub_tag']), fontsize=12)
                if c_ > 0:
                    ax.set_yticklabels([])
                if c_ == 0:
                    ax.set_ylabel(lname, fontsize=12)
            print('%-7s %-4s %-10s mean %.2f, cells %d' % (season, lay, metric, mean, (den > 0).sum()))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, shrink=0.6, pad=0.01, extend=EXT)
    cb.set_label(CBLAB[metric])
    if metric == 'exit':
        cb.ax.axhline(dob.DO_MIN, color=dob.HYPOX, lw=2)
    fn = out_dir / ('residence_map_%s%s.png' % (metric, '_bot' if args.bot_only else ''))
    fig.savefig(fn, dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)
    print('saved', fn)
