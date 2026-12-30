"""
Residual (lunar-day mean) flow shape at pc_cp / pc_lj / pc_lp by pc_lj residence tercile, 2024.

Terciles   DM_outs/20261229_pc_lj_residence_terciles/releases_<res>_win<w>d.csv
Residual   same definitions as 20261229_pc_residual_flow_patterns.py (+ = into the cove):
           layered = lunar-day mean of column_metrics Uprof (width-mean u, depth below the moving surface)
           lateral = lunar-day mean face depth-mean u (tef2 extractions_avg q summed over z / face area),
                     faces north (p = 0) to south
           patterns from that script's residual_days.csv

STEP 1  residual profile + face values per section and lunar day (cached: residual_lunar_days.npz)
STEP 2  per release, mean over the lunar days whose midpoint is in [t0, t0 + WIN); then per tercile the median
        and IQR across releases; pattern shares per tercile (each release weighted 1)
STEP 3  figures: profiles (row 1) and face values (row 2), and pattern share bars

python 20261229_pc_lj_residence_residual_shape.py
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

warnings.simplefilter('ignore')
p = argparse.ArgumentParser()
p.add_argument('-res', default='never_efold_all')
p.add_argument('-win', type=float, default=3.0)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_lj_residence_residual_shape'
Lfun.make_dir(out_dir)
tag = '%s_win%gd' % (args.res, args.win)
ex_dir = Ldir['LOo'] / 'extract' / 'wb1_t0_xn11abbur00' / 'tef2' / 'extractions_avg_2024.01.01_2025.12.31'
SECT = {'pc_cp': 15, 'pc_lj': 23, 'pc_lp': 30}
TERC = ['low', 'mid', 'high']
TCOL = {'low': '#0072B2', 'mid': '#999999', 'high': '#D55E00'}

LD = pd.read_csv(D / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['day_t0', 'day_t1'])
DAYS = LD[['day', 'day_t0', 'day_t1']].drop_duplicates('day').reset_index(drop=True)
DAYS['t_mid'] = DAYS.day_t0 + (DAYS.day_t1 - DAYS.day_t0) / 2

# ------------------------------------------------------------------ STEP 1 ---
cache = out_dir / 'residual_lunar_days.npz'
if cache.exists():
    C = dict(np.load(cache, allow_pickle=True))
else:
    C = {}
    cm = xr.open_dataset(D / '20261110_pc_column_metrics' / 'column_metrics.nc')
    tc = pd.DatetimeIndex(cm.time.values)
    C['depth'] = cm.depth.values
    for sn, col in SECT.items():
        UP = cm.Uprof.sel(col=col).values.astype(float)
        ex = xr.open_dataset(ex_dir / (sn + '.nc'))
        te = pd.DatetimeIndex(ex.time.values)
        qf = -ex.q.values.sum(axis=1)
        af = ex.DZ.values.sum(axis=1) * ex.dd.values[None, :]
        C[sn + '_x'] = np.concatenate([[0], np.cumsum(ex.dd.values)[:-1]]) / 1e3 + ex.dd.values / 2e3  # face centre, km from N
        ex.close()
        U = np.full((len(DAYS), UP.shape[1]), np.nan)
        F = np.full((len(DAYS), qf.shape[1]), np.nan)
        for k, r in DAYS.iterrows():
            mc = (tc >= r.day_t0) & (tc < r.day_t1)
            me = (te >= r.day_t0) & (te < r.day_t1)
            U[k] = np.nanmean(UP[mc], axis=0)
            F[k] = qf[me].mean(axis=0) / af[me].mean(axis=0)
        C[sn + '_U'] = U
        C[sn + '_F'] = F
    cm.close()
    np.savez(cache, **C)

# ------------------------------------------------------------------ STEP 2 ---
R = pd.read_csv(D / '20261229_pc_lj_residence_terciles' / ('releases_%s.csv' % tag), parse_dates=['t0'])
RD = pd.read_csv(D / '20261229_pc_residual_flow_patterns' / 'residual_days.csv')
sel = [np.where((DAYS.t_mid >= t0) & (DAYS.t_mid < t0 + pd.Timedelta(days=args.win)))[0] for t0 in R.t0]
print('lunar days per release: median %d, min %d' % (np.median([len(s) for s in sel]), min(len(s) for s in sel)))

PROF, FACE = {}, {}
for sn in SECT:
    PROF[sn] = np.array([np.nanmean(C[sn + '_U'][s], axis=0) for s in sel])        # (release, depth)
    FACE[sn] = np.array([np.nanmean(C[sn + '_F'][s], axis=0) for s in sel])        # (release, face)

rows = []
for kind in ['layered', 'lateral']:
    for sn in SECT:
        g = RD[RD.sect == sn].set_index('day')[kind]
        for i, s in enumerate(sel):
            vc = g.reindex(DAYS.day.iloc[s]).value_counts(normalize=True)
            rows.append({'kind': kind, 'sect': sn, 'terc': R.terc.iloc[i], **vc.to_dict()})
PS = pd.DataFrame(rows).fillna(0)
PK = ['i', 'o', 'io', 'oi', 'ioi', 'oio', 'other', 'none']
PS = PS.groupby(['kind', 'sect', 'terc'])[[k for k in PK if k in PS]].mean().reindex(columns=PK, fill_value=0)
PS.to_csv(out_dir / ('residual_pattern_share_%s.csv' % tag), float_format='%.3f')
print((PS * 100).round(0).to_string())

summ = []
for sn in SECT:
    for k in TERC:
        m = (R.terc == k).to_numpy()
        P, Fc = PROF[sn][m], FACE[sn][m]
        prof = np.nanmedian(P, axis=0)
        ok = np.isfinite(P).mean(axis=0) >= .5
        zc = C['depth'][ok][np.where(np.diff(np.sign(prof[ok])) != 0)[0]] if ok.any() else []
        summ.append({'sect': sn, 'terc': k, 'surf_u_0_2m': 100 * np.nanmedian(np.nanmean(P[:, C['depth'] < 2], axis=1)),
                     'max_abs_prof': 100 * np.nanmax(np.abs(prof[ok])), 'zero_cross_m': ', '.join('%.1f' % z for z in zc),
                     'face_N': 100 * np.nanmedian(Fc[:, 0]), 'face_S': 100 * np.nanmedian(Fc[:, -1]),
                     'face_range': 100 * np.nanmedian(np.nanmax(Fc, axis=1) - np.nanmin(Fc, axis=1))})
SM = pd.DataFrame(summ)
SM.to_csv(out_dir / ('residual_shape_summary_%s.csv' % tag), index=False, float_format='%.2f')
print(SM.to_string(index=False))

# ------------------------------------------------------------------ STEP 3 ---
fig, axs = plt.subplots(2, 3, figsize=(13, 9), gridspec_kw={'height_ratios': [1.4, 1]})
for j, sn in enumerate(SECT):
    ax = axs[0, j]
    for k in TERC:
        P = 100 * PROF[sn][(R.terc == k).to_numpy()]
        ok = np.isfinite(P).mean(axis=0) >= .5
        z = C['depth'][ok]
        ax.fill_betweenx(z, np.nanpercentile(P[:, ok], 25, axis=0), np.nanpercentile(P[:, ok], 75, axis=0),
                         color=TCOL[k], alpha=.15, lw=0)
        ax.plot(np.nanmedian(P[:, ok], axis=0), z, color=TCOL[k], lw=2, label='%s residence' % k)
    ax.axvline(0, color='k', lw=.6)
    ax.invert_yaxis()
    ax.set_xlabel('residual width-mean u [cm/s] (+ into cove)')
    ax.set_title('%s  layered (median, IQR)' % sn, loc='left', fontsize=10)
    ax.grid(alpha=.3)
    ax = axs[1, j]
    x = C[sn + '_x']
    for k in TERC:
        Fc = 100 * FACE[sn][(R.terc == k).to_numpy()]
        ax.fill_between(x, np.nanpercentile(Fc, 25, axis=0), np.nanpercentile(Fc, 75, axis=0), color=TCOL[k],
                        alpha=.15, lw=0)
        ax.plot(x, np.nanmedian(Fc, axis=0), '-o', ms=3, color=TCOL[k], lw=2)
    ax.axhline(0, color='k', lw=.6)
    ax.set_xlabel('across section from north [km]')
    ax.set_title('%s  lateral: face depth-mean residual u' % sn, loc='left', fontsize=10)
    ax.grid(alpha=.3)
axs[0, 0].set_ylabel('depth below surface [m]')
axs[1, 0].set_ylabel('residual u [cm/s] (+ into cove)')
axs[0, 0].legend(fontsize=8, frameon=False)
fig.suptitle('Residual (lunar-day mean) flow in the first %g d after release, by pc_lj residence tercile (%s, 2024)'
             % (args.win, args.res), fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / ('residual_shape_%s.png' % tag), dpi=150, transparent=True)
plt.close(fig)

PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33',
          'other': '0.5', 'none': '#DDDDDD'}
fig, axs = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
for i, kind in enumerate(['layered', 'lateral']):
    for j, sn in enumerate(SECT):
        ax = axs[i, j]
        bot = np.zeros(3)
        for k in PK:
            v = PS.loc[(kind, sn)].reindex(TERC)[k].to_numpy()
            ax.bar(TERC, v, bottom=bot, color=PATCOL[k], edgecolor='w', lw=.5, label=k)
            for x in range(3):
                if v[x] > .06:
                    ax.text(x, bot[x] + v[x] / 2, '%d' % round(100 * v[x]), ha='center', va='center', fontsize=8,
                            color='w' if k in ('io', 'oi', 'ioi') else 'k')
            bot += v
        ax.set_title('%s  %s' % (sn, kind), loc='left', fontsize=10)
        ax.set_ylim(0, 1)
axs[0, 2].legend(title='layered: surface down\nlateral: north to south', fontsize=8, title_fontsize=8,
                 bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
axs[1, 0].set_xlabel('residence tercile')
fig.suptitle('Residual flow pattern share in the first %g d after release, by pc_lj residence tercile (%s, 2024)'
             % (args.win, args.res), fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / ('residual_patterns_%s.png' % tag), dpi=150, transparent=True)
plt.close(fig)
print('saved', out_dir)
