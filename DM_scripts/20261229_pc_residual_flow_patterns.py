"""
Penn Cove, wb1_t0_xn11abbur00 2024-25: the pattern of the RESIDUAL (lunar-day mean) flow at pc_cp / pc_lj /
pc_lp, against wind (same and previous lunar day) and stratification. Residual counterpart of
20261228_pc_wind_flow_patterns.py, 20261228_pc_strat_flow_patterns.py and 20261229_pc_strat_wind_flow_patterns.py.

LUNAR DAYS  the 694 days of 20261228_pc_lunar_peak_layers.py (day_t0 <= t < day_t1, F E F E at pc_lj).

TWO PATTERNS per section and lunar day, both + = into the cove, i = in, o = out:
  layered  width-mean u profile (column_metrics.nc Uprof, hourly his snapshots, depths every 0.5 m below the
           moving surface) averaged over the lunar day; layers by the 20261028 rules (|U| >= 1 cm/s, run >= 2 m,
           same-sign neighbours merged); pattern read surface down. 'none' = no run passes.
  lateral  depth-mean u of each face (tef2 extractions_avg q summed over z / face area, hourly averages),
           averaged over the lunar day (mean q / mean area); runs across the section by the same rules with
           |u| >= 1 cm/s and run >= 2 faces; pattern read NORTH to SOUTH (face p = 0 is north at all three).
Patterns not in i, o, io, oi, ioi, oio, none go to 'other'.

DRIVERS per lunar day
  wind   Godin cove stress (tau_cove.npz) averaged over the lunar day; 'prev' = the same for the previous lunar
         day (only where it ends where this one starts). Classes as before (TTH = 0.01 Pa): up-/down-cove on the
         along-cove component, calm = both within TTH, cross only = the rest. Strat x wind uses along-cove only
         (calm = |along| <= TTH).
  N2     the section's own Godin cross-section mean N2 (20261228_pc_N2_sections_ts daily csv) at the lunar-day
         midpoint; quintiles, and low / high = below / above the section median.

FIGURES  LO_output/DM_outs/20261229_pc_residual_flow_patterns/
  [layered|lateral]_by_wind.png         rows = sections, columns = same-day | previous-day wind class
  [layered|lateral]_by_N2.png           columns = sections, N2 quintiles
  [layered|lateral]_by_strat_wind.png   rows = sections, columns = same-day | previous-day; low / high N2 x wind
  residual_days.csv                     one row per section and lunar day (patterns, drivers)
  residual_patterns.csv                 shares and n behind every bar

run 20261229_pc_residual_flow_patterns.py
"""
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

warnings.simplefilter('ignore')
SECT = {'pc_cp': 15, 'pc_lj': 23, 'pc_lp': 30}        # column_metrics col of each section
TTH = 0.01
UMIN, HMIN, PMIN = 0.01, 2.0, 2                        # 1 cm/s; 2 m (layered); 2 faces (lateral)
CLASSES = ['down-cove', 'calm', 'cross only', 'up-cove']
WCLS = ['down-cove', 'calm', 'up-cove']
SCLS = ['low N²', 'high N²']
PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33',
          'other': '0.5', 'none': '#DDDDDD'}
PK = list(PATCOL)
PATLAB = {'layered': {'i': 'i (all in)', 'o': 'o (all out)', 'io': 'io (in over out)', 'oi': 'oi (out over in)',
                      'ioi': 'ioi', 'oio': 'oio', 'other': 'other (4+)', 'none': 'none (< 1 cm/s)'},
          'lateral': {'i': 'i (all in)', 'o': 'o (all out)', 'io': 'io (in north, out south)',
                      'oi': 'oi (out north, in south)', 'ioi': 'ioi', 'oio': 'oio', 'other': 'other (4+)',
                      'none': 'none (< 1 cm/s)'}}
KDESC = {'layered': 'width-mean profile, surface down', 'lateral': 'depth-mean u per face, north to south'}
LAGLAB = {'same': 'wind over the same lunar day', 'prev': 'wind over the previous lunar day'}

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_residual_flow_patterns'
Lfun.make_dir(out_dir)
ex_dir = Ldir['LOo'] / 'extract' / 'wb1_t0_xn11abbur00' / 'tef2' / 'extractions_avg_2024.01.01_2025.12.31'


def runs_of(U, dz, nmin):
    """[[sign, i0, i1], ...]: runs of one sign with |U| >= UMIN at least nmin*dz long, same-sign neighbours merged"""
    s = np.where(np.isfinite(U) & (np.abs(U) >= UMIN), np.sign(U), 0)
    rr = []
    for n, s_ in enumerate(s):
        if s_ == 0:
            continue
        if rr and rr[-1][0] == s_ and rr[-1][2] == n - 1:
            rr[-1][2] = n
        else:
            rr.append([s_, n, n])
    rr = [r for r in rr if (r[2] - r[1] + 1) >= nmin]
    merged = []
    for r in rr:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    return merged


def pattern(U, nmin):
    p = ''.join('i' if r[0] > 0 else 'o' for r in runs_of(U, None, nmin)) or 'none'
    return p if p in PK else 'other'


# ------------------------------------------------------------------ lunar days
L = pd.read_csv(DM / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['day_t0', 'day_t1'])
D = L.drop_duplicates('day')[['day', 'day_t0', 'day_t1']].sort_values('day_t0').reset_index(drop=True)
D['t_mid'] = D.day_t0 + (D.day_t1 - D.day_t0) / 2
D['contig'] = np.r_[False, (D.day_t0.to_numpy()[1:] == D.day_t1.to_numpy()[:-1])]
print('%d lunar days, %d follow on from the previous one' % (len(D), D.contig.sum()))

# ------------------------------------------------------------------ wind per lunar day (same, previous)
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
W = pd.DataFrame({'al': zfun.lowpass(zt['tau'].astype(float), f='godin'),
                  'cr': zfun.lowpass(zt['tau_cr'].astype(float), f='godin')}, index=pd.DatetimeIndex(zt['t']))
for c in ['al', 'cr']:
    D[c] = [W[c][(W.index >= a) & (W.index < b)].mean() for a, b in zip(D.day_t0, D.day_t1)]
    D[c + '_prev'] = np.where(D.contig, D[c].shift(1), np.nan)


def wclass(al, cr):
    c = np.where(al > TTH, 'up-cove', np.where(al < -TTH, 'down-cove', 'cross only'))
    c = np.where((np.abs(al) <= TTH) & (np.abs(cr) <= TTH), 'calm', c)
    return np.where(np.isfinite(al) & np.isfinite(cr), c, None)


def wclass3(al):
    return np.where(np.isfinite(al), np.where(al > TTH, 'up-cove', np.where(al < -TTH, 'down-cove', 'calm')), None)


for lag, suf in [('same', ''), ('prev', '_prev')]:
    D['cls_' + lag] = wclass(D['al' + suf].to_numpy(), D['cr' + suf].to_numpy())
    D['cls3_' + lag] = wclass3(D['al' + suf].to_numpy())

# ------------------------------------------------------------------ N2 at the lunar-day midpoint
N = pd.read_csv(DM / '20261228_pc_N2_sections_ts' / 'N2_sections_daily.csv', header=[0, 1], index_col=0, parse_dates=True)
tn = N.index.to_numpy().astype('datetime64[s]').astype(float)
tm = D.t_mid.to_numpy().astype('datetime64[s]').astype(float)

# ------------------------------------------------------------------ residual patterns per section and lunar day
cm = xr.open_dataset(DM / '20261110_pc_column_metrics' / 'column_metrics.nc')
tc = pd.DatetimeIndex(cm.time.values)
DZG = float(cm.depth[1] - cm.depth[0])
rows = []
for sn, col in SECT.items():
    UP = cm.Uprof.sel(col=col).values.astype(float)                         # (t, depth)
    ex = xr.open_dataset(ex_dir / (sn + '.nc'))
    te = pd.DatetimeIndex(ex.time.values)
    qf = -ex.q.values.sum(axis=1)                                            # (t, p) m3/s, + = into the cove
    af = ex.DZ.values.sum(axis=1) * ex.dd.values[None, :]                    # (t, p) face area
    ex.close()
    y = N[(sn, 'xsec')].to_numpy()
    ok = np.isfinite(y)
    n2 = np.interp(tm, tn[ok], y[ok], left=np.nan, right=np.nan) * 1e3      # [1e-3 s-2]
    for k, r in D.iterrows():
        mc = (tc >= r.day_t0) & (tc < r.day_t1)
        me = (te >= r.day_t0) & (te < r.day_t1)
        U = np.nanmean(UP[mc], axis=0)
        ul = qf[me].mean(axis=0) / af[me].mean(axis=0)
        rows.append(dict(day=r.day, sect=sn, layered=pattern(U, int(round(HMIN / DZG))), lateral=pattern(ul, PMIN),
                         Umax=np.nanmax(np.abs(U)), ulat_max=np.abs(ul).max(), N2=n2[k]))
cm.close()
R = pd.DataFrame(rows).merge(D.drop(columns=['t_mid']), on='day')
med = R.groupby('sect').N2.transform('median')
R['scls'] = np.where(R.N2.isna(), None, np.where(R.N2 > med, 'high N²', 'low N²'))
R.to_csv(out_dir / 'residual_days.csv', index=False, float_format='%.5g')
for kind in ['layered', 'lateral']:
    print('\n%s pattern shares [%%]' % kind)
    print((pd.crosstab(R.sect, R[kind], normalize='index') * 100).reindex(columns=PK, fill_value=0).round(0).to_string())


# ------------------------------------------------------------------ plotting helpers
def shares(g, kind, by, order):
    n = g.groupby(by).size().reindex(order, fill_value=0)
    s = (pd.crosstab(g[by], g[kind]).reindex(index=order, columns=PK, fill_value=0).div(n.replace(0, np.nan), axis=0) * 100)
    return s, n


def bars(ax, s, n, y=None, title=None):
    y = np.arange(len(s)) if y is None else y
    left = np.zeros(len(s))
    for p in PK:
        ax.barh(y, s[p].fillna(0), left=left, color=PATCOL[p], height=0.8, lw=0)
        left += s[p].fillna(0).to_numpy()
    ax.set_yticks(y, ['%s (%d)' % (k, n[k]) for k in s.index])
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(axis='x', color='0.85', lw=0.6)
    if title:
        ax.set_title(title, loc='left', fontsize=10, fontweight='bold')


def finish(fig, kind, title, fn):
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PK], [PATLAB[kind][p] for p in PK], ncol=8,
               loc='outside lower center', frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out_dir / fn, dpi=200, transparent=True)
    plt.close(fig)


out = []
plt.rcParams.update({'font.size': 10})
ORDER = ['%s, %s' % (s, w) for s in SCLS for w in WCLS]
for kind in ['layered', 'lateral']:
    head = 'Penn Cove, %s pattern of the lunar-day mean (residual) flow (%s; i = in, o = out)' % (kind, KDESC[kind])

    # by wind class, same | previous lunar day
    fig, axs = plt.subplots(len(SECT), 2, figsize=(13, 8), layout='constrained', sharex=True)
    for r, sn in enumerate(SECT):
        for c, lag in enumerate(['same', 'prev']):
            g = R[(R.sect == sn) & R['cls_' + lag].notna()]
            s, n = shares(g, kind, 'cls_' + lag, CLASSES)
            bars(axs[r, c], s, n, title='%s, %s' % (sn, LAGLAB[lag]))
            out += [dict(kind=kind, by='wind', lag=lag, sect=sn, group=k, n=n[k], **s.loc[k].round(1).to_dict()) for k in CLASSES]
    for ax in axs[-1]:
        ax.set_xlabel('share of lunar days [%]   (n in brackets)')
    finish(fig, kind, head + '\nby lunar-day mean Godin cove stress: up- / down-cove = along > +%.2f / < −%.2f Pa, calm = both '
           'within ±%.2f Pa, cross only = the rest; wb1_t0_xn11abbur00 2024-25' % (TTH, TTH, TTH), '%s_by_wind.png' % kind)

    # by N2 quintile
    fig, axs = plt.subplots(1, len(SECT), figsize=(15, 4.2), layout='constrained', sharex=True)
    for c, sn in enumerate(SECT):
        g = R[(R.sect == sn) & R.N2.notna()].copy()
        _, e = pd.qcut(g.N2, 5, retbins=True)
        lab = ['Q%d  %.2f–%.2f' % (k + 1, a, b) for k, (a, b) in enumerate(zip(e[:-1], e[1:]))]
        g['bin'] = pd.qcut(g.N2, 5, labels=lab)
        s, n = shares(g, kind, 'bin', lab)
        bars(axs[c], s, n, title=sn)
        axs[c].set_xlabel('share of lunar days [%]')
        out += [dict(kind=kind, by='N2', lag='', sect=sn, group=k, n=n[k], **s.loc[k].round(1).to_dict()) for k in lab]
    finish(fig, kind, head + '\nby quintile of the section\'s Godin cross-section N² [10$^{-3}$ s$^{-2}$] at the lunar-day '
           'midpoint (low on top); wb1_t0_xn11abbur00 2024-25', '%s_by_N2.png' % kind)

    # strat x wind, same | previous lunar day
    fig, axs = plt.subplots(len(SECT), 2, figsize=(13, 9), layout='constrained', sharex=True)
    for r, sn in enumerate(SECT):
        for c, lag in enumerate(['same', 'prev']):
            g = R[(R.sect == sn) & R['cls3_' + lag].notna() & R.scls.notna()].copy()
            g['grp'] = g.scls + ', ' + g['cls3_' + lag]
            s, n = shares(g, kind, 'grp', ORDER)
            bars(axs[r, c], s, n, y=np.r_[0:3, 3.6:6.6], title='%s, %s' % (sn, LAGLAB[lag]))
            out += [dict(kind=kind, by='strat_wind', lag=lag, sect=sn, group=k, n=n[k], **s.loc[k].round(1).to_dict())
                    for k in ORDER]
    for ax in axs[-1]:
        ax.set_xlabel('share of lunar days [%]   (n in brackets)')
    finish(fig, kind, head + '\nby stratification (below / above the section median of Godin cross-section N²) and wind\n'
           '(lunar-day mean along-cove stress: up- / down-cove > +%.2f / < −%.2f Pa, calm within ±%.2f Pa)'
           % (TTH, TTH, TTH), '%s_by_strat_wind.png' % kind)

P = pd.DataFrame(out)
P.to_csv(out_dir / 'residual_patterns.csv', index=False)
pd.set_option('display.width', 220)
print(P[['kind', 'by', 'lag', 'sect', 'group', 'n'] + PK].to_string(index=False))
print('saved to %s' % out_dir)
