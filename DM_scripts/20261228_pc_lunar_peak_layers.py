"""
Penn Cove: the peak flood and the peak ebb hour of every lunar day at pc_cp, pc_lj and pc_lp,
and how many layers the cross-channel averaged flow has at each section at that hour.

STEP 1  load the hourly section transport Q and the width-mean profile Uprof (u normal to the faces,
        + = into the cove, on depths every 0.5 m below the moving surface) of the three sections from
        20261110_pc_column_metrics/column_metrics.nc (pc_cove box, hourly ocean_his snapshots).
STEP 2  lunar days, exactly as 20261117_pc_every_flood_ebb.py: half-cycles = runs of one sign of the
        pc_lj Q (runs shorter than MIN_RUN h absorbed into the run before), 4 consecutive half-cycles
        (F E F E) per day, tiled from the baseline day's first flood (picks.csv, 2024-08-31 05:00).
STEP 3  per section and lunar day: peak flood hour = max Q of that section in the day, peak ebb hour =
        min Q (= the greater flood / ebb of the day, at the section's own peak hour, so the three
        sections can differ by an hour).
STEP 4  number of layers at each peak hour: runs of one sign in Uprof with |U| >= 1 cm/s, runs thinner
        than 2 m dropped, same-sign neighbours then merged (the 20261028_pc_mouth_interface.py rules,
        as in 20261110_pc_column_metrics_plot.py); 3 means 3 or more. pattern = sign of each run from
        the surface down (i = in, o = out), e.g. 'io' = in over out.
STEP 5  figures
        lunar_peak_layers.png   top: Q at the peak flood / ebb of each lunar day, each section;
                                below: one strip per section and phase, colour = number of layers
        lunar_peak_profiles_[flood|ebb].png   Uprof at each day's peak hour (x = lunar day, y = depth
                                below the surface), one row per section, number of layers strip above
STEP 6  pattern figures
        lunar_peak_patterns.png       the STEP 5 strips coloured by pattern (i, o, io, oi, ioi, oio, other)
        lunar_peak_pattern_share.png  share of each pattern in a centred running window of NWIN lunar
                                      days (about one spring-neap cycle), stacked; rows = sections,
                                      columns = flood | ebb
        lunar_peak_divide.png         two-layer days only: depth of the divide (zero crossing between
                                      the two runs, as 20261028) at each peak hour; colour = pattern,
                                      marker = phase; dashed = deepest Uprof depth of the section

INPUT  LO_output/DM_outs/20261110_pc_column_metrics/column_metrics.nc
       LO_output/DM_outs/20261113_pc_candidate_days/picks.csv
OUTPUT LO_output/DM_outs/20261228_pc_lunar_peak_layers/
       lunar_peak_layers.csv, lunar_peak_layers.png, lunar_peak_profiles_flood.png, lunar_peak_profiles_ebb.png,
       lunar_peak_patterns.png, lunar_peak_pattern_share.png, lunar_peak_divide.png

run 20261228_pc_lunar_peak_layers.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
import cmocean
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun

SECT = {'pc_cp': 15, 'pc_lj': 23, 'pc_lp': 30}   # box xi_u column of each section, head to mouth
CLOCK = 'pc_lj'                                  # section whose Q sets the half-cycles / lunar days
MIN_RUN = 3                                      # half-cycles shorter than this [h] are slack jitter
UMIN, HMIN = 0.01, 2.0                           # run rules of 20261028_pc_mouth_interface.py
NLCOL = {0: '0.9', 1: '#BBBBBB', 2: '#0077BB', 3: '#EE7733'}
PCOL = {'flood': '#0077BB', 'ebb': '#CC3311'}
PATCOL = {'i': '#88CCEE', 'o': '#EE9988', 'io': '#004488', 'oi': '#AA3377', 'ioi': '#228833', 'oio': '#DDAA33', 'other': '0.5'}
PATLAB = {'i': 'i  (all in)', 'o': 'o  (all out)', 'io': 'io  (in over out)', 'oi': 'oi  (out over in)',
          'ioi': 'ioi', 'oio': 'oio', 'other': 'other (4+ layers)'}
NWIN = 15                                        # running window [lunar days] for the pattern shares

Ldir = Lfun.Lstart(gridname='wb1')
cm_fn = Ldir['LOo'] / 'DM_outs' / '20261110_pc_column_metrics' / 'column_metrics.nc'
pick_fn = Ldir['LOo'] / 'DM_outs' / '20261113_pc_candidate_days' / 'picks.csv'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_pc_lunar_peak_layers'
Lfun.make_dir(out_dir)

# ------------------------------------------------------------------ STEP 1: load
d = xr.open_dataset(cm_fn)
ot = pd.DatetimeIndex(d.time.values)
DG = d.depth.values
DZG = DG[1] - DG[0]
Q = {sn: d.Q.sel(col=c).values for sn, c in SECT.items()}                 # (t,) + = into the cove
UP = {sn: d.Uprof.sel(col=c).values.astype(float) for sn, c in SECT.items()}   # (t, depth)
d.close()
print('%s: %d hours, %s to %s' % (cm_fn.name, len(ot), ot[0], ot[-1]))

# ------------------------------------------------------------------ STEP 2: lunar days from the CLOCK section Q
def runs(x):
    """[(start, stop), ...] of constant x (stop exclusive)"""
    k = np.flatnonzero(np.diff(x) != 0) + 1
    return list(zip(np.r_[0, k], np.r_[k, len(x)]))


sg = np.sign(Q[CLOCK])
for a, b in runs(sg):
    if b - a < MIN_RUN:
        sg[a:b] = 0
sg = pd.Series(sg).replace(0, np.nan).ffill().bfill().to_numpy()
HC = runs(sg)[1:-1]                                      # first and last runs are partial
hc_sign = np.array([sg[a] for a, b in HC])
hc_a = np.array([a for a, b in HC])
picks = pd.read_csv(pick_fn, parse_dates=['t0', 't1']).set_index('case')
ia = np.flatnonzero((ot[hc_a] == picks.loc['baseline', 't0']) & (hc_sign == 1))
assert len(ia) == 1, 'baseline t0 is not a flood start of this Q'
hc_day = (np.arange(len(HC)) - ia[0]) // 4
first = np.flatnonzero(hc_sign == 1)[0]                  # whole days only: start on a flood, 4 half-cycles each
DAYS = []                                                # [(day start hour, day stop hour), ...]
for dd in np.unique(hc_day):
    i = np.flatnonzero(hc_day == dd)
    if len(i) == 4 and hc_sign[i[0]] == 1 and i[-1] + 1 < len(HC):
        DAYS.append((hc_a[i[0]], hc_a[i[-1] + 1]))
DAYS = np.array(DAYS)
dlen = DAYS[:, 1] - DAYS[:, 0]
print('%d lunar days, length median %.0f h, min %d, max %d h' % (len(DAYS), np.median(dlen), dlen.min(), dlen.max()))


# ------------------------------------------------------------------ STEP 3 + 4: peak hours and number of layers
def runs_of(U):
    """[[sign, top_index, bottom_index], ...] after the 1 cm/s / 2 m rules (copied from 20261110_pc_column_metrics_plot.py)"""
    s = np.where(np.isfinite(U) & (np.abs(U) >= UMIN), np.sign(U), 0)
    rr = []
    for n, s_ in enumerate(s):
        if s_ == 0:
            continue
        if rr and rr[-1][0] == s_ and rr[-1][2] == n - 1:
            rr[-1][2] = n
        else:
            rr.append([s_, n, n])
    rr = [r for r in rr if (r[2] - r[1] + 1) * DZG >= HMIN]
    merged = []
    for r in rr:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    return merged


def divide(U, r):
    """zero crossing between the upper run r[0] and the lower run r[1] [m below the surface] (as 20261028)"""
    a, b = r[0][2], r[1][1]
    seg, dd = U[a:b + 1], DG[a:b + 1]
    k = np.flatnonzero(np.sign(seg[:-1]) != np.sign(seg[1:]))
    if len(k):
        k = k[0]
        return dd[k] + (dd[k + 1] - dd[k]) * seg[k] / (seg[k] - seg[k + 1])
    return 0.5 * (dd[0] + dd[-1])


rows = []
for k, (a, b) in enumerate(DAYS):
    for sn in SECT:
        for phase, pick in [('flood', np.argmax), ('ebb', np.argmin)]:
            t = a + pick(Q[sn][a:b])
            r = runs_of(UP[sn][t])
            rows.append(dict(day=k, day_t0=ot[a], day_t1=ot[b], sect=sn, phase=phase, t_peak=ot[t], Q_peak=Q[sn][t],
                             NL=min(len(r), 3), pattern=''.join('i' if x[0] > 0 else 'o' for x in r),
                             d_int=divide(UP[sn][t], r) if len(r) == 2 else np.nan,
                             H=DG[np.isfinite(UP[sn][t])].max() + DZG / 2))
R = pd.DataFrame(rows)
R.to_csv(out_dir / 'lunar_peak_layers.csv', index=False, float_format='%.1f')

for sn in SECT:
    for phase in PCOL:
        g = R[(R.sect == sn) & (R.phase == phase)]
        print('%-5s %-5s n %d  layers 1 / 2 / 3+: %3.0f / %3.0f / %3.0f %%   top patterns: %s'
              % (sn, phase, len(g), *[100 * (g.NL == n).mean() for n in (1, 2, 3)],
                 ', '.join('%s %.0f%%' % (p, 100 * f) for p, f in g.pattern.value_counts(normalize=True).head(4).items())))

# ------------------------------------------------------------------ STEP 5: figures
xe = ot[np.r_[DAYS[:, 0], DAYS[-1, 1]]].to_numpy()              # lunar day edges (days are tiled, so contiguous)
cmapN = ListedColormap([NLCOL[n] for n in range(4)])
normN = BoundaryNorm(np.arange(-0.5, 4), 4)
SCOL = {'pc_cp': '#88CCEE', 'pc_lj': '#44AA99', 'pc_lp': '#332288'}
plt.rcParams.update({'font.size': 12})


def strip(ax, sn, phase, label=True):
    """one row of colour cells, number of layers at each lunar day's peak hour"""
    g = R[(R.sect == sn) & (R.phase == phase)].sort_values('day')
    ax.pcolormesh(xe, [0, 1], g.NL.to_numpy()[None, :], cmap=cmapN, norm=normN, shading='flat', rasterized=True)
    ax.set_yticks([])
    if label:
        ax.set_ylabel('%s\n%s' % (sn, phase), rotation=0, ha='right', va='center', color=PCOL[phase], fontweight='bold')


def nl_legend(ax):
    h = [plt.Rectangle((0, 0), 1, 1, color=NLCOL[n]) for n in (1, 2, 3)]
    ax.legend(h, ['1 layer', '2 layers', '3+ layers'], ncol=3, loc='lower left', bbox_to_anchor=(0, 1.02), frameon=False)


# lunar_peak_layers.png
fig = plt.figure(figsize=(18, 11), layout='constrained')
gs = fig.add_gridspec(1 + 2 * len(SECT), 1, height_ratios=[6] + [1] * 2 * len(SECT))
ax0 = fig.add_subplot(gs[0])
for sn in SECT:
    for phase in PCOL:
        g = R[(R.sect == sn) & (R.phase == phase)].sort_values('day')
        ax0.plot(g.t_peak, g.Q_peak, '-', color=SCOL[sn], lw=0.8, label=sn if phase == 'flood' else None)
ax0.axhline(0, color='0.4', lw=0.8)
ax0.set_ylabel('Q at the peak hour [m$^3$ s$^{-1}$]\n← ebb (out) | flood (in) →')
ax0.grid(color='lightgray', linestyle='--', alpha=0.5)
ax0.legend(loc='upper right', ncol=3, frameon=False)
ax0.set_xlim(xe[0], xe[-1])
ax0.set_title('Penn Cove, peak flood and peak ebb of every lunar day (greater of each), wb1_t0_xn11abbur00, hourly ocean_his',
              fontweight='bold')
axs = []
for r, (sn, phase) in enumerate([(sn, ph) for sn in SECT for ph in PCOL]):
    ax = fig.add_subplot(gs[1 + r], sharex=ax0)
    strip(ax, sn, phase)
    if r < 2 * len(SECT) - 1:
        ax.tick_params(labelbottom=False)
    axs.append(ax)
ax0.tick_params(labelbottom=False)
nl_legend(axs[0])
out_fn = out_dir / 'lunar_peak_layers.png'
fig.savefig(out_fn, dpi=200, transparent=True)
plt.close(fig)
print('saved %s' % out_fn)

# lunar_peak_profiles_[phase].png
cmapU = cmocean.cm.balance_r                             # + (into the cove) blue
for phase in PCOL:
    UL = np.ceil(100 * np.nanpercentile(np.abs(np.concatenate([UP[sn][R[(R.sect == sn) & (R.phase == phase)].sort_values('day').t_peak.map(ot.get_loc)].ravel()
                                                                for sn in SECT])), 99))
    normU = TwoSlopeNorm(0, -UL, UL)
    fig = plt.figure(figsize=(18, 12), layout='constrained')
    gs = fig.add_gridspec(2 * len(SECT), 1, height_ratios=[1, 6] * len(SECT))
    ax_prev = None
    for r, sn in enumerate(SECT):
        g = R[(R.sect == sn) & (R.phase == phase)].sort_values('day')
        U = UP[sn][g.t_peak.map(ot.get_loc).to_numpy()]  # (day, depth)
        axs_ = fig.add_subplot(gs[2 * r], sharex=ax_prev)
        ax_prev = ax_prev or axs_
        strip(axs_, sn, phase, label=False)
        axs_.set_ylabel('layers', rotation=0, ha='right', va='center')
        axs_.tick_params(labelbottom=False)
        if r == 0:
            nl_legend(axs_)
        ax = fig.add_subplot(gs[2 * r + 1], sharex=ax_prev)
        de = np.r_[DG - DZG / 2, DG[-1] + DZG / 2]
        pc = ax.pcolormesh(xe, de, 100 * U.T, cmap=cmapU, norm=normU, shading='flat', rasterized=True)
        ax.set_ylim(de[np.flatnonzero(np.isfinite(U).any(axis=0))[-1] + 1], 0)
        ax.set_ylabel('%s\ndepth below the surface [m]' % sn, fontweight='bold')
        ax.set_xlim(xe[0], xe[-1])
        if r < len(SECT) - 1:
            ax.tick_params(labelbottom=False)
    fig.colorbar(pc, ax=fig.axes, shrink=0.5, pad=0.01, extend='both',
                 label='cross-channel averaged u [cm s$^{-1}$]   OUT ← | → IN')
    fig.suptitle('Penn Cove, width-mean u at the peak %s hour of every lunar day (greater %s, each section\'s own peak hour), '
                 'wb1_t0_xn11abbur00' % (phase, phase), fontweight='bold')
    out_fn = out_dir / ('lunar_peak_profiles_%s.png' % phase)
    fig.savefig(out_fn, dpi=200, transparent=True)
    plt.close(fig)
    print('saved %s' % out_fn)

# ------------------------------------------------------------------ STEP 6: pattern figures
PATS = list(PATCOL)
R['pat'] = np.where(R.pattern.isin(PATS[:-1]), R.pattern, 'other')
cmapP = ListedColormap([PATCOL[p] for p in PATS])
normP = BoundaryNorm(np.arange(-0.5, len(PATS)), len(PATS))
ROWS6 = [(sn, ph) for sn in SECT for ph in PCOL]


def pat_legend(ax, ncol=7):
    h = [plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PATS]
    ax.legend(h, [PATLAB[p] for p in PATS], ncol=ncol, loc='lower left', bbox_to_anchor=(0, 1.02), frameon=False)


# lunar_peak_patterns.png
fig, axs = plt.subplots(len(ROWS6), 1, figsize=(18, 8), layout='constrained', sharex=True)
for ax, (sn, phase) in zip(axs, ROWS6):
    g = R[(R.sect == sn) & (R.phase == phase)].sort_values('day')
    ax.pcolormesh(xe, [0, 1], g.pat.map(PATS.index).to_numpy()[None, :], cmap=cmapP, norm=normP, shading='flat', rasterized=True)
    ax.set_yticks([])
    ax.set_ylabel('%s\n%s' % (sn, phase), rotation=0, ha='right', va='center', color=PCOL[phase], fontweight='bold')
axs[0].set_xlim(xe[0], xe[-1])
pat_legend(axs[0])
fig.suptitle('Penn Cove, layer pattern (surface down, i = in, o = out) at the peak flood / ebb of every lunar day, wb1_t0_xn11abbur00',
             fontweight='bold')
out_fn = out_dir / 'lunar_peak_patterns.png'
fig.savefig(out_fn, dpi=200, transparent=True)
plt.close(fig)
print('saved %s' % out_fn)

# lunar_peak_pattern_share.png
fig, axs = plt.subplots(len(SECT), 2, figsize=(18, 11), layout='constrained', sharex=True, sharey=True)
for r, sn in enumerate(SECT):
    for c, phase in enumerate(PCOL):
        ax = axs[r, c]
        g = R[(R.sect == sn) & (R.phase == phase)].sort_values('day')
        oh = pd.get_dummies(g.pat).reindex(columns=PATS, fill_value=0).astype(float)
        sh = oh.rolling(NWIN, center=True, min_periods=NWIN // 2 + 1).mean()
        ax.stackplot(g.day_t0, 100 * sh.T.to_numpy(), colors=[PATCOL[p] for p in PATS], lw=0)
        ax.set_ylim(0, 100)
        ax.set_xlim(xe[0], xe[-1])
        ax.grid(color='lightgray', linestyle='--', alpha=0.5)
        if c == 0:
            ax.set_ylabel('%s\nshare of lunar days [%%]' % sn, fontweight='bold')
        if r == 0:
            ax.set_title('peak %s' % phase, color=PCOL[phase], fontweight='bold')
        ax.tick_params(axis='x', labelrotation=30)
h = [plt.Rectangle((0, 0), 1, 1, color=PATCOL[p]) for p in PATS]
fig.legend(h, [PATLAB[p] for p in PATS], ncol=7, loc='outside lower center', frameon=False)
fig.suptitle('Penn Cove, share of each layer pattern at the peak flood / ebb, centred running %d lunar days, wb1_t0_xn11abbur00'
             % NWIN, fontweight='bold')
out_fn = out_dir / 'lunar_peak_pattern_share.png'
fig.savefig(out_fn, dpi=200, transparent=True)
plt.close(fig)
print('saved %s' % out_fn)

# lunar_peak_divide.png
MK = {'flood': 'o', 'ebb': '^'}
fig, axs = plt.subplots(len(SECT), 1, figsize=(18, 11), layout='constrained', sharex=True)
for ax, sn in zip(axs, SECT):
    for phase in PCOL:
        for p in ['io', 'oi']:
            g = R[(R.sect == sn) & (R.phase == phase) & (R.pattern == p)]
            ax.plot(g.t_peak, g.d_int, MK[phase], ms=4, mfc=PATCOL[p] if phase == 'flood' else 'none', mec=PATCOL[p], mew=1,
                    label='%s, %s' % (phase, PATLAB[p]))
    g = R[R.sect == sn]
    ax.plot(g.sort_values('t_peak').t_peak, g.sort_values('t_peak').H, '--', color='0.5', lw=0.6)
    ax.set_ylim(g.H.max() + 0.5, 0)
    ax.set_xlim(xe[0], xe[-1])
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.set_ylabel('%s\ndivide [m below the surface]' % sn, fontweight='bold')
axs[0].legend(ncol=4, loc='lower left', bbox_to_anchor=(0, 1.02), frameon=False)
fig.suptitle('Penn Cove, depth of the two-layer divide at the peak flood (filled) / ebb (open) of every lunar day, two-layer days only, '
             'wb1_t0_xn11abbur00', fontweight='bold')
out_fn = out_dir / 'lunar_peak_divide.png'
fig.savefig(out_fn, dpi=200, transparent=True)
plt.close(fig)
print('saved %s' % out_fn)

for sn in SECT:
    for phase in PCOL:
        for p in ['io', 'oi']:
            g = R[(R.sect == sn) & (R.phase == phase) & (R.pattern == p)]
            print('%-5s %-5s %-2s n %3d  divide median %.1f m [%.1f-%.1f]'
                  % (sn, phase, p, len(g), g.d_int.median(), *g.d_int.quantile([.25, .75])))
