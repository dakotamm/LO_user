"""
Is WIND what makes the Penn Cove mouth lobe (lateral exchange, in north / out south) stronger, and in particular
the seasonal north/south wind along Saratoga Passage?  Mac only, wb1_t0_xn11abbur00 2024-2025, daily subtidal.

INPUT   the daily table of 20261229_pc_lobe_drivers.py (daily_ztop20_zsal20_mid.csv): lobe Q_DU / Q_BC at pc_lp and
        pc_lj (Godin-first, signed by the mean pattern, + = normal lobe), and the model stress (Godin, 12:30).
WIND AXES  the Saratoga-head stress (segment pc_lp_p, tau_ew / tau_ns) rotated onto its own principal axis
        (the wind is steered by the passage): tau_along + toward the NNW (up Saratoga), tau_cross + toward the ENE.
        Printed: the axis bearing, its variance share, and how these map onto the cove axes (tau_al, tau_cr).
BLOCKS  1 monthly cycle of the wind and the lobe (each year)
        2 response curves: lobe mean in bins of tau_along / tau_cross, per hydrologic season
        3 lagged r, deseasoned (30 d running mean removed), wind leads -3 .. +7 d, Bretherton n_eff
        4 can wind make the seasonal cycle?  event-scale slopes (deseasoned regression on tau_along, tau_cross,
          lags 0 and 1 d) x the monthly wind climatology -> wind-predicted monthly lobe cycle vs observed
        5 event composites: strong NNW, SSE and ENE wind events, lobe anomaly vs day from the stress peak

SEASONS  -season fixed: storm Nov-Feb / transition Mar-Apr / freshet May-Jul / low flow Aug-Oct (fixed months)
         -season flow : flow_seasons.py = 3-river 30-day centred mean flow split at its 2024-2025 terciles
                        (high / moderate / low flow); outputs get the suffix _flow, and the monthly figures lose
                        their month shading (a class is not a month)
         4b (both): each season's observed mean lobe anomaly vs the wind-predicted one (same event slopes)

OUTPUT LO_output/DM_outs/20261229_pc_lobe_wind/
run 20261229_pc_lobe_wind.py [-season fixed|flow]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from lo_tools import Lfun

parser = argparse.ArgumentParser()
parser.add_argument('-season', default='fixed', choices=['fixed', 'flow'])
SEASON = parser.parse_args().season
SUF = '' if SEASON == 'fixed' else '_flow'
Ldir = Lfun.Lstart(gridname='wb1')
in_csv = Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_lobe_wind'
out_dir.mkdir(parents=True, exist_ok=True)
DF = pd.read_csv(in_csv, index_col=0, parse_dates=True)

SH = {'storm': [11, 12, 1, 2], 'transition': [3, 4], 'freshet': [5, 6, 7], 'low flow': [8, 9, 10]}
HC = {'storm': '#0072B2', 'transition': '#009E73', 'freshet': '#E69F00', 'low flow': '#D55E00'}
DF['hs'] = [[k for k, v in SH.items() if m in v][0] for m in DF.index.month]
SEAS, SCOL = list(SH), dict(HC)
if SEASON == 'flow':
    from flow_seasons import flow_seasons, FS_ORDER, FS_COL
    FC, _, THR = flow_seasons()
    DF['hs'] = FC.reindex(DF.index.normalize()).to_numpy()
    SEAS, SCOL = FS_ORDER, FS_COL
    print('flow seasons, thresholds %.0f / %.0f m3/s:' % tuple(THR), DF.hs.value_counts().to_dict())
LOBE = [('pc_lp_Q_DU', 'pc_lp lobe DU'), ('pc_lp_Q_BC', 'pc_lp lobe BC'), ('pc_lj_Q_DU', 'pc_lj lobe DU'), ('pc_lj_Q_BC', 'pc_lj lobe BC')]
LY = [c for c, _ in LOBE]

# ------------------------------------------------------------------ BLOCK 0: wind onto the passage axis
C = np.cov(DF.tau_ew, DF.tau_ns)
w, v = np.linalg.eigh(C)
a = v[:, -1] * np.sign(v[1, -1])                           # major axis, pointed to the northern half
BRG = np.degrees(np.arctan2(a[0], a[1])) % 360               # bearing of + along, deg from N
br, bx = np.deg2rad(BRG), np.deg2rad(BRG + 90)
DF['ta'] = DF.tau_ew * np.sin(br) + DF.tau_ns * np.cos(br)   # + toward the NNW
DF['tx'] = DF.tau_ew * np.sin(bx) + DF.tau_ns * np.cos(bx)   # + toward the ENE
print('SP-head stress major axis: + toward %.0f deg (cross + toward %.0f deg), %.0f%% of daily variance'
      % (BRG, (BRG + 90) % 360, 100 * w[-1] / w.sum()))
print('r with the cove axes: along vs tau_cr %.2f, vs tau_al %.2f; cross vs tau_al %.2f, vs tau_cr %.2f'
      % tuple(np.corrcoef(DF[p], DF[q])[0, 1] for p, q in [('ta', 'tau_cr'), ('ta', 'tau_al'), ('tx', 'tau_al'), ('tx', 'tau_cr')]))
LA = 'along SP, + toward %.0f$^\\circ$ (NNW)' % BRG
LX = 'cross SP, + toward %.0f$^\\circ$ (ENE)' % ((BRG + 90) % 360)
DSEAS = DF[['ta', 'tx'] + LY].pipe(lambda d: d - d.rolling(30, center=True, min_periods=15).mean())


def neff_r(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = np.corrcoef(x, y)[0, 1]
    ac = lambda z: np.corrcoef(z[:-1], z[1:])[0, 1]
    ne = max(len(x) * (1 - ac(x) * ac(y)) / (1 + ac(x) * ac(y)), 3.0)
    t = r * np.sqrt((ne - 2) / max(1 - r ** 2, 1e-12))
    return r, ne, 2 * stats.t.sf(abs(t), ne - 2)


def shade_months(ax):
    if SEASON == 'flow':
        return
    for m in range(1, 13):
        s = [k for k, v_ in SH.items() if m in v_][0]
        ax.axvspan(m - 0.5, m + 0.5, color=1 - 0.12 * (1 - np.array(matplotlib.colors.to_rgb(HC[s]))), lw=0, zorder=0)


# ------------------------------------------------------------------ BLOCK 1: monthly cycle, each year
TH_N, TH_S = 0.02, -0.01                                       # Pa: a "toward NNW" / "toward SSE" day
MON = DF.groupby([DF.index.year, DF.index.month])
fig, axs = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout='constrained')
ax = axs[0, 0]
shade_months(ax)
for y, mk in [(2024, 'o-'), (2025, 's--')]:
    ax.plot(range(1, 13), MON.ta.mean().loc[y], mk, c='k', ms=4, lw=1.2, label='along %d' % y)
    ax.plot(range(1, 13), MON.tx.mean().loc[y], mk, c='#CC79A7', ms=4, lw=1.2, label='cross %d' % y)
ax.axhline(0, c='k', lw=0.5)
ax.set_ylabel('monthly mean stress [Pa]')
ax.set_title('(a) Saratoga-head stress: %s;\n%s' % (LA, LX), fontsize=9)
ax.legend(fontsize=7, ncol=2)
ax = axs[0, 1]
shade_months(ax)
nN = DF.groupby(DF.index.month).ta.apply(lambda s: (s > TH_N).mean() * 100)
nS = DF.groupby(DF.index.month).ta.apply(lambda s: (s < TH_S).mean() * 100)
ax.bar(np.arange(1, 13) - 0.2, nN, 0.4, color='#D55E00', label='along > %.2f Pa (toward NNW)' % TH_N)
ax.bar(np.arange(1, 13) + 0.2, nS, 0.4, color='#0072B2', label='along < %.2f Pa (toward SSE)' % TH_S)
ax.set_ylabel('% of days (both years)')
ax.set_title('(b) how often the along-SP wind blows each way', fontsize=9)
ax.legend(fontsize=7)
for ax, (c, lab) in zip(axs[1:].ravel(), LOBE):
    shade_months(ax)
    for y, mk in [(2024, 'o-'), (2025, 's--')]:
        ax.plot(range(1, 13), MON[c].mean().loc[y], mk, c='k', ms=4, lw=1.2, label=str(y))
    ax.axhline(0, c='k', lw=0.5)
    ax.set_ylabel('[m3/s]')
    ax.set_title('(%s) %s, monthly mean' % ('cdef'[LY.index(c)], lab), fontsize=9)
    ax.legend(fontsize=7)
for ax in axs[-1]:
    ax.set_xticks(range(1, 13), list('JFMAMJJASOND'))
for ax in axs.ravel():
    ax.grid(alpha=0.3)
fig.suptitle('Monthly cycle' + ('; shading = fixed-month season (storm blue, transition green, freshet orange, low flow red)' if SEASON == 'fixed' else ''), fontsize=10)
fig.savefig(out_dir / ('monthly_cycle%s.png' % SUF), dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ BLOCK 2: response curves by hydrologic season
BINS = {'ta': [-0.08, -0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.25],
        'tx': [-0.05, -0.01, -0.005, 0, 0.005, 0.01, 0.02, 0.04, 0.13]}
fig, axs = plt.subplots(2, 4, figsize=(17, 8), layout='constrained')
rows = []
for i, (wc, wl) in enumerate([('ta', LA), ('tx', LX)]):
    for j, (c, lab) in enumerate(LOBE):
        ax = axs[i, j]
        for s in SEAS + ['all']:
            d = DF if s == 'all' else DF[DF.hs == s]
            g = d.groupby(pd.cut(d[wc], BINS[wc]), observed=False)
            mx, my, n = g[wc].mean(), g[c].mean(), g[c].size()
            ok = n >= 5
            ax.plot(mx[ok], my[ok], 'o-' if s != 'all' else '-', c=SCOL.get(s, 'k'), ms=3.5, lw=1.4 if s != 'all' else 2.4,
                    label=s, zorder=3 if s == 'all' else 2)
            for b_, (xx, yy, nn) in enumerate(zip(mx, my, n)):
                rows.append({'wind': wc, 'lobe': c, 'season': s, 'bin': str(g[wc].mean().index[b_]), 'tau': xx, 'mean': yy, 'n': nn})
        ax.axhline(0, c='k', lw=0.5)
        ax.axvline(0, c='k', lw=0.5)
        ax.grid(alpha=0.3)
        ax.set_xlabel(wl + ' [Pa]', fontsize=8)
        ax.set_title(lab, fontsize=9)
    axs[i, 0].set_ylabel('lobe [m3/s]')
axs[0, 0].legend(fontsize=7, title='%s season' % SEASON, title_fontsize=7)
fig.suptitle('Lobe vs Saratoga-head stress, bin means (bins with >= 5 days), each %s season and all days (black)' % SEASON, fontsize=10)
fig.savefig(out_dir / ('response_curves%s.png' % SUF), dpi=200, transparent=True)
plt.close(fig)
pd.DataFrame(rows).to_csv(out_dir / ('response_curves%s.csv' % SUF), index=False)

# ------------------------------------------------------------------ BLOCK 3: lagged r, deseasoned
LAGS = np.arange(-3, 8)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, layout='constrained')
lrows = []
for ax, (wc, wl) in zip(axs, [('ta', LA), ('tx', LX)]):
    for k, (c, lab) in enumerate(LOBE):
        rr, pp = [], []
        for lg in LAGS:
            r, ne, p = neff_r(DSEAS[wc].shift(lg).to_numpy(), DSEAS[c].to_numpy())
            rr.append(r)
            pp.append(p)
            lrows.append({'wind': wc, 'lobe': c, 'lag_d': lg, 'r': r, 'n_eff': ne, 'p': p})
        col = ['k', '0.55', '#009E73', '#56B4E9'][k]
        ax.plot(LAGS, rr, '-', c=col, lw=1.4, label=lab)
        sig = np.array(pp) < 0.05
        ax.plot(LAGS[sig], np.array(rr)[sig], 'o', c=col, ms=5)
        ax.plot(LAGS[~sig], np.array(rr)[~sig], 'o', mfc='none', c=col, ms=5)
    ax.axhline(0, c='k', lw=0.5)
    ax.axvline(0, c='k', lw=0.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel('wind leads by [days]')
    ax.set_title(wl + ', deseasoned', fontsize=9)
axs[0].set_ylabel('r (filled: p < 0.05, Bretherton n_eff)')
axs[1].legend(fontsize=8)
fig.savefig(out_dir / ('lag_r%s.png' % SUF), dpi=200, transparent=True)
plt.close(fig)
pd.DataFrame(lrows).to_csv(out_dir / ('lag_r%s.csv' % SUF), index=False)

# ------------------------------------------------------------------ BLOCK 4: event-scale slopes -> seasonal cycle
# Deseasoned lobe' = b1 ta'(t) + b2 ta'(t-1) + b3 tx'(t) + b4 tx'(t-1). The slopes come only from day-to-day
# wind events (the 30 d running mean is removed from both sides), so the seasonal cycle cannot leak into them.
# Applied to the monthly wind climatology (anomaly about the 2-yr mean), they give the seasonal lobe cycle that
# wind alone would make; compared with the observed monthly anomaly cycle.
X = pd.concat({'ta0': DSEAS.ta, 'ta1': DSEAS.ta.shift(1), 'tx0': DSEAS.tx, 'tx1': DSEAS.tx.shift(1)}, axis=1)
CLIM_W = DF[['ta', 'tx']].groupby(DF.index.month).mean() - DF[['ta', 'tx']].mean()
mrows = []
fig, axs = plt.subplots(1, 4, figsize=(18, 4.6), layout='constrained')
for ax, (c, lab) in zip(axs, LOBE):
    d = pd.concat([X, DSEAS[c]], axis=1).dropna()
    A = d[X.columns].to_numpy()
    b, *_ = np.linalg.lstsq(np.column_stack([A, np.ones(len(d))]), d[c].to_numpy(), rcond=None)
    r2 = 1 - np.var(d[c] - np.column_stack([A, np.ones(len(d))]) @ b) / np.var(d[c])
    ba, bx_ = b[0] + b[1], b[2] + b[3]                         # steady-state slopes, m3/s per Pa
    pred = ba * CLIM_W.ta + bx_ * CLIM_W.tx
    pa, px_ = ba * CLIM_W.ta, bx_ * CLIM_W.tx
    obs = DF[c].groupby(DF.index.month).mean() - DF[c].mean()
    r2m = 1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
    shade_months(ax)
    ax.plot(range(1, 13), obs, 'o-', c='k', lw=2, ms=4, label='observed')
    ax.plot(range(1, 13), pred, 's-', c='#D55E00', lw=1.6, ms=4, label='wind-predicted (along + cross)')
    ax.plot(range(1, 13), pa, ':', c='#D55E00', lw=1.2, label='along-SP part')
    ax.plot(range(1, 13), px_, '--', c='#D55E00', lw=1.2, label='cross-SP part')
    ax.axhline(0, c='k', lw=0.5)
    ax.grid(alpha=0.3)
    ax.set_xticks(range(1, 13), list('JFMAMJJASOND'))
    ax.set_title('%s\nevent slopes: along %.0f, cross %.0f m3/s per 0.01 Pa; daily R$^2$ %.2f; monthly R$^2$ %.2f'
                 % (lab, ba * 0.01, bx_ * 0.01, r2, r2m), fontsize=8)
    mrows.append({'lobe': c, 'slope_along_per_0.01Pa': ba * 0.01, 'slope_cross_per_0.01Pa': bx_ * 0.01, 'R2_daily_deseasoned': r2,
                  'R2_monthly_cycle': r2m, 'obs_range': obs.max() - obs.min(), 'pred_range': pred.max() - pred.min(),
                  **{'b_' + k: v_ for k, v_ in zip(list(X.columns) + ['c'], b)}})
axs[0].set_ylabel('monthly anomaly about the 2-yr mean [m3/s]')
axs[0].legend(fontsize=7)
fig.suptitle('Can the wind make the seasonal lobe cycle?  Slopes from deseasoned day-to-day events (lags 0 + 1 d), '
             'times the monthly wind climatology', fontsize=10)
fig.savefig(out_dir / ('wind_predicted_cycle%s.png' % SUF), dpi=200, transparent=True)
plt.close(fig)
MR = pd.DataFrame(mrows)
MR.to_csv(out_dir / ('wind_predicted_cycle%s.csv' % SUF), index=False)

# --- 4b: per season, observed mean anomaly vs the wind-predicted one (same event slopes x the season's mean wind)
fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), layout='constrained')
srows = []
for ax, (c, lab), (_, m) in zip(axs, LOBE, MR.iterrows()):
    ba, bx_ = (m.b_ta0 + m.b_ta1), (m.b_tx0 + m.b_tx1)
    for k, s in enumerate(SEAS):
        d = DF[DF.hs == s]
        obs = d[c].mean() - DF[c].mean()
        pa, px_ = ba * (d.ta.mean() - DF.ta.mean()), bx_ * (d.tx.mean() - DF.tx.mean())
        ax.bar(k - 0.2, obs, 0.4, color=SCOL[s], edgecolor='k', lw=0.4)
        ax.bar(k + 0.2, pa, 0.4, color='w', edgecolor=SCOL[s], hatch='...', lw=1)
        ax.bar(k + 0.2, px_, 0.4, bottom=pa if np.sign(pa) == np.sign(px_) else 0, color='w', edgecolor=SCOL[s], hatch='///', lw=1)
        srows.append({'lobe': c, 'season': s, 'n': len(d), 'obs_anom': obs, 'wind_pred': pa + px_, 'along_part': pa, 'cross_part': px_,
                      'ta_mean': d.ta.mean(), 'tx_mean': d.tx.mean()})
    ax.axhline(0, c='k', lw=0.6)
    ax.set_xticks(range(len(SEAS)), SEAS, fontsize=8, rotation=20)
    ax.grid(axis='y', alpha=0.3)
    ax.set_title(lab, fontsize=9)
axs[0].set_ylabel('season mean minus 2-yr mean [m3/s]')
axs[0].legend(handles=[matplotlib.patches.Patch(facecolor='0.5', edgecolor='k', label='observed'),
                       matplotlib.patches.Patch(facecolor='w', edgecolor='k', hatch='...', label='wind-predicted, along-SP part'),
                       matplotlib.patches.Patch(facecolor='w', edgecolor='k', hatch='///', label='wind-predicted, cross-SP part')], fontsize=7)
fig.suptitle('%s seasons: observed lobe anomaly (solid) vs what the season-mean wind predicts (hatched), '
             'event-scale slopes from block 4' % SEASON, fontsize=10)
fig.savefig(out_dir / ('wind_predicted_seasons%s.png' % SUF), dpi=200, transparent=True)
plt.close(fig)
SR = pd.DataFrame(srows)
SR.to_csv(out_dir / ('wind_predicted_seasons%s.csv' % SUF), index=False)

# ------------------------------------------------------------------ BLOCK 5: event composites
# event = a local maximum of the stress component beyond a threshold, events >= 5 d apart (the larger kept);
# composite of the DESEASONED lobe from day -3 to +7.
EV = {'toward NNW (along > 0.04 Pa)': ('ta', +1, 0.04), 'toward SSE (along < -0.015 Pa)': ('ta', -1, 0.015),
      'toward ENE (cross > 0.02 Pa)': ('tx', +1, 0.02)}
DAYS = np.arange(-3, 8)
fig, axs = plt.subplots(len(EV), 4, figsize=(17, 9.5), sharex=True, layout='constrained')
erows = []
for i, (en, (wc, sg, thr)) in enumerate(EV.items()):
    s = sg * DF[wc].to_numpy()
    pk = [k for k in range(1, len(s) - 1) if s[k] > thr and s[k] >= s[k - 1] and s[k] >= s[k + 1]]
    keep = []
    for k in sorted(pk, key=lambda k: -s[k]):
        if all(abs(k - k2) >= 5 for k2 in keep):
            keep.append(k)
    keep = sorted(k for k in keep if k + DAYS[0] >= 0 and k + DAYS[-1] < len(s))
    hs = DF.hs.iloc[keep].to_numpy()
    for j, (c, lab) in enumerate(LOBE):
        ax = axs[i, j]
        y = DSEAS[c].to_numpy()
        M = np.array([y[k + DAYS] for k in keep])
        G2 = ([('storm + transition', ['storm', 'transition'], '#0072B2'), ('freshet + low flow', ['freshet', 'low flow'], '#D55E00')]
              if SEASON == 'fixed' else [(s, [s], SCOL[s]) for s in SEAS])
        for grp, gm, col in [('all', np.ones(len(keep), bool), 'k')] + [(g_, np.isin(hs, gl), cc) for g_, gl, cc in G2]:
            if gm.sum() < 3:
                continue
            mu = np.nanmean(M[gm], 0)
            se = np.nanstd(M[gm], 0) / np.sqrt(gm.sum())
            ax.plot(DAYS, mu, '-o', c=col, ms=3, lw=2 if grp == 'all' else 1.2, label='%s (n=%d)' % (grp, gm.sum()))
            if grp == 'all':
                ax.fill_between(DAYS, mu - 2 * se, mu + 2 * se, color='0.85', lw=0, zorder=0)
            for dd, m_ in zip(DAYS, mu):
                erows.append({'event': en, 'group': grp, 'n': int(gm.sum()), 'lobe': c, 'day': dd, 'mean_anom': m_})
        ax.axhline(0, c='k', lw=0.5)
        ax.axvline(0, c='k', lw=0.5)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title(lab, fontsize=9)
        if j == 0:
            ax.set_ylabel('%s\nlobe anomaly [m3/s]' % en, fontsize=8)
        if i == len(EV) - 1:
            ax.set_xlabel('days from the stress peak')
        ax.legend(fontsize=6.5)
    print('%s: %d events (%s)' % (en, len(keep), dict(pd.Series(hs).value_counts())))
fig.suptitle('Wind-event composites of the deseasoned lobe (grey band = all-event mean +- 2 SE)', fontsize=10)
fig.savefig(out_dir / ('event_composites%s.png' % SUF), dpi=200, transparent=True)
plt.close(fig)
pd.DataFrame(erows).to_csv(out_dir / ('event_composites%s.csv' % SUF), index=False)

with pd.option_context('display.width', 250, 'display.precision', 2):
    print(MR[['lobe', 'slope_along_per_0.01Pa', 'slope_cross_per_0.01Pa', 'R2_daily_deseasoned', 'R2_monthly_cycle', 'obs_range', 'pred_range']])
    print(DF.groupby('hs')[['ta', 'tx'] + LY].mean())
    print(SR.round(1).to_string(index=False))
print('saved to', out_dir)
