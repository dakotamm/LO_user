"""
Follow-ups to 20261229_pc_lj_residence_D1.py: how could the fast (tropic/equatorial) part of the diurnal envelope
shorten pc_lj residence?

D1_fast = D1 - 30-d centred mean of D1 (ind_var_ts.p), averaged over each lunar day (2024-25, 694 days of
20261228_pc_lunar_peak_layers). Terciles of D1_fast over all lunar days: equatorial-ish / mid / tropic-ish.
D1_fast is astronomical and uncorrelated with strat / flow / wind, so no season control is needed.

STEP 1  tide shapes: peak flood / ebb layer pattern (lunar_peak_layers.csv) by D1_fast tercile
STEP 2  residual exchange: lunar-day mean flow strength from 20261229_pc_residual_flow_patterns residual_days.csv
        (Umax = max |lunar-day mean width-mean u| on the profile = layered; ulat_max = max |lunar-day mean face
        depth-mean u| = lateral), r and partial r (controls section N2 + along-cove stress) with D1_fast and D2.
        (Net volume over a lunar day is ~0 by continuity, so residual exchange is the testable quantity.)
STEP 3  bottom third: 2024 pc_lj never_efold_bot vs D1 / D1_slow / D1_fast (releases_2024.csv of the D1 script)

python 20261229_pc_lj_residence_D1_followup.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261229_pc_lj_residence_D1_followup'
Lfun.make_dir(out_dir)
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
TERC = ['equatorial', 'mid', 'tropic']
TCOL = {'equatorial': '#009E73', 'mid': '#999999', 'tropic': '#CC79A7'}

H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
H['D1_slow'] = H['D1'].rolling(30 * 24, center=True, min_periods=15 * 24).mean()
H['D1_fast'] = H['D1'] - H['D1_slow']

# lunar days + D1_fast / D2 over each day
L = pd.read_csv(D / '20261228_pc_lunar_peak_layers' / 'lunar_peak_layers.csv', parse_dates=['day_t0', 'day_t1', 't_peak'])
DAYS = L[['day', 'day_t0', 'day_t1']].drop_duplicates('day').reset_index(drop=True)
for v in ['D1_fast', 'D2']:
    DAYS[v] = [H.loc[(H.index >= a) & (H.index < b), v].mean() for a, b in zip(DAYS.day_t0, DAYS.day_t1)]
DAYS = DAYS.dropna(subset=['D1_fast'])
DAYS['dterc'] = pd.qcut(DAYS['D1_fast'], 3, labels=TERC).astype(str)
print('lunar days %d; D1_fast tercile edges %s' % (len(DAYS), np.round(DAYS.D1_fast.quantile([1 / 3, 2 / 3]).to_numpy())))

# ------------------------------------------------------------------ STEP 1 ---
L['pat'] = np.where(L['NL'] >= 3, '3+', L['pattern'])
L = L.merge(DAYS[['day', 'dterc', 'D1_fast']], on='day')
PATS = ['i', 'o', 'io', 'oi', '3+']
PCOL = {'i': '#0072B2', 'o': '#D55E00', 'io': '#56B4E9', 'oi': '#E69F00', '3+': '#999999'}
S1 = (pd.crosstab([L.sect, L.phase, L.dterc], L.pat, normalize='index')[PATS])
S1.to_csv(out_dir / 'step1_peak_patterns_by_D1fast.csv', float_format='%.3f')
print('\nSTEP 1 peak pattern share [%] by D1_fast tercile')
print((S1 * 100).round(0).to_string())

fig, axs = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
for i, ph in enumerate(['flood', 'ebb']):
    for j, s in enumerate(SECTS):
        ax = axs[i, j]
        bot = np.zeros(3)
        for k in PATS:
            v = S1.loc[(s, ph)].reindex(TERC)[k].to_numpy()
            ax.bar(TERC, v, bottom=bot, color=PCOL[k], edgecolor='w', lw=.5, label=k)
            for x in range(3):
                if v[x] > .06:
                    ax.text(x, bot[x] + v[x] / 2, '%d' % round(100 * v[x]), ha='center', va='center', fontsize=8)
            bot += v
        ax.set_title('%s  %s' % (s, ph), loc='left', fontsize=10)
        ax.set_ylim(0, 1)
axs[0, 2].legend(title='pattern (surface down)', fontsize=8, title_fontsize=8, bbox_to_anchor=(1.02, 1),
                 loc='upper left', frameon=False)
axs[1, 0].set_xlabel('D1_fast tercile (lunar day)')
fig.suptitle('Peak flood / ebb layer pattern by fast diurnal envelope, 2024-25 lunar days', fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / 'step1_peak_patterns_by_D1fast.png', dpi=150, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ STEP 2 ---
RD = pd.read_csv(D / '20261229_pc_residual_flow_patterns' / 'residual_days.csv')
RD = RD.merge(DAYS[['day', 'dterc', 'D1_fast', 'D2']], on='day')


def partial_r(df, y, x, ctrl):
    df = df[[y, x] + ctrl].dropna()
    Z = np.column_stack([np.ones(len(df))] + [df[c] for c in ctrl])
    ry = df[y] - Z @ np.linalg.lstsq(Z, df[y], rcond=None)[0]
    rx = df[x] - Z @ np.linalg.lstsq(Z, df[x], rcond=None)[0]
    return np.corrcoef(ry, rx)[0, 1]


rows = []
for s, g in RD.groupby('sect'):
    for m in ['Umax', 'ulat_max']:
        for x in ['D1_fast', 'D2']:
            rows.append({'sect': s, 'metric': m, 'driver': x, 'n': g[m].notna().sum(),
                         'r': g[[m, x]].corr().iloc[0, 1], 'partial_r': partial_r(g, m, x, ['N2', 'al']),
                         **{'med_' + k: 100 * g.loc[g.dterc == k, m].median() for k in TERC}})
S2 = pd.DataFrame(rows)
S2.to_csv(out_dir / 'step2_residual_strength.csv', index=False, float_format='%.3f')
print('\nSTEP 2 residual strength (medians in cm/s by D1_fast tercile)')
print(S2.round(2).to_string(index=False))

fig, axs = plt.subplots(2, 3, figsize=(11, 6.5))
for i, (m, lab) in enumerate([('Umax', 'layered: max |residual u| on profile [cm/s]'),
                              ('ulat_max', 'lateral: max |residual face u| [cm/s]')]):
    for j, s in enumerate(SECTS):
        ax = axs[i, j]
        g = RD[RD.sect == s]
        data = [100 * g.loc[g.dterc == k, m].dropna() for k in TERC]
        bp = ax.boxplot(data, widths=.55, showfliers=False, patch_artist=True, medianprops={'color': 'k'})
        for b, k in zip(bp['boxes'], TERC):
            b.set_facecolor(TCOL[k])
            b.set_alpha(.4)
        ax.set_xticks([1, 2, 3], TERC)
        r = S2.query('sect==@s and metric==@m and driver=="D1_fast"').iloc[0]
        ax.set_title('%s\n%s  r %+.2f, partial %+.2f' % (lab, s, r.r, r.partial_r), fontsize=8.5, loc='left')
        ax.grid(alpha=.3, axis='y')
fig.suptitle('Lunar-day residual exchange strength by D1_fast tercile (partial r controls N2 + along-cove stress)',
             fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / 'step2_residual_strength_by_D1fast.png', dpi=150, transparent=True)
plt.close(fig)

# ------------------------------------------------------------------ STEP 3 ---
R = pd.read_csv(D / '20261229_pc_lj_residence_D1' / 'releases_2024.csv')
rows = []
for res in ['never_efold_all', 'never_efold_bot']:
    for v in ['D1', 'D1_slow', 'D1_fast', 'D2', 'drho']:
        rr = {'res': res, 'var': v, 'r': R[[res, v]].corr().iloc[0, 1],
              'partial_r': partial_r(R, res, v, [c for c in ['drho', 'tau_mag', 'Q_3riv'] if c != v])}
        if v == 'D1_fast':
            q = pd.qcut(R[v], 3, labels=TERC)
            rr.update({'med_' + k: R.loc[q == k, res].median() for k in TERC})
        rows.append(rr)
S3 = pd.DataFrame(rows)
S3.to_csv(out_dir / 'step3_bottom_third.csv', index=False, float_format='%.3f')
print('\nSTEP 3 whole column vs bottom third (2024 pc_lj)')
print(S3.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 3.5))
VV = ['D1', 'D1_slow', 'D1_fast', 'D2', 'drho']
for j, (res, col, c) in enumerate([('never_efold_all', 'r', '#56B4E9'), ('never_efold_all', 'partial_r', '#0072B2'),
                                   ('never_efold_bot', 'r', '#E69F00'), ('never_efold_bot', 'partial_r', '#D55E00')]):
    s = S3[S3.res == res].set_index('var').loc[VV, col]
    ax.bar(np.arange(len(VV)) + (j - 1.5) * .2, s, .2, color=c, label='%s %s' % (res.replace('never_efold_', ''), col))
ax.set_xticks(range(len(VV)), VV)
ax.axhline(0, color='k', lw=.6)
ax.set_ylabel('r with residence')
ax.set_title('2024 pc_lj: whole column vs bottom third (partial: drho, |tau|, flow)', loc='left', fontsize=9)
ax.legend(fontsize=7, ncol=2, frameon=False)
ax.grid(alpha=.3, axis='y')
fig.tight_layout()
fig.savefig(out_dir / 'step3_bottom_third.png', dpi=150, transparent=True)
plt.close(fig)
print('saved', out_dir)
