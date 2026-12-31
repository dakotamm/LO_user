"""
Penn Cove DO supply split at each fixed depth (5, 10, 15, 20 m), side by side, with the 2024
oxycline range marked. Reads the per-depth CSVs from 20261230_pc_do_supply_split.py (run it with
-zb 5/10/15/20 first) and the oxycline z_50 per segment from 20261228_pc_clines.

Per region and depth:
  share of storage variance  cov(term, storage) / var(storage), term = lat', vadv', vmix, verr, bio
  r with same-day wind       tau_al (+ up-cove), tau_cr (+ toward the north shore)
  closure                    std(verr) / std(storage)

OUTPUT  LO_output/DM_outs/20261230_pc_do_supply_split/
    supply_split_depths_2024.png, supply_split_depths_2024.csv

python 20261231_pc_do_supply_split_depths.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

GTX = 'wb1_t0_xn11abbur00'
YEAR = 2024
ZL = [5, 10, 15, 20]
Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261230_pc_do_supply_split'

# daily wind, as in the supply split
H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
F = H[['tau_al', 'tau_cr']].resample('D').mean()
F.index = F.index.tz_localize(None) if F.index.tz is not None else F.index
F.index = F.index.normalize()

# oxycline z_50 per segment (daily noon), 2024
OX = pd.read_csv(D / '20261228_pc_clines' / (GTX + '_2024.01.01_2025.12.31') / 'seg_daily.csv',
                 index_col=0, parse_dates=True).loc[str(YEAR)]
OXR = {'inner': OX['pc_cp_m_DO'], 'cove': OX[['pc_cp_m_DO', 'pc_cp_p_DO', 'pc_lp_m_DO']].mean(axis=1)}

TERMS = ['lat_p', 'vadv_p', 'vmix', 'verr', 'bio']
TLAB = {'lat_p': "lateral'", 'vadv_p': "vertical advection'", 'vmix': 'vertical mixing',
        'verr': 'leftover', 'bio': 'biology'}
TCOL = {'lat_p': '#0072B2', 'vadv_p': '#E69F00', 'vmix': '#CC79A7', 'verr': '0.6', 'bio': '#009E73'}

rows = []
for z in ZL:
    X = pd.read_csv(out_dir / ('supply_split_daily_Z%g.csv' % z), index_col=0, parse_dates=True)
    for reg in ['inner', 'cove']:
        x = X[X.region == reg].drop(columns='region')
        x.index = x.index.normalize()
        x = x.join(F, how='inner').dropna(subset=['storage', 'vadv_p'])
        r = {'region': reg, 'Z': z, 'closure': x.verr.std() / x.storage.std(),
             'storage_std': x.storage.std()}
        for t in TERMS:
            r['share_' + t] = x[t].cov(x.storage) / x.storage.var()
            r['std_' + t] = x[t].std()
            for w in ['tau_al', 'tau_cr']:
                r['r_%s_%s' % (t, w)] = x[t].corr(x[w])
        for w in ['tau_al', 'tau_cr']:
            r['r_storage_' + w] = x.storage.corr(x[w])
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(out_dir / ('supply_split_depths_%d.csv' % YEAR), float_format='%.4g', index=False)

pd.set_option('display.width', 200)
for reg in ['inner', 'cove']:
    q = R[R.region == reg].set_index('Z')
    print('\n==== %s: share of storage variance / closure' % reg)
    print(q[['share_' + t for t in TERMS] + ['closure', 'storage_std']].round(2).to_string())
    print('  r with same-day wind')
    print(q[['r_storage_tau_al', 'r_storage_tau_cr', 'r_vadv_p_tau_al', 'r_vadv_p_tau_cr',
             'r_lat_p_tau_al', 'r_lat_p_tau_cr', 'r_vmix_tau_al', 'r_vmix_tau_cr']].round(2).to_string())
    o = OXR[reg]
    print('  oxycline 2024: median %.1f m, 10-90%% %.1f-%.1f m' % (o.median(), o.quantile(.1), o.quantile(.9)))

# figure: depth on y, one row per region
fig, axs = plt.subplots(2, 3, figsize=(11, 8), sharey=True)
for i, reg in enumerate(['inner', 'cove']):
    q = R[R.region == reg].set_index('Z')
    o = OXR[reg]
    for ax in axs[i]:
        ax.axhspan(o.quantile(.1), o.quantile(.9), color='0.9', zorder=0)
        ax.axhline(o.median(), color='0.5', lw=1, ls='--', zorder=0)
        ax.axvline(0, color='k', lw=0.6)
        ax.grid(alpha=0.3)
    ax = axs[i, 0]
    for t in TERMS:
        ax.plot(q['share_' + t], q.index, 'o-', color=TCOL[t], label=TLAB[t])
    ax.set_xlabel('share of storage variance')
    ax.set_ylabel('%s: layer top depth [m]' % reg)
    for j, w in enumerate(['tau_al', 'tau_cr']):
        ax = axs[i, j + 1]
        ax.plot(q['r_storage_' + w], q.index, 'o-', color='k', label='storage')
        for t in ['lat_p', 'vadv_p', 'vmix']:
            ax.plot(q['r_%s_%s' % (t, w)], q.index, 'o-', color=TCOL[t], label=TLAB[t])
        ax.set_xlabel(r'r with $\tau_{al}$ (+ up-cove)' if w == 'tau_al' else r'r with $\tau_{cr}$ (+ north)')
        ax.set_xlim(-0.7, 0.7)
    if i == 0:
        axs[i, 0].legend(fontsize=8, loc='lower right')
        axs[i, 1].legend(fontsize=8, loc='lower left')
axs[0, 0].invert_yaxis()
axs[0, 0].set_yticks(ZL)
fig.suptitle('DO budget below a fixed depth, %d (grey band = oxycline 10-90%%, dashed = median)' % YEAR,
             x=0.01, ha='left')
fig.tight_layout()
fig.savefig(out_dir / ('supply_split_depths_%d.png' % YEAR), dpi=150, transparent=True)
plt.close(fig)
print('saved', out_dir)
