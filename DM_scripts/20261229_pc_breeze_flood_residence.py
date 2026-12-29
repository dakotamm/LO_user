"""
Aug-Nov lead from 20261229_pc_lineup_residence.py: more up-cove daily-cycle stress on the floods
(W_F) over the first 72 h goes with shorter residence (partial r -0.39 / -0.38 2024 pc_lj,
-0.21 2025 whole cove). Three checks, Aug-Nov releases (trimester column of the csvs):

(A) ROBUSTNESS  W_F and its partial r (controls drho, Godin along-cove stress, tidal |Q|, all over
    the same window) for windows day 0 [0,24), day 1 [24,48), day 2 [48,72), [0,72), [0,120) h;
    and E-only / F-only releases at [0,72).
(B) STRENGTH OR TIMING  over [0,72): 24 h harmonic of tau_d (daily-cycle stress = hourly minus
    Godin) -> amplitude A_tau, hour of max up-cove; 24 h harmonic of the flood weighting Q+ =
    max(Q, 0) -> amplitude A_F (diurnal inequality of the floods), hour of max. match =
    cos(2 pi (hour_tau - hour_F) / 24): +1 = the up-cove breeze peaks with the bigger flood.
    W_F ~ A_tau * A_F * match / (2 mean Q+); that product is checked against W_F. Partial r of
    residence with each part.
(C) PATHWAY  net transport over the window through pc_lj in the upper (0-8 m) and lower (10-23 m)
    layer (sum Q_b of the bins / hours, + = in), from hourly snapshots (subject to the snapshot
    aliasing of [[snapshot_aliasing_budgets]], but averaged over 72 h). r of W_F with each, and of
    residence with each.

RESIDENCE  2024 pc_lj mean_resid_all / mean_resid_bot, 2025 pcmap whole-cove mean_resid.

OUTPUT LO_output/DM_outs/20261229_pc_breeze_flood_residence/
  A_robustness.png, B_strength_timing.png, C_pathway.png, releases.csv

run 20261229_pc_breeze_flood_residence.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lo_tools import Lfun, zfun

GTAGEX = 'wb1_t0_xn11abbur00'
SEASON = 'Aug-Nov'
WINS = {'day 0': (0, 24), 'day 1': (24, 48), 'day 2': (48, 72), '0-3 d': (0, 72), '0-5 d': (0, 120)}
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
DCOL = {'2024 all': '#0072B2', '2024 bot': '#56B4E9', '2025 cove': '#D55E00'}
w24 = 2 * np.pi / 24

Ldir = Lfun.Lstart(gridname='wb1')
DM = Ldir['LOo'] / 'DM_outs'
out_dir = DM / '20261229_pc_breeze_flood_residence'
out_dir.mkdir(parents=True, exist_ok=True)

C0 = np.load(DM / '20261228_pc_utide_baseline' / 'pc_lj_hourly.npz')
T = pd.DatetimeIndex(C0['T'])
Qb = C0['Qb']
Q = Qb.sum(axis=1)
zc = 0.5 * (C0['edges'][1:] + C0['edges'][:-1])
drho = C0['drho']
zt = np.load(DM / '20261104_pc_forcing_states' / 'tau_cove.npz')
assert np.array_equal(zt['t'], C0['T'])
tau = zt['tau'].astype(float)
tau_g = zfun.lowpass(tau, f='godin')
tau_d = tau - tau_g
it = pd.Series(np.arange(len(T)), index=T)
hrs = (T - pd.Timedelta(hours=8)).hour.values + 0.0           # PST clock hour

r24 = pd.read_csv(DM / '20261217_pc_lj_retention_vs_tef' / ('pc_lj_retention_vs_tef_%s_2024.csv' % GTAGEX), parse_dates=['t0'])
r25 = pd.read_csv(DM / '20261007_pcmap_retention_vs_tef' / 'pcmap_retention_vs_tef.csv', parse_dates=['t0'])
r24['set'] = r24['sub_tag'].str[0]
SETS = [('2024 all', r24, 'mean_resid_all'), ('2024 bot', r24, 'mean_resid_bot'), ('2025 cove', r25, 'mean_resid')]


def harm24(x, h):
    """amplitude and PST hour of max of the 24 h harmonic of x at clock hours h"""
    X = np.column_stack([np.ones(len(x)), np.cos(w24 * h), np.sin(w24 * h)])
    c = np.linalg.lstsq(X, x, rcond=None)[0]
    return np.hypot(c[1], c[2]), (np.degrees(np.arctan2(c[2], c[1])) % 360) / 15


def metrics(t0, a, b):
    i0 = it.get(pd.Timestamp(t0))
    if i0 is None or i0 + b > len(T):
        return None
    s = slice(i0 + a, i0 + b)
    q, td = Q[s], tau_d[s]
    if np.isnan(td).any():
        return None
    qp = np.maximum(q, 0)
    out = {'W_F': np.sum(td * qp) / np.sum(qp), 'drho': drho[s].mean(), 'tau_godin': tau_g[s].mean(),
           'absQ': np.abs(q).mean()}
    if (a, b) == (0, 72):
        A_t, h_t = harm24(td, hrs[s])
        A_f, h_f = harm24(qp, hrs[s])
        out.update({'A_tau': A_t, 'hr_tau': h_t, 'A_F': A_f / qp.mean(), 'hr_F': h_f,
                    'match': np.cos(w24 * (h_t - h_f))})
        out['W_F_harm'] = 0.5 * A_t * out['A_F'] * out['match']
        qs = Qb[s].mean(axis=0)
        out['Q_up'], out['Q_lo'] = qs[zc < 8].sum(), qs[zc > 10].sum()
    return out


def partial_r(y, x, Z):
    A = np.column_stack([np.ones(len(y)), Z])
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    return np.corrcoef(ry, rx)[0, 1]


CTRL = ['drho', 'tau_godin', 'absQ']
rows = []
for name, R, ycol in SETS:
    for _, r in R[R.season == SEASON].iterrows():
        for wn, (a, b) in WINS.items():
            x = metrics(r.t0, a, b)
            if x is not None:
                rows.append({'data': name, 't0': r.t0, 'set': r.set, 'res': r[ycol], 'win': wn, **x})
D = pd.DataFrame(rows)
D.to_csv(out_dir / 'releases.csv', index=False)
D3 = D[D.win == '0-3 d']

# ------------------------------------------------------------ (A) robustness ---
print('(A) partial r of residence with W_F (controls over the same window), %s' % SEASON)
A = []
for name, _, _ in SETS:
    for wn in WINS:
        g = D[(D.data == name) & (D.win == wn)]
        A.append({'data': name, 'case': wn, 'n': len(g), 'r': np.corrcoef(g.W_F, g.res)[0, 1],
                  'pr': partial_r(g.res.values, g.W_F.values, g[CTRL].values)})
    for st in ['E', 'F']:
        g = D3[(D3.data == name) & (D3.set == st)]
        A.append({'data': name, 'case': '0-3 d %s only' % st, 'n': len(g), 'r': np.corrcoef(g.W_F, g.res)[0, 1],
                  'pr': partial_r(g.res.values, g.W_F.values, g[CTRL].values)})
A = pd.DataFrame(A)
print(A.round(2).to_string(index=False))
cases = list(WINS) + ['0-3 d E only', '0-3 d F only']
fig, ax = plt.subplots(figsize=(10, 4.5))
for k, (name, _, _) in enumerate(SETS):
    v = A[A.data == name].set_index('case').loc[cases]
    ax.bar(np.arange(len(cases)) + (k - 1) * 0.27, v.pr, 0.27, color=DCOL[name], label=name)
    ax.scatter(np.arange(len(cases)) + (k - 1) * 0.27, v.r, color='k', s=10, zorder=3)
ax.axhline(0, color='k', lw=0.6)
ax.set_xticks(np.arange(len(cases)))
ax.set_xticklabels(cases)
ax.set_ylabel('partial r (bars), raw r (dots)')
ax.set_title('%s: residence vs up-cove daily-cycle stress on floods (W_F), by window / release set' % SEASON, fontsize=10, loc='left')
ax.legend(fontsize=8, frameon=False)
ax.grid(axis='y', **GRID)
fig.tight_layout()
fig.savefig(out_dir / 'A_robustness.png', dpi=200, transparent=True)
plt.close(fig)

# ------------------------------------------------------------ (B) strength or timing ---
print('\n(B) r(W_F, harmonic product) per data set; partial r of residence with each part (0-3 d)')
PARTS = [('A_tau', 'breeze amplitude A$_\\tau$ [Pa]'), ('A_F', 'flood diurnal inequality A$_F$ / mean Q$^+$'),
         ('match', 'phase match cos(breeze - flood)'), ('W_F_harm', 'product (harmonic W$_F$) [Pa]')]
fig, axs = plt.subplots(len(SETS), len(PARTS) + 1, figsize=(18, 10))
for i, (name, _, _) in enumerate(SETS):
    g = D3[D3.data == name]
    print('  %-9s r(W_F, product) %+.2f' % (name, np.corrcoef(g.W_F, g.W_F_harm)[0, 1]))
    for j, (pk, lab) in enumerate(PARTS):
        ax = axs[i, j]
        pr = partial_r(g.res.values, g[pk].values, g[CTRL].values)
        r = np.corrcoef(g[pk], g.res)[0, 1]
        print('            %-8s r %+.2f  partial %+.2f' % (pk, r, pr))
        sc = ax.scatter(g[pk], g.res, c=g.t0.dt.dayofyear, cmap='viridis', s=14, lw=0)
        ax.set_title('r %+.2f  partial %+.2f' % (r, pr), fontsize=9, loc='left')
        ax.grid(**GRID)
        if i == len(SETS) - 1:
            ax.set_xlabel(lab)
        if j == 0:
            ax.set_ylabel('%s residence [d]' % name)
    ax = axs[i, -1]
    ax.scatter(g.t0, g.hr_tau, s=12, color='#0072B2', label='breeze up-cove max')
    ax.scatter(g.t0, g.hr_F, s=12, color='#D55E00', label='flood weighting max')
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_ylabel('hour [PST]')
    ax.grid(**GRID)
    ax.tick_params(axis='x', labelrotation=30, labelsize=7)
    if i == 0:
        ax.legend(fontsize=7, frameon=False)
fig.colorbar(sc, ax=axs[:, :-1], pad=0.01, label='release day of year')
fig.suptitle('%s: what sets W_F (24 h harmonics over the first 72 h) and which part goes with residence' % SEASON)
fig.savefig(out_dir / 'B_strength_timing.png', dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------ (C) pathway ---
print('\n(C) 0-3 d net layer transport at pc_lj [m3/s, + in]: r with W_F, r with residence (partials)')
fig, axs = plt.subplots(len(SETS), 4, figsize=(16, 10))
for i, (name, _, _) in enumerate(SETS):
    g = D3[D3.data == name]
    for j, (xk, yk) in enumerate([('W_F', 'Q_up'), ('W_F', 'Q_lo'), ('Q_up', 'res'), ('Q_lo', 'res')]):
        ax = axs[i, j]
        r = np.corrcoef(g[xk], g[yk])[0, 1]
        pr = partial_r(g[yk].values, g[xk].values, g[CTRL].values)
        ax.scatter(g[xk], g[yk], s=14, color=DCOL[name], lw=0)
        ax.set_title('r %+.2f  partial %+.2f' % (r, pr), fontsize=9, loc='left')
        ax.set_xlabel(xk)
        ax.set_ylabel(yk if yk != 'res' else '%s residence [d]' % name)
        ax.grid(**GRID)
        print('  %-9s %-5s vs %-4s r %+.2f partial %+.2f' % (name, xk, yk, r, pr))
fig.suptitle('%s: does W_F act through the layered exchange at pc_lj? (0-3 d means; Q_up 0-8 m, Q_lo 10-23 m, + in)' % SEASON)
fig.tight_layout()
fig.savefig(out_dir / 'C_pathway.png', dpi=200, transparent=True)
plt.close(fig)
print('saved', out_dir)
