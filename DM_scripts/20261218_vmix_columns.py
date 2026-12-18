"""
TIER 1 of the particle vertical-mixing check: is tracker2's vertical random
walk right, GIVEN the model's AKs? No advection, single water columns.

Two tests, in the test columns of vmix_test_columns_20261218.py, over the winter and low-DO
windows (vmix_test_columns_20261218.PERIODS):

 1a WELL-MIXED TEST. Start particles evenly through the column. A correct
    random walk keeps them even forever, whatever AKs(z, t) does (Visser 1997).
    Any layer that thins or fills is a numerical artefact.
 1b PATCH TEST. Start a thin patch (one ROMS layer: surface, halocline, bed)
    and compare how fast the particles spread with the 1-D diffusion equation
    dC/dt = d/dz (K dC/dz) solved on the same layers with the same K(z, t).
    Particles spreading faster than the Eulerian solution = too much mixing.

The random walk is an EMULATOR of LO/tracker2/trackfun.py (turb branch, jx =
True), step for step: the same AKs edits (bed/surface w-level replaced by the
one inside, 1-2-1 vertical smoothing), the same nearest-level lookup of K and
dK/dz, the same half-step for K (Visser), the same time interpolation between
hourly saves, the same reflection at surface and bed, dt = 3600 / ndiv. It is
checked against the real tracker run with -exp vmix_columns_20261218 -no_advection True
(20261218_vmix_launch.py -what columns); see fig vmix_check_tracker.png.
Then the emulator is varied (ndiv, nearest vs linear K) to find which choice
causes any error.

The Eulerian solution is run twice: with the RAW ROMS AKs (what ROMS mixed
salt with) and with the tracker's EDITED AKs. Particle vs edited K = error of
the random-walk numerics; edited vs raw K = effect of the tracker's AKs edits.
Neither includes ROMS's own numerical (advective) mixing.

STEP 1 extract   (apogee: reads the t0 history files) per period, hourly AKs,
                 zeta, salt, temp at the test columns + h and s-coordinates
                 -> cols_<period>.p (small). Skips periods already done.
STEP 2 run       (anywhere) emulator + Eulerian -> runs_<period>.p
STEP 3 plot      (anywhere) figures + vmix_columns_summary.csv

Output: LO_output/DM_outs/20261218_vmix_columns/<gtx>/

On apogee:
  nohup python 20261218_vmix_columns.py -step all > vmix_columns.log 2>&1 &
On the Mac (after copying cols_*.p and, for the tracker check, nothing else:
the check needs the vmix_columns_20261218 track files, so run -step plot on apogee too):
  run 20261218_vmix_columns.py -step run
  run 20261218_vmix_columns.py -step plot
"""
import argparse
import pickle
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

import vmix_test_columns_20261218 as vc

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-ro', type=int, default=2)
p.add_argument('-step', default='all', choices=['extract', 'run', 'plot', 'all'])
p.add_argument('-days', type=float, default=7.0, help='length extracted [d]')
p.add_argument('-days_run', type=float, default=3.0, help='length of the emulator / Eulerian runs [d]')
p.add_argument('-periods', default=','.join(vc.PERIODS))
p.add_argument('-cols', default=','.join(vc.COLS))
p.add_argument('-configs', default='12nn,60nn,180nn,12lin,60lin',
               help="emulator settings '<ndiv><nn|lin>'; 12nn = the tracker as run")
p.add_argument('-np', type=int, default=20000, help='emulator particles per column per start')
p.add_argument('-dt_e', type=float, default=60.0, help='Eulerian time step [s]')
p.add_argument('-seed', type=int, default=1)
p.add_argument('-redo', action='store_true')
args = p.parse_args()
periods = args.periods.split(',')
cols = args.cols.split(',')
configs = args.configs.split(',')

Ldir = Lfun.Lstart(gridname='wb1')
if args.ro > 0 and str(Ldir.get('roms_out%d' % args.ro, 'BLANK')) != 'BLANK':
    Ldir['roms_out'] = Ldir['roms_out%d' % args.ro]
Ldir['gtagex'] = args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261218_vmix_columns' / args.gtx
Lfun.make_dir(out_dir)
GRID = dict(color='lightgray', linestyle='--', alpha=0.5)


def t_start(per):
    P = vc.PERIODS[per]
    return datetime.strptime(P['date'], '%Y.%m.%d') + timedelta(hours=P['sh'])


# =========================================================== STEP 1 extract
def extract(per):
    fn_out = out_dir / ('cols_%s.p' % per)
    if fn_out.is_file() and not args.redo:
        print('%s exists, skipping extract' % fn_out.name)
        return
    t0 = t_start(per)
    t1 = t0 + timedelta(days=args.days)
    fn_list = Lfun.get_fn_list('hourly0', Ldir, t0.strftime(Lfun.ds_fmt), t1.strftime(Lfun.ds_fmt))
    J = xr.DataArray([vc.COLS[c][0] for c in cols], dims='col')
    I = xr.DataArray([vc.COLS[c][1] for c in cols], dims='col')
    T, AKs, zeta, salt, temp = [], [], [], [], []
    for k, fn in enumerate(fn_list):
        ds = xr.open_dataset(fn)
        t = pd.Timestamp(ds.ocean_time.values[0]).to_pydatetime()
        if t0 <= t <= t1 and t not in T:
            sel = ds.isel(ocean_time=0, eta_rho=J, xi_rho=I)
            T.append(t)
            AKs.append(sel.AKs.values.T)          # (col, N+1), bed -> surface
            zeta.append(sel.zeta.values)
            salt.append(sel.salt.values.T)        # (col, N)
            temp.append(sel.temp.values.T)
            if len(T) == 1:
                S = dict(hc=float(ds.hc), s_w=ds.s_w.values, Cs_w=ds.Cs_w.values,
                         s_rho=ds.s_rho.values, Cs_r=ds.Cs_r.values,
                         Vtransform=int(ds.Vtransform))
                h = sel.h.values
                mask = sel.mask_rho.values
        ds.close()
        if k % 24 == 0:
            print('  %s %s' % (per, fn.parent.name + '/' + fn.name)); sys.stdout.flush()
    assert S['Vtransform'] == 2 and np.all(mask == 1)
    D = dict(cols=cols, t=np.array(T), AKs=np.array(AKs), zeta=np.array(zeta),
             salt=np.array(salt), temp=np.array(temp), h=h, S=S, gtx=args.gtx)
    pickle.dump(D, open(fn_out, 'wb'))
    print('wrote %s (%d hours)' % (fn_out, len(T)))


if args.step in ['extract', 'all']:
    for per in periods:
        extract(per)


# =========================================================== helpers
def fracs(h, S):
    """Depth fraction of the w and rho levels of a column of depth h (Vtransform 2):
    z = zeta + (zeta + h) * F, F independent of zeta. Ascending, Fw[0] = -1, Fw[-1] = 0."""
    Fw = (S['hc'] * S['s_w'] + h * S['Cs_w']) / (S['hc'] + h)
    Fr = (S['hc'] * S['s_rho'] + h * S['Cs_r']) / (S['hc'] + h)
    return Fw, Fr


def tracker_K(AKs):
    """trackfun.py's edits, applied to each hourly snapshot (..., N+1 w levels):
    bed / surface w value replaced by the one inside, then 1-2-1 smoothing of
    the interior w levels."""
    A = AKs.copy()
    A[..., 0] = A[..., 1]
    A[..., -1] = A[..., -2]
    K = A.copy()
    K[..., 1:-1] = 0.25 * A[..., :-2] + 0.5 * A[..., 1:-1] + 0.25 * A[..., 2:]
    return K


def reflect(pcs):
    """trackfun.update_position_z: reflection at surface (0) and bed (-1)."""
    top = pcs > 0
    pcs[top] = -np.remainder(pcs[top], 1)
    bot = pcs < -1
    pcs[bot] = -1 - np.remainder(pcs[bot], -1)
    return np.clip(pcs, -1, 0)


def walk(pcs, K, dKdz, zeta, h, Fw, Fr, ndiv, look, rng, nh):
    """Emulate the tracker's vertical random walk (no advection) for nh hours.

    K (nt, N+1) edited AKs on w levels, dKdz (nt, N) on rho levels, zeta (nt).
    look 'nn': K at the nearest w level, dK/dz at the nearest rho level (the
    tracker's KDTree lookups); 'lin': K linear between w levels, dK/dz of that
    piecewise-linear K (constant within a layer). Returns the positions at
    every hour (nh + 1, NP)."""
    dt = 3600.0 / ndiv
    mid_w = 0.5 * (Fw[1:] + Fw[:-1])
    mid_r = 0.5 * (Fr[1:] + Fr[:-1])
    dF = np.diff(Fw)
    N = len(Fr)

    def K_at(x, n, fr):
        Kt = (1 - fr) * K[n] + fr * K[n + 1]
        if look == 'nn':
            return Kt[np.searchsorted(mid_w, x)]
        kl = np.clip(np.searchsorted(Fw, x) - 1, 0, N - 1)
        w = (x - Fw[kl]) / dF[kl]
        return (1 - w) * Kt[kl] + w * Kt[kl + 1]

    def dK_at(x, n, fr):
        Dt = (1 - fr) * dKdz[n] + fr * dKdz[n + 1]
        if look == 'nn':
            return Dt[np.searchsorted(mid_r, x)]
        return Dt[np.clip(np.searchsorted(Fw, x) - 1, 0, N - 1)]

    out = np.empty((nh + 1, len(pcs)), dtype=np.float32)
    out[0] = pcs
    for n in range(nh):
        for nd in range(ndiv):
            fr1 = (nd + 1) / ndiv
            frm = (nd + 0.5) / ndiv
            Hm = h + (1 - frm) * zeta[n] + frm * zeta[n + 1]
            H1 = h + (1 - fr1) * zeta[n] + fr1 * zeta[n + 1]
            dK = dK_at(pcs, n, frm)
            half = reflect(pcs + dK * (dt / 2) / Hm)                # Visser half step
            Kh = np.maximum(K_at(half, n, frm), 0)
            V = rng.standard_normal(len(pcs)) * np.sqrt(2 * Kh / dt) + dK
            pcs = reflect(pcs + V * dt / H1)
        out[n + 1] = pcs
    return out


def euler(M0, Kw, zeta, h, Fw, Fr, dt_e, nh):
    """1-D diffusion of layer masses M (N,) on the column's ROMS layers.

    Layer k has thickness H dF_k, H = h + zeta(t); interface k (w level k,
    1..N-1) has diffusivity Kw[:, k] (hourly, linear in time) over the
    rho-to-rho distance H dFr. No flux at bed and surface. Backward Euler
    (implicit, mass-conserving). Returns M at every hour (nh + 1, N)."""
    N = len(Fr)
    dF = np.diff(Fw)
    dFr = np.diff(Fr)
    nsub = int(round(3600.0 / dt_e))
    M = M0.astype(float).copy()
    out = np.empty((nh + 1, N))
    out[0] = M
    ab = np.zeros((3, N))
    for n in range(nh):
        for s in range(nsub):
            fr = (s + 1) / nsub
            H = h + (1 - fr) * zeta[n] + fr * zeta[n + 1]
            Ki = np.maximum((1 - fr) * Kw[n, 1:-1] + fr * Kw[n + 1, 1:-1], 0)
            a = np.r_[0, Ki / (H * dFr), 0]                         # interfaces 0..N
            ab[1] = 1 + dt_e * (a[:-1] + a[1:]) / (H * dF)
            ab[0, 1:] = -dt_e * a[1:-1] / (H * dF[1:])
            ab[2, :-1] = -dt_e * a[1:-1] / (H * dF[:-1])
            M = solve_banded((1, 1), ab, M)
        out[n + 1] = M
    return out


def layer_hist(x, Fw):
    """Fraction of particles in each ROMS layer, per hour: (nt, N)."""
    N = len(Fw) - 1
    k = np.clip(np.searchsorted(Fw, x) - 1, 0, N - 1)
    return np.stack([np.bincount(kk, minlength=N) for kk in k]) / x.shape[1]


def tenths(x):
    """Fraction of particles in the bottom and top tenth of the column, per hour."""
    return (x < -0.9).mean(axis=1), (x > -0.1).mean(axis=1)


# =========================================================== STEP 2 run
STARTS = ['uniform', 'surf', 'pyc', 'bot']


def run(per):
    fn_out = out_dir / ('runs_%s.p' % per)
    fn_part = out_dir / ('runs_%s_partial.p' % per)
    if fn_out.is_file() and not args.redo:
        print('%s exists, skipping run' % fn_out.name)
        return
    D = pickle.load(open(out_dir / ('cols_%s.p' % per), 'rb'))
    nh = int(round(args.days_run * 24))
    if nh >= len(D['t']):
        raise SystemExit('-days_run %.1f is longer than the extraction (%d h)' % (args.days_run, len(D['t'])))
    R = pickle.load(open(fn_part, 'rb')) if fn_part.is_file() and not args.redo else {}
    rng = np.random.default_rng(args.seed)
    for c in cols:
        if c in R:
            print('  %s %s already done' % (per, c)); continue
        tt = datetime.now()
        ic = D['cols'].index(c)
        h = float(D['h'][ic])
        Fw, Fr = fracs(h, D['S'])
        N = len(Fr)
        zeta = D['zeta'][:, ic]
        Kraw = D['AKs'][:, ic, :]
        Ked = tracker_K(Kraw)
        dz = (h + zeta)[:, None] * np.diff(Fw)[None, :]
        dKdz = np.diff(Ked, axis=1) / dz
        S0 = D['salt'][0, ic, :]
        # halocline = interior w level (3 .. N-3, away from the surface and bed
        # layers) with the largest salinity step at t0
        g = -(S0[1:] - S0[:-1]) / np.diff(Fr)          # g[k-1] belongs to w level k
        k_h = int(np.argmax(g[2:N - 3])) + 3
        lay = {'surf': N - 1, 'pyc': k_h - 1, 'bot': 0}
        x0 = {'uniform': -(np.arange(args.np) + 0.5) / args.np}
        for s, k in lay.items():
            x0[s] = rng.uniform(Fw[k], Fw[k + 1], args.np)
        X0 = np.concatenate([x0[s] for s in STARTS])
        out = dict(h=h, Fw=Fw, Fr=Fr, k_h=k_h, lay=lay, S0=S0, P={}, E={})
        for cf in configs:
            ndiv, look = int(cf[:-3] if cf.endswith('lin') else cf[:-2]), cf[-3:] if cf.endswith('lin') else cf[-2:]
            X = walk(X0.copy(), Ked, dKdz, zeta, h, Fw, Fr, ndiv, look, rng, nh)
            out['P'][cf] = {}
            for m, s in enumerate(STARTS):
                x = X[:, m * args.np:(m + 1) * args.np]
                b10, t10 = tenths(x)
                out['P'][cf][s] = dict(L=layer_hist(x, Fw).astype(np.float32), bot10=b10, top10=t10)
        for kind, Kw in [('raw', Kraw), ('edited', Ked)]:
            out['E'][kind] = {}
            for s in STARTS:
                M0 = np.diff(Fw) if s == 'uniform' else np.eye(N)[lay[s]]
                out['E'][kind][s] = euler(M0, Kw, zeta, h, Fw, Fr, args.dt_e, nh).astype(np.float32)
        R[c] = out
        pickle.dump(R, open(fn_part, 'wb'))
        print('  %s %-8s h %5.1f m, halocline at w level %d (%.1f m deep), %.0f s'
              % (per, c, h, k_h, -Fw[k_h] * h, (datetime.now() - tt).total_seconds()))
        sys.stdout.flush()
    R['meta'] = dict(t=D['t'][:nh + 1], configs=configs, np=args.np, dt_e=args.dt_e, gtx=args.gtx)
    pickle.dump(R, open(fn_out, 'wb'))
    fn_part.unlink()
    print('wrote %s' % fn_out)


if args.step in ['run', 'all']:
    for per in periods:
        run(per)


# =========================================================== STEP 3 plot
CF_COL = {'12nn': 'tab:red', '60nn': 'tab:orange', '180nn': 'gold', '12lin': 'tab:blue', '60lin': 'tab:cyan'}
EK = {'edited': dict(color='k', ls='--', lw=1.6, label='1-D diffusion, tracker K'),
      'raw': dict(color='0.55', ls=':', lw=1.6, label='1-D diffusion, raw ROMS AKs')}
SNAPS = [6, 24, 72]


def cf_label(cf):
    look = 'nearest K (tracker)' if cf.endswith('nn') else 'linear K'
    return 'ndiv %s, %s' % (cf[:-2] if cf.endswith('nn') else cf[:-3], look)


def crossed(L, k_h, s):
    """Fraction on the far side of the halocline (w level k_h): below it for
    the surface patch, above it for the halocline and bed patches."""
    return L[:, :k_h].sum(axis=1) if s == 'surf' else L[:, k_h:].sum(axis=1)


def spread(L, Fr, H):
    """Std of height [m] from layer fractions (layer centres)."""
    m = (L * Fr).sum(axis=1)
    return H * np.sqrt(np.maximum((L * (Fr[None] - m[:, None]) ** 2).sum(axis=1), 0))


def tracker_runs(per):
    """Layer fractions from the real tracker no-advection runs (exp vmix_columns_20261218), if present."""
    P = vc.PERIODS[per]
    out = {}
    for tag, nd in [('12nn', ''), ('60nn', '_ndiv60')]:
        d = Ldir['LOo'] / 'tracks2' / args.gtx / ('vmix_columns_20261218_3d_sh%d_nadv%s_%s' % (P['sh'], nd, per))
        fn = d / ('release_%s.nc' % P['date'])
        if fn.is_file():
            ds = xr.open_dataset(fn)
            out[tag] = ds.cs.values
            ds.close()
    return out


def plot():
    rows = []
    RR = {per: pickle.load(open(out_dir / ('runs_%s.p' % per), 'rb')) for per in periods}
    hrs = {per: np.arange(len(RR[per]['meta']['t'])) for per in periods}
    snaps = [s for s in SNAPS if s < len(hrs[periods[0]])]
    nc, npr = len(cols), len(periods)

    # ---- fig 1: well-mixed test, layer fill / even at 24 h and the last hour
    fig, axs = plt.subplots(npr, nc, figsize=(3.2 * nc, 4.6 * npr), sharey=True, squeeze=False)
    for r, per in enumerate(periods):
        for c, col in enumerate(cols):
            ax = axs[r, c]
            o = RR[per][col]
            dF = np.diff(o['Fw'])
            for cf in RR[per]['meta']['configs']:
                L = o['P'][cf]['uniform']['L']
                for t, ls in [(24, '-'), (hrs[per][-1], ':')]:
                    ax.plot(L[t] / dF, o['Fr'] + 1, color=CF_COL.get(cf, 'k'), ls=ls, lw=1.4,
                            label='%s, %d h' % (cf_label(cf), t) if (r, c) == (0, 0) else None)
            ax.axvline(1, color='k', lw=0.8)
            ax.axhline(o['Fw'][o['k_h']] + 1, color='tab:purple', lw=0.8, alpha=0.6)
            ax.set_xlim(0, 2)
            ax.set_title('%s, %s (h %.0f m)' % (per, col, o['h']), fontsize=10)
            ax.grid(**GRID)
            if r == npr - 1:
                ax.set_xlabel('layer fill / even')
        axs[r, 0].set_ylabel('height in column (0 bed, 1 surface)')
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, frameon=False)
    fig.suptitle('Well-mixed test: particles start evenly, no advection; 1 = still even '
                 '(solid 24 h, dotted %d h; purple = halocline)' % hrs[periods[0]][-1], y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out_dir / 'vmix_wellmixed.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 2: well-mixed test, top / bottom tenth through time
    fig, axs = plt.subplots(npr, nc, figsize=(3.2 * nc, 3.0 * npr), sharex=True, sharey=True, squeeze=False)
    for r, per in enumerate(periods):
        for c, col in enumerate(cols):
            ax = axs[r, c]
            for cf in RR[per]['meta']['configs']:
                q = RR[per][col]['P'][cf]['uniform']
                ax.plot(hrs[per], q['top10'], color=CF_COL.get(cf, 'k'), lw=1.4,
                        label=cf_label(cf) if (r, c) == (0, 0) else None)
                ax.plot(hrs[per], q['bot10'], color=CF_COL.get(cf, 'k'), lw=1.0, ls='--')
            ax.axhline(0.1, color='k', lw=0.8)
            ax.set_title('%s, %s' % (per, col), fontsize=10)
            ax.grid(**GRID)
            if r == npr - 1:
                ax.set_xlabel('hours')
        axs[r, 0].set_ylabel('fraction in top (solid) / bottom (dashed) tenth')
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out_dir / 'vmix_wellmixed_tenths.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 3: patch profiles vs the 1-D diffusion solution, one figure per patch
    for s in ['surf', 'pyc', 'bot']:
        fig, axs = plt.subplots(npr, nc, figsize=(3.2 * nc, 4.6 * npr), sharey=True, squeeze=False)
        for r, per in enumerate(periods):
            for c, col in enumerate(cols):
                ax = axs[r, c]
                o = RR[per][col]
                dF = np.diff(o['Fw'])
                for k, t in enumerate(snaps):
                    a = 0.35 + 0.65 * k / max(len(snaps) - 1, 1)
                    L = o['P']['12nn'][s]['L'][t] if '12nn' in o['P'] else None
                    if L is not None:
                        ax.plot(L / dF, o['Fr'] + 1, color='tab:red', alpha=a, lw=1.5,
                                label='particles (tracker), %d h' % t if (r, c) == (0, 0) else None)
                    for kind in ['edited', 'raw']:
                        ax.plot(o['E'][kind][s][t] / dF, o['Fr'] + 1, alpha=a,
                                **dict(EK[kind], label='%s, %d h' % (EK[kind]['label'], t) if (r, c) == (0, 0) else None))
                ax.axhline(o['Fw'][o['k_h']] + 1, color='tab:purple', lw=0.8, alpha=0.6)
                ax.set_xscale('symlog', linthresh=0.1)
                ax.set_title('%s, %s' % (per, col), fontsize=10)
                ax.grid(**GRID)
                if r == npr - 1:
                    ax.set_xlabel('concentration / column mean')
            axs[r, 0].set_ylabel('height in column (0 bed, 1 surface)')
        fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7.5, frameon=False)
        fig.suptitle('Patch test, %s patch: particles vs 1-D diffusion with the same K' % s, y=0.995, fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
        fig.savefig(out_dir / ('vmix_patch_%s.png' % s), dpi=200, transparent=True, bbox_inches='tight')
        plt.close(fig)

    # ---- fig 4: fraction across the halocline through time, per period
    for per in periods:
        fig, axs = plt.subplots(3, nc, figsize=(3.2 * nc, 8.4), sharex=True, squeeze=False)
        for r, s in enumerate(['surf', 'pyc', 'bot']):
            for c, col in enumerate(cols):
                ax = axs[r, c]
                o = RR[per][col]
                for cf in RR[per]['meta']['configs']:
                    ax.plot(hrs[per], crossed(o['P'][cf][s]['L'], o['k_h'], s), color=CF_COL.get(cf, 'k'),
                            lw=1.4, label=cf_label(cf) if (r, c) == (0, 0) else None)
                for kind in ['edited', 'raw']:
                    ax.plot(hrs[per], crossed(o['E'][kind][s], o['k_h'], s),
                            **dict(EK[kind], label=EK[kind]['label'] if (r, c) == (0, 0) else None))
                ax.set_ylim(0, max(0.05, ax.get_ylim()[1]))
                ax.set_title('%s patch, %s' % (s, col), fontsize=10)
                ax.grid(**GRID)
                if r == 2:
                    ax.set_xlabel('hours')
            axs[r, 0].set_ylabel('fraction across halocline')
        fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False)
        fig.suptitle('%s: how fast a patch crosses the halocline' % per, y=0.995, fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
        fig.savefig(out_dir / ('vmix_patch_cross_%s.png' % per), dpi=200, transparent=True, bbox_inches='tight')
        plt.close(fig)

    # ---- fig 5: the K the walk sees, and one step vs layer thickness
    fig, axs = plt.subplots(2, nc, figsize=(3.2 * nc, 8.4), sharey=True, squeeze=False)
    for c, col in enumerate(cols):
        for per, pc in zip(periods, ['tab:blue', 'tab:orange']):
            D = pickle.load(open(out_dir / ('cols_%s.p' % per), 'rb'))
            ic = D['cols'].index(col)
            o = RR[per][col]
            nh = len(hrs[per])
            Kr = D['AKs'][:nh, ic, :]
            Ke = tracker_K(Kr)
            ax = axs[0, c]
            ax.plot(np.median(Kr, axis=0), o['Fw'] + 1, color=pc, ls=':', lw=1.4, label='%s raw (median)' % per)
            ax.plot(np.median(Ke, axis=0), o['Fw'] + 1, color=pc, lw=1.6, label='%s tracker (median)' % per)
            ax.fill_betweenx(o['Fw'] + 1, np.percentile(Ke, 10, axis=0), np.percentile(Ke, 90, axis=0),
                             color=pc, alpha=0.15, lw=0)
            ax.set_xscale('log')
            ax.set_title(col, fontsize=10)
            ax.grid(**GRID)
            # rms step of one 300 s (ndiv 12) substep, sqrt(2 K dt), over the layer thickness
            dz = o['h'] * np.diff(o['Fw'])
            Kl = 0.5 * (Ke[:, 1:] + Ke[:, :-1])
            ax = axs[1, c]
            ax.plot(np.percentile(np.sqrt(2 * Kl * 300.0), 90, axis=0) / dz, o['Fr'] + 1, color=pc, lw=1.6,
                    label='%s, 90th pct' % per)
            ax.plot(np.median(np.sqrt(2 * Kl * 300.0), axis=0) / dz, o['Fr'] + 1, color=pc, lw=1.0, ls='--',
                    label='%s, median' % per)
            ax.axvline(1, color='k', lw=0.8)
            ax.set_xscale('log')
            ax.grid(**GRID)
    axs[0, 0].set_ylabel('height in column'); axs[1, 0].set_ylabel('height in column')
    for ax in axs[0]:
        ax.set_xlabel('AKs [m2/s] (band 10-90%)')
    for ax in axs[1]:
        ax.set_xlabel('rms step at dt 300 s / layer thickness')
    axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / 'vmix_aks_step.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 6: emulator vs the real tracker (exp vmix_columns_20261218, -no_advection runs)
    TR = {per: tracker_runs(per) for per in periods}
    if any(TR.values()):
        fig, axs = plt.subplots(npr, nc, figsize=(3.2 * nc, 4.6 * npr), sharey=True, squeeze=False)
        for r, per in enumerate(periods):
            for c, col in enumerate(cols):
                ax = axs[r, c]
                o = RR[per][col]
                dF = np.diff(o['Fw'])
                ci = list(vc.COLS).index(col)
                for tag, cs in TR[per].items():
                    x = cs[:len(hrs[per]), ci * vc.NP_COL:(ci + 1) * vc.NP_COL]
                    Lt = layer_hist(x, o['Fw'])
                    for t, ls in [(24, '-'), (hrs[per][-1], ':')]:
                        if t < len(Lt):
                            ax.plot(Lt[t] / dF, o['Fr'] + 1, color='k', ls=ls, lw=2.2, alpha=0.5,
                                    label='real tracker %s, %d h' % (tag, t) if (r, c) == (0, 0) else None)
                        if tag in o['P']:
                            ax.plot(o['P'][tag]['uniform']['L'][t] / dF, o['Fr'] + 1, color=CF_COL[tag], ls=ls,
                                    lw=1.2, label='emulator %s, %d h' % (tag, t) if (r, c) == (0, 0) else None)
                    tb, tt_ = tenths(x)
                    rows.append(dict(period=per, col=col, start='uniform', config='tracker_' + tag,
                                     top10_24h=tt_[24], bot10_24h=tb[24],
                                     top10_end=tt_[min(hrs[per][-1], len(tt_) - 1)],
                                     bot10_end=tb[min(hrs[per][-1], len(tb) - 1)]))
                ax.axvline(1, color='k', lw=0.8)
                ax.set_xlim(0, 2)
                ax.set_title('%s, %s' % (per, col), fontsize=10)
                ax.grid(**GRID)
        fig.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False)
        fig.suptitle('Emulator check: the real tracker (thick grey) vs the emulator (thin colour)', y=0.995, fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
        fig.savefig(out_dir / 'vmix_check_tracker.png', dpi=200, transparent=True, bbox_inches='tight')
        plt.close(fig)
    else:
        print('no vmix_columns_20261218 tracker runs found, skipping the emulator check')

    # ---- summary CSV
    for per in periods:
        tend = hrs[per][-1]
        for col in cols:
            o = RR[per][col]
            H = o['h']
            dF = np.diff(o['Fw'])
            for cf in RR[per]['meta']['configs']:
                q = o['P'][cf]['uniform']
                rows.append(dict(period=per, col=col, start='uniform', config=cf,
                                 top10_24h=q['top10'][24], bot10_24h=q['bot10'][24],
                                 top10_end=q['top10'][tend], bot10_end=q['bot10'][tend],
                                 maxdev_24h=np.abs(q['L'][24] / dF - 1).max(),
                                 maxdev_end=np.abs(q['L'][tend] / dF - 1).max()))
                for s in ['surf', 'pyc', 'bot']:
                    L = o['P'][cf][s]['L']
                    d = dict(period=per, col=col, start=s, config=cf, h=H, k_h=o['k_h'])
                    for t in snaps:
                        d['cross_%dh' % t] = crossed(L, o['k_h'], s)[t]
                        for kind in ['edited', 'raw']:
                            d['cross_%dh_%s' % (t, kind)] = crossed(o['E'][kind][s], o['k_h'], s)[t]
                        d['spread_%dh_vs_edited' % t] = spread(L, o['Fr'], H)[t] / spread(o['E']['edited'][s], o['Fr'], H)[t]
                        d['spread_%dh_vs_raw' % t] = spread(L, o['Fr'], H)[t] / spread(o['E']['raw'][s], o['Fr'], H)[t]
                    rows.append(d)
    T = pd.DataFrame(rows)
    T.to_csv(out_dir / 'vmix_columns_summary.csv', index=False, float_format='%.4f')
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(T[T.start == 'uniform'][['period', 'col', 'config', 'top10_24h', 'bot10_24h', 'top10_end', 'bot10_end']].to_string(index=False))
        print(T[(T.start != 'uniform')][['period', 'col', 'start', 'config', 'cross_24h', 'cross_24h_edited',
                                          'cross_24h_raw', 'spread_24h_vs_edited']].to_string(index=False))
    print('figures and vmix_columns_summary.csv in %s' % out_dir)


if args.step in ['plot', 'all']:
    plot()
