"""
Of the water ENTERING Penn Cove, how much has been inside before (left and came
back)? 2024 pcsrc releases, both cohorts (upper Saratoga + cove twin).

Boundaries (horizontal, hourly (J, I); J < 0 counts as outside):
  cove   the whole cove (pc1 segments, mouth = pc_lp)
  lj     inside Lovejoy (cove cells with i <= 60), as in 20261221_pc_lj_reentry.py
Entry = outside at frame k-1, inside at frame k. Each entry keeps the frame of
the particle's last time inside before it (klast; -1 if never inside earlier in
the record, the start frame counting as inside).

Return within a look-back L: the particle was inside at some frame in [k-L, k-1].
The record starts at the release, so a particle's history before t0 is unknown:
only entries with k >= L are scored, which makes every scored entry's look-back
complete. Volume = release-tide volume (pcsrc_regions.release_tide_vol).

Water not seeded at t0 (Skagit Bay, south, rivers) carries no particles and is
left out of the denominator; it is almost all first-time water, so the return
fraction is an upper bound, more so for long L (entries scored later, when more
of the cove is unlabelled; winter most).

Steps:
  -step reduce  (apogee; needs the 2024 pcsrc reduced files) -> entries_<gtx>_<year>.p
                checkpoints to entries_<gtx>_<year>_partial.p after every release
  -step plot    (Mac, from that .p) -> entry_history_<gtx>_<year>.png + .csv
Output: LO_output/DM_outs/20261229_pc_entry_history/

apogee:
  nohup python 20261229_pc_entry_history.py -step reduce > pc_entry_history.log 2>&1 &
Mac (after copying entries_wb1_t0_xn11abbur00_2024.p into DM_outs/20261229_pc_entry_history/):
  python 20261229_pc_entry_history.py -step plot
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from lo_tools import Lfun

p = argparse.ArgumentParser()
p.add_argument('-step', default='reduce', choices=['reduce', 'plot'])
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-year', default='2024')
p.add_argument('-days', type=float, default=14.0, help='record length used [d]')
p.add_argument('-L', default='12,24,72', help='look-back windows for the time series [h]')
p.add_argument('-Lmax', type=int, default=168, help='longest look-back for the pooled curve [h]')
args = p.parse_args()

I_LJ = 60
LINES = ['cove', 'lj']
Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_entry_history'
Lfun.make_dir(out_dir)
out_fn = out_dir / ('entries_%s_%s.p' % (args.gtx, args.year))
part_fn = out_dir / ('entries_%s_%s_partial.p' % (args.gtx, args.year))

# ============================================================== reduce ===
if args.step == 'reduce':
    import xarray as xr
    import pcsrc_regions as pr

    red_dir = Ldir['LOo'] / 'DM_outs' / '20261013_pcsrc_reduce' / args.gtx
    g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
    lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
    A = 1 / (g.pm.values * g.pn.values)
    mask = g.mask_rho.values
    g.close()
    R = pr.regions(Ldir, lon, lat, mask == 1)
    MASK = dict(cove=R['cove'], lj=R['cove'] & (np.indices(lon.shape)[1] <= I_LJ))
    segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                            / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
    Vseg = segds.volume.to_pandas()
    segds.close()

    fns = sorted(red_dir.glob('[EF]_%s.*.p' % args.year))
    OUT = pickle.load(open(part_fn, 'rb')) if part_fn.exists() else {}
    print('%d reduced files; %d already done' % (len(fns), len(OUT)), flush=True)
    for fn in fns:
        if fn.stem in OUT:
            continue
        D = pickle.load(open(fn, 'rb'))
        meta, P, H = D['meta'], D['P'], D['H']
        t0 = pd.Timestamp(meta['t0'])
        nf = min(meta['nf'], int(round(args.days * 24)) + 1)
        J = H['J'][:nf].astype(int)
        I = H['I'][:nf].astype(int)
        ok = J >= 0
        Jc, Ic = np.where(ok, J, 0), np.where(ok, I, 0)
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        w = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        rec = dict(t0=t0, nf=nf, w=w.astype(np.float32),
                   coh=(P.cohort.values == 'cove').astype(np.int8))   # 1 = cove cohort, 0 = upper SP
        msg = []
        for ln in LINES:
            X = ok & MASK[ln][Jc, Ic]                                       # (nf, NP) inside
            kk, pp = np.nonzero(~X[:-1] & X[1:])                            # entry between frames k-1 and k
            kk = kk + 1
            last = np.maximum.accumulate(np.where(X, np.arange(nf)[:, None], -1), axis=0)
            klast = last[kk - 1, pp]                                        # last frame inside before the entry
            rec[ln] = dict(k=kk.astype(np.int16), p=pp.astype(np.int32), klast=klast.astype(np.int16),
                           cs=CS[kk, pp].astype(np.float16),
                           Vin=(X.astype(np.float32) @ rec['w']))          # labelled volume inside, hourly
            msg.append('%s %6d entries (%.2f seen before)' % (ln, len(kk), np.mean(klast >= 0) if len(kk) else np.nan))
        OUT[fn.stem] = rec
        pickle.dump(OUT, open(part_fn, 'wb'))
        print('  %-13s  %s' % (fn.stem, '  '.join(msg)), flush=True)
    pickle.dump(OUT, open(out_fn, 'wb'))
    part_fn.unlink(missing_ok=True)
    print('saved %s (%d releases)' % (out_fn, len(OUT)), flush=True)

# ================================================================ plot ===
else:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    OUT = pickle.load(open(out_fn, 'rb'))
    LS = [int(x) for x in args.L.split(',')]
    SEAS = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
            6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}
    LAY = dict(all=lambda cs: np.ones(len(cs), bool), bot=lambda cs: cs <= -2 / 3)

    # ---------------- per-release return fractions
    rows = []
    for tag, v in OUT.items():
        r = dict(sub_tag=tag, t0=v['t0'])
        for ln in LINES:
            E = v[ln]
            k, klast, we = E['k'].astype(int), E['klast'].astype(int), v['w'][E['p']].astype(float)
            cs = E['cs'].astype(float)
            for lay, f in LAY.items():
                for L in LS:
                    s = (k >= L) & f(cs)
                    ret = s & (klast >= 0) & (k - klast <= L)
                    r['%s_%s_L%d' % (ln, lay, L)] = we[ret].sum() / we[s].sum() if s.any() else np.nan
            r['%s_Vent_d' % ln] = we[k >= 1].sum() / (v['nf'] / 24)   # labelled entering volume per day [m3/d]
        rows.append(r)
    df = pd.DataFrame(rows).sort_values('t0').reset_index(drop=True)
    df['season'] = df.t0.dt.month.map(SEAS)
    df.to_csv(out_dir / ('entry_history_%s_%s.csv' % (args.gtx, args.year)), index=False, float_format='%.4g')

    print('volume share of entering water that was inside within the previous L h (median over releases)')
    print('%-5s %-4s %4s  %5s  %5s %5s %5s %5s' % ('line', 'lay', 'L', 'year', 'DJF', 'MAM', 'JJA', 'SON'))
    for ln in LINES:
        for lay in LAY:
            for L in LS:
                c = '%s_%s_L%d' % (ln, lay, L)
                sm = df.groupby('season')[c].median()
                print('%-5s %-4s %4d  %5.2f  %5.2f %5.2f %5.2f %5.2f'
                      % (ln, lay, L, df[c].median(), sm.get('DJF', np.nan), sm.get('MAM', np.nan),
                         sm.get('JJA', np.nan), sm.get('SON', np.nan)))

    # ---------------- pooled look-back curve (entries >= Lmax h after release)
    Lgrid = np.arange(2, args.Lmax + 1)
    CUR = {}
    for ln in LINES:
        G, W, C, S = [], [], [], []
        for tag, v in OUT.items():
            E = v[ln]
            k, klast = E['k'].astype(int), E['klast'].astype(int)
            s = k >= args.Lmax
            G.append(np.where(klast[s] >= 0, k[s] - klast[s], 10 ** 6))
            W.append(v['w'][E['p'][s]].astype(float))
            C.append(E['cs'][s].astype(float))
            S.append(np.full(s.sum(), SEAS[v['t0'].month]))
        G, W, C, S = map(np.concatenate, (G, W, C, S))
        cur = lambda m: np.array([W[m & (G <= L)].sum() for L in Lgrid]) / W[m].sum()
        CUR[ln] = dict(all=cur(np.ones(len(G), bool)), bot=cur(C <= -2 / 3),
                       **{s: cur(S == s) for s in ['DJF', 'MAM', 'JJA', 'SON']})

    FS = 13
    GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
    LBL = lambda ax, s: ax.text(0.01, 0.97, s, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold',
                                va='top', path_effects=[pe.withStroke(linewidth=3, foreground='w')])
    LCOL = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
    SCOL = dict(DJF='#2c7bb6', MAM='#1a9641', JJA='#d7191c', SON='#fdae61')
    NAME = dict(cove='whole cove', lj='inside Lovejoy (pc_lj)')

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), gridspec_kw=dict(height_ratios=[1, 1]))
    e, f = df[df.sub_tag.str.startswith('E')], df[df.sub_tag.str.startswith('F')]
    for j, ln in enumerate(LINES):
        ax = axes[0, j]
        for L, col in zip(LS, LCOL):
            c = '%s_all_L%d' % (ln, L)
            ax.plot(df.t0, df[c], '-', color=col, lw=1.0, alpha=0.8, label='within %d h' % L)
            ax.plot(e.t0, e[c], 'o', ms=3, mfc='none', mec=col, mew=0.8)
            ax.plot(f.t0, f[c], 's', ms=3, color=col)
        ax.set_ylim(0, 1)
        ax.set_title(NAME[ln], fontsize=FS)
        ax.tick_params(axis='x', labelrotation=30)
        if j == 0:
            ax.set_ylabel('entering water that was\ninside before [fraction]', fontsize=FS)
            ax.legend(loc='upper right', fontsize=FS - 3, frameon=False)
        ax = axes[1, j]
        for s in ['DJF', 'MAM', 'JJA', 'SON']:
            ax.plot(Lgrid, CUR[ln][s], '-', color=SCOL[s], lw=1.2, label=s)
        ax.plot(Lgrid, CUR[ln]['all'], 'k-', lw=2.2, label=args.year + ', all depths')
        ax.plot(Lgrid, CUR[ln]['bot'], 'k--', lw=2.0, label=args.year + ', bottom-third entries')
        ax.set_xlim(0, args.Lmax)
        ax.set_xticks(np.arange(0, args.Lmax + 1, 24))
        ax.set_ylim(0, 1)
        ax.set_xlabel('look-back [h]', fontsize=FS)
        if j == 0:
            ax.set_ylabel('entering water inside\nwithin look-back [fraction]', fontsize=FS)
            ax.legend(loc='lower right', fontsize=FS - 3, frameon=False)
    for ax, s in zip(axes.flat, 'abcd'):
        ax.grid(**GRID)
        LBL(ax, s)
    fig.tight_layout()
    fn = out_dir / ('entry_history_%s_%s.png' % (args.gtx, args.year))
    fig.savefig(fn, dpi=200, transparent=True)
    plt.close(fig)
    print('saved', fn)
