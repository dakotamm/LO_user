"""
Re-entry vs expulsion of BOTTOM water leaving Lovejoy (pc_lj), per pcsrc release,
and whether its seasonal cycle is just the residence-time cycle.

Particles: cove cohort (pcmap twin) starting inside pc_lj (cove cells with
i <= 60) in the bottom third (cs0 <= -2/3); volume = release-tide volume. Same
starters as the residence time of 20261217_pc_lj_do_residence_ts.py (exits.p).
Inside/outside is horizontal (J, I), hourly; J < 0 counts as outside.

Per particle:
  first exit   first hourly frame outside pc_lj (exit time = that frame - 0.5 h)
  gap          hours from the first exit to the first frame back inside
Fate of each leaver, judged over a fixed window -W h after its first exit (only
leavers whose window fits inside the -days record are classified, so every
release is judged over the same post-exit time):
  tidal return   back within -gap_tide h (default 12: the next flood)
  later return   back after more than -gap_tide h, within W
  expelled       not back within W (default 72 h)
Per release (volume-weighted over the bottom-third starters):
  res_d       mean time to first exit, non-leavers counted at -days (= exits.p
              residence; the plot step checks it against residence_<gtx>_2024.csv)
  f_tidal, f_later, f_expel   fate fractions of the classified leavers (sum 1)
  f_return    f_tidal + f_later
  res2_d      time inside up to the SECOND exit: res_d + the length of the
              second visit (0 for water that never comes back within -days)
  expo_d      time inside over all visits within -days (exposure time):
              res_d + every hour inside after the first exit
              (res_d <= res2_d <= expo_d by construction)
  t_in_d      mean total time inside over -days (re-entries count; hour count,
              differs from expo_d by the half-hour exit convention)
  reentry_share  share of the hours spent inside that come after the first
              exit (i.e. after leaving and coming back)
  ret_bot     share of returners whose first frame back is in the bottom third
Also stores hourly never/still curves (bottom third) per release, and per
particle: w (volume) and the hourly inside/outside record packed to bits
(Xbits, np.packbits along time; nf frames), so any further re-entry metric
can be computed on the Mac without another apogee run.

Re-entry count (plot step, from Xbits): number of outside->inside steps in the
-Wc h after a particle's first exit (default 168 h = 7 d), for leavers whose
first exit leaves that much record (first exit by day 7; most leave by day 2).
A fixed window keeps late leavers from being undercounted.

Seasonal test (plot step): OLS of each fate fraction on res_d; the residual is
fitted with an annual + semiannual harmonic of t0 day-of-year. F-test p uses an
effective n from the lag-1 autocorrelation of the residual (releases sorted in
time): n_eff = n (1 - r1) / (1 + r1).

Steps:
  -step reduce  (apogee; needs the pcsrc reduced files) -> reentry_<gtx>_<year>.p
                checkpoints to reentry_<gtx>_<year>_partial.p after every release
  -step plot    (Mac, from that .p) -> reentry_ts_<gtx>_<year>.png, reentry_res3_<gtx>_<year>.png, reentry_count_<gtx>_<year>.png,
                reentry_vs_res_<gtx>_<year>.png, reentry_<gtx>_<year>.csv
Output: LO_output/DM_outs/20261221_pc_lj_reentry/

apogee:
  nohup python 20261221_pc_lj_reentry.py -step reduce > pc_lj_reentry.log 2>&1 &
Mac (after copying reentry_wb1_t0_xn11abbur00_2024.p into DM_outs/20261221_pc_lj_reentry/):
  python 20261221_pc_lj_reentry.py -step plot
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
p.add_argument('-W', type=int, default=72, help='post-exit window for the fate [h]')
p.add_argument('-gap_tide', type=int, default=12, help='tidal-return limit [h]')
p.add_argument('-Wc', type=int, default=168, help='post-exit window for the re-entry count [h]')
args = p.parse_args()

I_LJ = 60
Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261221_pc_lj_reentry'
Lfun.make_dir(out_dir)
out_fn = out_dir / ('reentry_%s_%s.p' % (args.gtx, args.year))
part_fn = out_dir / ('reentry_%s_%s_partial.p' % (args.gtx, args.year))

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
    inside = R['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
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
        ins = ok & inside[np.where(ok, J, 0), np.where(ok, I, 0)]
        CS = np.where(H['CS'][:nf] == -32768, np.nan, H['CS'][:nf] / 1e4)
        w_all = pr.release_tide_vol(P, t0, Vseg, h, A, R)
        m = np.where((P.cohort.values == 'cove') & ins[0] & (CS[0] <= -2 / 3))[0]
        X = ins[:, m]                                   # (nf, n) inside pc_lj
        w = w_all[m]
        n = len(m)
        cols = np.arange(n)

        left = ~X.all(axis=0)
        ke = np.where(left, np.argmax(~X, axis=0), nf)           # first outside frame
        after = X & (np.arange(nf)[:, None] > ke[None, :])      # inside, after first exit
        back = after.any(axis=0)
        kr = np.where(back, np.argmax(after, axis=0), nf)        # first frame back inside
        gap = np.where(back, kr - ke, np.inf)
        after2 = ~X & (np.arange(nf)[:, None] > kr[None, :])     # outside again, after the return
        k2 = np.where(back, np.where(after2.any(axis=0), np.argmax(after2, axis=0), nf), kr)
        stay2 = np.where(back, k2 - kr, 0)                        # frames inside on the second visit

        # fate over a fixed post-exit window
        elig = left & (ke + args.W <= nf - 1)
        tidal = elig & (gap <= args.gap_tide)
        later = elig & (gap > args.gap_tide) & (gap <= args.W)
        expel = elig & ~(gap <= args.W)
        we = w[elig].sum()
        fr = lambda s: float(w[s].sum() / we) if we > 0 else np.nan

        t_exit = np.where(left, ke - 0.5, (nf - 1)) / 24          # censored at the record end
        t_in = X.sum(axis=0) / 24                                 # hourly frames inside
        res = float(np.sum(w * t_exit) / w.sum())
        tin = float(np.sum(w * t_in) / w.sum())
        n_pre = np.minimum(ke, nf)                                # frames inside before first exit
        share = 1 - float(np.sum(w * n_pre) / np.sum(w * X.sum(axis=0)))
        res2 = res + float(np.sum(w * stay2) / w.sum()) / 24              # inside time to the 2nd exit
        expo = res + float(np.sum(w * (X.sum(axis=0) - n_pre)) / w.sum()) / 24   # all visits
        cs_back = CS[np.minimum(kr, nf - 1), cols]
        rb = back & (gap <= args.W) & elig
        rec = dict(t0=t0, n_start=n, n_left=int(left.sum()), n_elig=int(elig.sum()),
                   frac_cens=float(1 - left.mean()) if n else np.nan,
                   res_d=res, t_in_d=tin, reentry_share=share, res2_d=res2, expo_d=expo,
                   f_tidal=fr(tidal), f_later=fr(later), f_expel=fr(expel),
                   ret_bot=float(w[rb & (cs_back <= -2 / 3)].sum() / w[rb].sum()) if rb.any() else np.nan,
                   gap_med_h=float(np.median(gap[rb])) if rb.any() else np.nan,
                   never=(np.logical_and.accumulate(X, axis=0) @ w / w.sum()).astype(np.float32),
                   still=(X @ w / w.sum()).astype(np.float32),
                   nf=nf, w=w.astype(np.float32), Xbits=np.packbits(X, axis=0))
        OUT[fn.stem] = rec
        pickle.dump(OUT, open(part_fn, 'wb'))
        print('  %-13s n %4d  res %.2f d  tidal/later/expel %.2f/%.2f/%.2f  re-entry share %.2f'
              % (fn.stem, n, res, rec['f_tidal'], rec['f_later'], rec['f_expel'], rec['reentry_share']),
              flush=True)
    pickle.dump(OUT, open(out_fn, 'wb'))
    part_fn.unlink(missing_ok=True)
    print('saved %s (%d releases)' % (out_fn, len(OUT)), flush=True)

# ================================================================ plot ===
else:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import matplotlib.patheffects as pe
    from scipy import stats

    OUT = pickle.load(open(out_fn, 'rb'))
    keys = ['t0', 'n_start', 'n_left', 'n_elig', 'frac_cens', 'res_d', 'res2_d', 'expo_d', 't_in_d', 'reentry_share',
            'f_tidal', 'f_later', 'f_expel', 'ret_bot', 'gap_med_h']
    df = pd.DataFrame([dict(sub_tag=k, **{c: v[c] for c in keys}) for k, v in OUT.items()])
    df = df.sort_values('t0').reset_index(drop=True)
    df['f_return'] = df.f_tidal + df.f_later
    df['month'] = df.t0.dt.month
    df.to_csv(out_dir / ('reentry_%s_%s.csv' % (args.gtx, args.year)), index=False, float_format='%.4g')

    # check against the residence series built from exits.p
    rfn = Ldir['LOo'] / 'DM_outs' / '20261217_pc_lj_do_residence_ts' / ('residence_%s_%s.csv' % (args.gtx, args.year))
    if rfn.exists():
        RR = pd.read_csv(rfn).set_index('sub_tag').res_d.reindex(df.sub_tag)
        print('res_d vs residence csv: max |diff| %.3f d (n %d)'
              % (np.nanmax(np.abs(RR.values - df.res_d.values)), RR.notna().sum()))

    doy = df.t0.dt.dayofyear.values + df.t0.dt.hour.values / 24
    ph = 2 * np.pi * doy / 365.25
    HARM = np.c_[np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]

    def harm_test(y):
        """annual+semiannual harmonic fit of y (mean removed); R2, p with n_eff, fitted curve"""
        y = y - y.mean()
        Xh = np.c_[np.ones(len(y)), HARM]
        b, *_ = np.linalg.lstsq(Xh, y, rcond=None)
        yhat = Xh @ b
        r2 = 1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2)
        e = y - yhat
        r1 = np.corrcoef(e[:-1], e[1:])[0, 1]
        neff = len(y) * (1 - r1) / (1 + r1) if r1 > 0 else len(y)
        k = HARM.shape[1]
        F = (r2 / k) / ((1 - r2) / max(neff - k - 1, 1))
        return r2, stats.f.sf(F, k, max(neff - k - 1, 1)), neff, b

    FATES = [('f_return', 'returned (any)', '#333333'),
             ('f_tidal', 'tidal return ($\\leq$%d h)' % args.gap_tide, '#4565e8'),
             ('f_later', 'later return (%d-%d h)' % (args.gap_tide, args.W), '#2a9d8f'),
             ('f_expel', 'expelled (>%d h)' % args.W, '#e04256')]
    print('\nn releases %d; residence median %.2f d (%.2f-%.2f)'
          % (len(df), df.res_d.median(), df.res_d.min(), df.res_d.max()))
    print('%-14s %6s %6s %6s | %5s %5s | %8s %8s %5s' % ('', 'mean', 'DJF', 'JJA', 'r_res', 'R2', 'raw_hR2', 'resid_hR2', 'p'))
    FIT = {}
    sea = df.month.map(lambda mo: {12: 'DJF', 1: 'DJF', 2: 'DJF', 6: 'JJA', 7: 'JJA', 8: 'JJA'}.get(mo, ''))
    for c, lab, col in FATES + [('reentry_share', 'reentry share', 'k')]:
        y, x = df[c].values, df.res_d.values
        ok = np.isfinite(y)
        sl, ic, r, pv, _ = stats.linregress(x[ok], y[ok])
        res = np.full(len(y), np.nan)
        res[ok] = y[ok] - (ic + sl * x[ok])
        r2raw = harm_test(y[ok])[0]
        r2h, ph_, neff, b = harm_test(res[ok])
        FIT[c] = dict(sl=sl, ic=ic, r=r, res=res, r2h=r2h, p=ph_, b=b)
        print('%-14s %6.2f %6.2f %6.2f | %5.2f %5.2f | %8.2f %8.2f %5.3f'
              % (c, np.nanmean(y), np.nanmean(y[sea == 'DJF']), np.nanmean(y[sea == 'JJA']),
                 r, r ** 2, r2raw, r2h, ph_))

    FS = 13
    GRID = dict(color='lightgray', linestyle='--', alpha=0.5)
    LBL = lambda ax, s: ax.text(0.01, 0.95, s, transform=ax.transAxes, fontsize=FS + 1, fontweight='bold',
                                va='top', path_effects=[pe.withStroke(linewidth=3, foreground='w')])

    # ---------------- figure 1: time series
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11.5, 7.4))
    e, f = df[df.sub_tag.str.startswith('E')], df[df.sub_tag.str.startswith('F')]

    def series(ax, c, col, lab=None):
        ax.plot(df.t0, df[c], '-', color=col, lw=1.0, alpha=0.8, label=lab)
        ax.plot(e.t0, e[c], 'o', ms=3.5, mfc='none', mec=col, mew=1.0)
        ax.plot(f.t0, f[c], 's', ms=3.5, color=col)

    series(axes[0], 'res_d', '#333333')
    axes[0].set_ylabel('residence time\n[d]', fontsize=FS)
    for c, lab, col in FATES[1:]:
        series(axes[1], c, col, lab)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel('fate of leavers\n[volume fraction]', fontsize=FS)
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncols=3, fontsize=FS - 3, frameon=False)
    series(axes[2], 'reentry_share', '#7b3294')
    axes[2].set_ylim(0, max(0.05, float(df.reentry_share.max()) * 1.1))
    axes[2].set_ylabel('time inside after\nre-entry [fraction]', fontsize=FS)
    for ax, s in zip(axes, 'abc'):
        ax.grid(**GRID)
        ax.tick_params(labelsize=FS - 2)
        LBL(ax, s)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    y0 = df.t0.min().year
    axes[-1].set_xlim(pd.Timestamp('%d-01-01' % y0), pd.Timestamp('%d-01-01' % (y0 + 1)))
    fig.tight_layout(h_pad=0.6)
    fig.align_ylabels(axes)
    fn = out_dir / ('reentry_ts_%s_%s.png' % (args.gtx, args.year))
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)

    # ---------------- figure 4: re-entry count per leaver
    if all('Xbits' in v for v in OUT.values()):
        NMAX = 10                                         # last bin = NMAX or more
        rows, hist = [], {}
        for k, v in OUT.items():
            X = np.unpackbits(v['Xbits'], axis=0, count=v['nf']).astype(bool)
            nf, w = v['nf'], v['w'].astype(float)
            left = ~X.all(axis=0)
            ke = np.where(left, np.argmax(~X, axis=0), nf)
            el = left & (ke + args.Wc <= nf - 1)
            ent = ~X[:-1] & X[1:]                         # entry between frame t and t+1
            t = np.arange(1, nf)[:, None]
            nret = (ent & (t > ke[None, :]) & (t <= ke[None, :] + args.Wc)).sum(axis=0)
            nret, w = nret[el], w[el]
            h_ = np.bincount(np.minimum(nret, NMAX), weights=w, minlength=NMAX + 1)
            hist[k] = h_ / h_.sum() if h_.sum() > 0 else np.full(NMAX + 1, np.nan)
            ret = nret > 0
            rows.append(dict(sub_tag=k, n_el=int(el.sum()),
                             mean_ret=np.sum(w * nret) / w.sum() if w.sum() > 0 else np.nan,
                             mean_ret_returners=np.sum(w[ret] * nret[ret]) / w[ret].sum() if ret.any() else np.nan,
                             f_ge2=w[nret >= 2].sum() / w.sum() if w.sum() > 0 else np.nan))
        C = pd.DataFrame(rows).set_index('sub_tag').reindex(df.sub_tag).reset_index()
        for c in ['n_el', 'mean_ret', 'mean_ret_returners', 'f_ge2']:
            df[c] = C[c].values
        df.to_csv(out_dir / ('reentry_%s_%s.csv' % (args.gtx, args.year)), index=False, float_format='%.4g')
        HH = np.array([hist[k] for k in df.sub_tag])          # (nrel, NMAX+1), time-sorted
        e, f = df[df.sub_tag.str.startswith('E')], df[df.sub_tag.str.startswith('F')]   # used by series()
        SEAS = [('DJF', [12, 1, 2], '#2c7bb6'), ('MAM', [3, 4, 5], '#1a9641'),
                ('JJA', [6, 7, 8], '#fdae61'), ('SON', [9, 10, 11], '#d7191c')]
        fig = plt.figure(figsize=(11.5, 7.4))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1])
        ax = fig.add_subplot(gs[0])
        nn = np.arange(NMAX + 1)
        ax.bar(nn, np.nanmean(HH, axis=0), color='#c4c4c4', width=0.8, label=args.year)
        for sn, mos, col in SEAS:
            ss = df.month.isin(mos).values
            ax.plot(nn, np.nanmean(HH[ss], axis=0), 'o-', color=col, lw=1.6, ms=5, label=sn)
        ax.set_xticks(nn)
        ax.set_xticklabels([str(i) for i in nn[:-1]] + ['$\\geq$%d' % NMAX])
        ax.set_xlabel('times back inside pc_lj within %d d of the first exit' % (args.Wc // 24), fontsize=FS - 1)
        ax.set_ylabel('fraction of leavers', fontsize=FS)
        ax.legend(loc='upper right', fontsize=FS - 3, ncols=5, framealpha=0.9)
        ax2 = fig.add_subplot(gs[1])
        series(ax2, 'mean_ret', '#333333', 'all leavers')
        series(ax2, 'mean_ret_returners', '#7b3294', 'leavers that come back')
        ax2.set_ylim(0, None)
        ax2.set_ylabel('mean times\nback inside', fontsize=FS)
        ax2.legend(loc='upper left', bbox_to_anchor=(0.03, 1.0), ncols=2, fontsize=FS - 3, framealpha=0.9)
        ax2.xaxis.set_major_locator(mdates.MonthLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax2.set_xlim(pd.Timestamp('%d-01-01' % y0), pd.Timestamp('%d-01-01' % (y0 + 1)))
        for a, s in zip([ax, ax2], 'ab'):
            a.grid(**GRID)
            a.tick_params(labelsize=FS - 2)
            LBL(a, s)
        fig.tight_layout(h_pad=1.0)
        fig.align_ylabels([ax, ax2])
        fn = out_dir / ('reentry_count_%s_%s.png' % (args.gtx, args.year))
        fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
        plt.close(fig)
        print('wrote %s' % fn)
        print('returns per leaver (within %d h of first exit), fraction 0..%d+:' % (args.Wc, NMAX))
        print('  %s ' % args.year + ' '.join('%.2f' % x for x in np.nanmean(HH, axis=0)))
        for sn, mos, col in SEAS:
            ss = df.month.isin(mos).values
            if ss.any():
                print('  %s  ' % sn + ' '.join('%.2f' % x for x in np.nanmean(HH[ss], axis=0))
                      + '   mean/leaver %.2f, mean/returner %.2f' % (np.nanmean(df.mean_ret[ss]), np.nanmean(df.mean_ret_returners[ss])))
    else:
        print('no Xbits in %s: rerun -step reduce for the re-entry count figure' % out_fn.name)

    # ---------------- figure 3: three residence times + return fractions
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11.5, 5.6))
    for c, lab, col in [('expo_d', 'all visits (exposure)', '#7b3294'),
                        ('res2_d', 'second exit', '#e08214'),
                        ('res_d', 'first exit', '#333333')]:
        series(axes[0], c, col, lab)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel('time inside pc_lj\n[d]', fontsize=FS)
    axes[0].legend(loc='upper left', bbox_to_anchor=(0.03, 1.0), ncols=3, fontsize=FS - 3, framealpha=0.9)
    for c, lab, col in [('f_return', 'return within %d h' % args.W, '#333333'),
                        ('f_tidal', 'return within one tide ($\\leq$%d h)' % args.gap_tide, '#4565e8')]:
        series(axes[1], c, col, lab)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel('fraction of\nleavers', fontsize=FS)
    axes[1].legend(loc='upper left', bbox_to_anchor=(0.03, 1.0), ncols=2, fontsize=FS - 3, framealpha=0.9)
    for ax, s in zip(axes, 'ab'):
        ax.grid(**GRID)
        ax.tick_params(labelsize=FS - 2)
        LBL(ax, s)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axes[-1].set_xlim(pd.Timestamp('%d-01-01' % y0), pd.Timestamp('%d-01-01' % (y0 + 1)))
    fig.tight_layout(h_pad=0.6)
    fig.align_ylabels(axes)
    fn = out_dir / ('reentry_res3_%s_%s.png' % (args.gtx, args.year))
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)
    for c in ['res_d', 'res2_d', 'expo_d', 'f_return', 'f_tidal']:
        print('%-8s median %.2f  range %.2f-%.2f' % (c, df[c].median(), df[c].min(), df[c].max()))

    # ---------------- figure 2: vs residence (top), residual vs season (bottom)
    cmap = plt.get_cmap('twilight_shifted')
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    xx = np.linspace(df.res_d.min(), df.res_d.max(), 50)
    dd = np.linspace(1, 366, 200)
    pp = 2 * np.pi * dd / 365.25
    for k, (c, lab, col) in enumerate(FATES):
        F_ = FIT[c]
        ax = axes[0, k]
        sc = ax.scatter(df.res_d, df[c], c=doy, cmap=cmap, vmin=1, vmax=366, s=22, edgecolor='k', lw=0.3)
        ax.plot(xx, F_['ic'] + F_['sl'] * xx, '-', color=col, lw=2)
        ax.set_title(lab, fontsize=FS - 1, color=col)
        ax.text(0.97, 0.05, 'r = %.2f' % F_['r'], transform=ax.transAxes, ha='right', fontsize=FS - 2)
        ax.set_xlabel('residence time [d]', fontsize=FS - 1)
        ax.set_ylim(0, 1)
        ax = axes[1, k]
        ax.axhline(0, color='k', lw=0.6)
        ax.scatter(doy, F_['res'], c=doy, cmap=cmap, vmin=1, vmax=366, s=18, edgecolor='k', lw=0.3)
        b = F_['b']
        ax.plot(dd, b[0] + np.c_[np.cos(pp), np.sin(pp), np.cos(2 * pp), np.sin(2 * pp)] @ b[1:], color=col, lw=2)
        ax.text(0.97, 0.05, 'harmonic R$^2$ %.2f, p %.3f' % (F_['r2h'], F_['p']), transform=ax.transAxes,
                ha='right', fontsize=FS - 3)
        lim = 1.3 * np.nanmax(np.abs(F_['res']))
        ax.set_ylim(-lim, lim)                       # harmonic can run off where there are no releases
        ax.set_xticks([1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336])
        ax.set_xticklabels(list('JFMAMJJASOND'))
        ax.set_xlim(1, 366)
        ax.set_xlabel('release date', fontsize=FS - 1)
        for a in axes[:, k]:
            a.grid(**GRID)
            a.tick_params(labelsize=FS - 3)
    axes[0, 0].set_ylabel('fraction of leavers', fontsize=FS - 1)
    axes[1, 0].set_ylabel('residual from\nresidence fit', fontsize=FS - 1)
    for ax, s in zip(axes.ravel(), 'abcdefgh'):
        LBL(ax, s)
    fig.tight_layout()
    fn = out_dir / ('reentry_vs_res_%s_%s.png' % (args.gtx, args.year))
    fig.savefig(fn, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print('wrote %s' % fn)
