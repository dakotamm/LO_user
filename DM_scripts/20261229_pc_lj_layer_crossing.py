"""
WHY does pc_lj residence get long?  Step 4b: does the internal diurnal tide flush pc_lj by moving water BETWEEN layers?
Shear alone is reversible; water leaves for good only if it is not on the return path when the flow reverses.
Test: water that changes layer (across the mode-1 node, step 3: ~0.55 of the depth above the bed, cs = -0.45) around
its exit should be expelled more often, and the layer-switching rate should rise with the internal D1 and fall as residence grows.

Particles: pcsrc cove cohort starting inside pc_lj (cove & i <= 60), ALL depths (the never_efold_all starters),
weighted by release-tide volume (pcsrc_regions.release_tide_vol), as 20261221_pc_lj_reentry.py.
Layer: upper if cs > -cs_div (default -0.45), else lower.
Per release:
    sw12, sw24   share of particles inside pc_lj at frame k AND k+L that are in the other layer at k+L, frames k in [0, WIN)
    leavers      first exit ke (first frame outside); layer at ke; switched = layer at ke+12 != layer at ke
                 fate over W = 72 h after ke: tidal return (<= 12 h) / later (12-72 h) / expelled (not back by 72 h)
    f_expel_sw, f_expel_nosw   expelled share of switched / non-switched leavers; same split by exit layer
Saved per particle (Mac re-analysis without apogee): w, CS (int8, cs*100, -128 = NaN) and Xbits (packed inside record)

apogee:  nohup python 20261229_pc_lj_layer_crossing.py -step reduce -year 2024 > pc_lj_layer_crossing.log 2>&1 &
         (checkpoints to layer_crossing_<gtx>_<year>_partial.p after every release; rerun resumes)
Mac:     copy layer_crossing_wb1_t0_xn11abbur00_2024.p into DM_outs/20261229_pc_lj_layer_crossing/, then
         python 20261229_pc_lj_layer_crossing.py -step plot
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
p.add_argument('-cs_div', type=float, default=-0.45, help='layer divide in cs (mode-1 node)')
p.add_argument('-win', type=float, default=3.0, help='window for the switching rate [d]')
p.add_argument('-W', type=int, default=72, help='post-exit fate window [h]')
p.add_argument('-gap_tide', type=int, default=12, help='tidal-return limit [h]')
p.add_argument('-L', type=int, default=12, help='post-exit switch lag [h]')
p.add_argument('-res', default='never_efold_all', help='plot step: residence column')
args = p.parse_args()
I_LJ = 60

Ldir = Lfun.Lstart(gridname='wb1')
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_lj_layer_crossing'
Lfun.make_dir(out_dir)
out_fn = out_dir / ('layer_crossing_%s_%s.p' % (args.gtx, args.year))
part_fn = out_dir / ('layer_crossing_%s_%s_partial.p' % (args.gtx, args.year))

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
    REG = pr.regions(Ldir, lon, lat, mask == 1)
    inside = REG['cove'] & (np.indices(lon.shape)[1] <= I_LJ)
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
        w_all = pr.release_tide_vol(P, t0, Vseg, h, A, REG)
        m = np.where((P.cohort.values == 'cove') & ins[0])[0]
        X, cs, w = ins[:, m], CS[:, m], w_all[m]
        n = len(m)
        cols = np.arange(n)
        up = np.where(np.isfinite(cs), cs > args.cs_div, False)
        okc = np.isfinite(cs)

        # switching rate of water inside pc_lj, frames k in [0, win)
        nk = int(round(args.win * 24))
        sw = {}
        for L in (12, 24):
            k = np.arange(min(nk, nf - L))
            both = X[k] & X[k + L] & okc[k] & okc[k + L]
            chg = both & (up[k] != up[k + L])
            sw[L] = float((chg * w).sum() / (both * w).sum()) if both.any() else np.nan
            sw['%d_up' % L] = float(((chg & up[k]) * w).sum() / ((both & up[k]) * w).sum())
            sw['%d_lo' % L] = float(((chg & ~up[k]) * w).sum() / ((both & ~up[k]) * w).sum())

        # leavers: layer at exit, switch in the L h after, fate over W
        left = ~X.all(axis=0)
        ke = np.where(left, np.argmax(~X, axis=0), nf)
        after = X & (np.arange(nf)[:, None] > ke[None, :])
        back = after.any(axis=0)
        kr = np.where(back, np.argmax(after, axis=0), nf)
        gap = np.where(back, kr - ke, np.inf)
        elig = left & (ke + max(args.W, args.L) <= nf - 1)
        kk = np.minimum(ke, nf - 1)
        kl = np.minimum(ke + args.L, nf - 1)
        up_e, up_l = up[kk, cols], up[kl, cols]
        okl = elig & okc[kk, cols] & okc[kl, cols]
        swl = okl & (up_e != up_l)
        expel = ~(gap <= args.W)
        tidal = gap <= args.gap_tide

        def share(sel, what):
            return float(w[sel & what].sum() / w[sel].sum()) if w[sel].sum() > 0 else np.nan

        rec = dict(t0=t0, n=n, n_elig=int(okl.sum()), sw12=sw[12], sw24=sw[24], sw12_up=sw['12_up'], sw12_lo=sw['12_lo'],
                   sw24_up=sw['24_up'], sw24_lo=sw['24_lo'],
                   f_sw_leavers=share(okl, swl), f_exit_up=share(okl, up_e),
                   f_expel=share(okl, expel), f_tidal=share(okl, tidal),
                   f_expel_sw=share(swl, expel), f_expel_nosw=share(okl & ~swl, expel),
                   f_tidal_sw=share(swl, tidal), f_tidal_nosw=share(okl & ~swl, tidal),
                   f_expel_up=share(okl & up_e, expel), f_expel_lo=share(okl & ~up_e, expel),
                   f_expel_sw_up=share(swl & up_e, expel), f_expel_sw_lo=share(swl & ~up_e, expel),
                   f_expel_nosw_up=share(okl & ~swl & up_e, expel), f_expel_nosw_lo=share(okl & ~swl & ~up_e, expel),
                   res_d=float(np.sum(w * np.where(left, ke - 0.5, nf - 1) / 24) / w.sum()),
                   nf=nf, w=w.astype(np.float32),
                   CS=np.where(okc, np.round(cs * 100), -128).astype(np.int8), Xbits=np.packbits(X, axis=0))
        OUT[fn.stem] = rec
        pickle.dump(OUT, open(part_fn, 'wb'))
        print('  %-13s n %4d res %.2f d  sw12 %.2f sw24 %.2f  leavers switched %.2f  expel sw/nosw %.2f/%.2f'
              % (fn.stem, n, rec['res_d'], rec['sw12'], rec['sw24'], rec['f_sw_leavers'], rec['f_expel_sw'], rec['f_expel_nosw']),
              flush=True)
    pickle.dump(OUT, open(out_fn, 'wb'))
    part_fn.unlink(missing_ok=True)
    print('saved %s (%d releases)' % (out_fn, len(OUT)), flush=True)

# ================================================================ plot ===
else:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats

    D = Ldir['LOo'] / 'DM_outs'
    OUT = pickle.load(open(out_fn, 'rb'))
    keys = ['t0', 'n', 'n_elig', 'res_d', 'sw12', 'sw24', 'sw12_up', 'sw12_lo', 'sw24_up', 'sw24_lo', 'f_sw_leavers', 'f_exit_up',
            'f_expel', 'f_tidal', 'f_expel_sw', 'f_expel_nosw', 'f_tidal_sw', 'f_tidal_nosw', 'f_expel_up', 'f_expel_lo',
            'f_expel_sw_up', 'f_expel_sw_lo', 'f_expel_nosw_up', 'f_expel_nosw_lo']
    df = pd.DataFrame([dict(sub_tag=k, **{c: v[c] for c in keys}) for k, v in OUT.items()]).sort_values('t0').reset_index(drop=True)
    # residence + internal D1 (step 3) + its tide / wind parts (step 4a), 2024 only
    it_fn = D / '20261229_pc_residence_internal_tide' / ('releases_%s_win%gd.csv' % (args.res, args.win))
    d1_fn = D / '20261229_pc_residence_d1_forcing' / ('releases_%s_win%gd.csv' % (args.res, args.win))
    if args.year == '2024' and it_fn.exists():
        IT = pd.read_csv(it_fn)
        df = df.merge(IT[['sub_tag', args.res, 'pc_lj_bc_D1', 'pc_lj_N2w', 'pc_lj_tid_lay']], on='sub_tag', how='left')
        if d1_fn.exists():
            df = df.merge(pd.read_csv(d1_fn)[['sub_tag', 'pc_lj_rms_yT', 'pc_lj_rms_yW']], on='sub_tag', how='left')
        rcol = args.res
    else:
        rcol = 'res_d'
    df.to_csv(out_dir / ('layer_crossing_%s_%s.csv' % (args.gtx, args.year)), index=False, float_format='%.4g')
    y = np.log(df[rcol].to_numpy())

    def r1(e):
        return np.corrcoef(e[:-1], e[1:])[0, 1]

    def rp(a, b):
        r = np.corrcoef(a, b)[0, 1]
        k = max(r1(a) * r1(b), 0)
        ne = len(a) * (1 - k) / (1 + k)
        return r, 2 * stats.t.sf(abs(r) * np.sqrt((ne - 2) / (1 - r ** 2)), max(ne - 2, 1))

    def resid(a, c):
        C = np.c_[np.ones(len(a)), c]
        return a - C @ np.linalg.lstsq(C, a, rcond=None)[0]

    rows = []
    for v in ['sw12', 'sw24', 'sw12_up', 'sw12_lo', 'f_sw_leavers', 'f_expel', 'f_expel_sw', 'f_expel_nosw']:
        r, pv = rp(df[v].to_numpy(), y)
        row = {'var': v, 'mean': df[v].mean(), 'r_log_res': r, 'p': pv}
        if 'pc_lj_bc_D1' in df:
            bc = np.log(df.pc_lj_bc_D1.to_numpy())
            row['r_log_bcD1'] = rp(df[v].to_numpy(), bc)[0]
        rows.append(row)
    ST = pd.DataFrame(rows)
    d = df.f_expel_sw - df.f_expel_nosw
    tt = stats.ttest_1samp(d.dropna(), 0)
    k = max(r1(d.dropna().to_numpy()), 0)
    print('expelled share, switched - not switched: mean %+.3f (median %+.3f); t-test p %.2g (n %d, lag-1 r %.2f)'
          % (d.mean(), d.median(), tt.pvalue, d.notna().sum(), k))
    if 'pc_lj_bc_D1' in df:
        bc = np.log(df.pc_lj_bc_D1.to_numpy())
        sw = df.sw12.to_numpy()
        print('mediation: res ~ bc_D1 %+.2f -> given sw12 %+.2f;  res ~ sw12 given bc_D1 %+.2f'
              % (rp(bc, y)[0], rp(resid(bc, sw), resid(y, sw))[0], rp(resid(sw, bc), resid(y, bc))[0]))
    ST.to_csv(out_dir / ('layer_crossing_r_%s_%s.csv' % (args.gtx, args.year)), index=False, float_format='%.4g')
    print(ST.to_string(index=False, float_format='%.3g'))

    fig, axs = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    ax = axs[0, 0]
    sc = ax.scatter(df.sw12, df[rcol], c=df.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=16, edgecolor='k', lw=.2)
    ax.set_yscale('log')
    ax.set_xlabel('share inside pc_lj in the OTHER layer 12 h later (first %g d)' % args.win)
    ax.set_ylabel('%s [d]' % rcol)
    ax.set_title('layer switching vs residence: r %+.2f' % ST.set_index('var').loc['sw12', 'r_log_res'], loc='left', fontsize=10)
    ax.grid(alpha=.3, which='both')
    fig.colorbar(sc, ax=ax).set_label('month')
    ax = axs[0, 1]
    if 'pc_lj_bc_D1' in df:
        ax.scatter(df.pc_lj_bc_D1 * 100, df.sw12, c=df.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=16, edgecolor='k', lw=.2)
        ax.set_xscale('log')
        ax.set_xlabel('pc_lj internal D1, rms [cm s$^{-1}$] (step 3)')
        ax.set_title('internal D1 vs layer switching: r %+.2f' % ST.set_index('var').loc['sw12', 'r_log_bcD1'], loc='left', fontsize=10)
    else:
        ax.text(.5, .5, 'internal-D1 metrics are 2024 only', ha='center', transform=ax.transAxes)
    ax.set_ylabel('12 h layer-switch share')
    ax.grid(alpha=.3, which='both')
    ax = axs[0, 2]
    for c, lab, col in [('sw12_up', 'upper starters', '#D55E00'), ('sw12_lo', 'lower starters', '#0072B2')]:
        ax.plot(df.t0, df[c], '.-', c=col, lw=.8, ms=3, label=lab)
    ax.plot(df.t0, df.sw12, 'k-', lw=1.5, label='all')
    ax.set_ylabel('12 h layer-switch share')
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.3)
    ax.set_title('switching share through the year', loc='left', fontsize=10)
    ax = axs[1, 0]
    ax.scatter(df.f_expel_nosw, df.f_expel_sw, c=df.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=16, edgecolor='k', lw=.2)
    lim = [min(df.f_expel_nosw.min(), df.f_expel_sw.min()) - .05, 1]
    ax.plot(lim, lim, 'k--', lw=1)
    ax.set_xlabel('expelled share, leavers that did NOT switch layer in %d h' % args.L)
    ax.set_ylabel('expelled share, leavers that switched')
    ax.set_title('paired per release: mean diff %+.3f, p %.2g' % (d.mean(), tt.pvalue), loc='left', fontsize=10)
    ax.grid(alpha=.3)
    ax = axs[1, 1]
    m = [df[c].mean() for c in ['f_expel_nosw_up', 'f_expel_sw_up', 'f_expel_nosw_lo', 'f_expel_sw_lo']]
    ax.bar(range(4), m, color=['#D55E00', '#F0A070', '#0072B2', '#70A8D0'], edgecolor='k', lw=.4)
    ax.set_xticks(range(4), ['exit upper\nstayed', 'exit upper\nswitched', 'exit lower\nstayed', 'exit lower\nswitched'])
    ax.set_ylabel('expelled share (mean over releases)')
    ax.set_title('fate by exit layer and switch', loc='left', fontsize=10)
    ax.grid(alpha=.3, axis='y')
    ax = axs[1, 2]
    ax.scatter(df.f_expel, df[rcol], c=df.t0.dt.month, cmap='twilight', vmin=.5, vmax=12.5, s=16, edgecolor='k', lw=.2)
    ax.set_yscale('log')
    ax.set_xlabel('expelled share of leavers (72 h)')
    ax.set_ylabel('%s [d]' % rcol)
    ax.set_title('expulsion vs residence: r %+.2f' % ST.set_index('var').loc['f_expel', 'r_log_res'], loc='left', fontsize=10)
    ax.grid(alpha=.3, which='both')
    fig.suptitle('Step 4b: layer crossing at pc_lj (divide cs %.2f), %s %s, %d releases' % (args.cs_div, args.gtx, args.year, len(df)))
    fig.savefig(out_dir / ('layer_crossing_%s_%s.png' % (args.gtx, args.year)), dpi=150, transparent=True)
    plt.close(fig)
    print('saved', out_dir)
