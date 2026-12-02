"""
Does the water that crosses Lovejoy (pc_lj) come from the LOW-DO part of the
region it could have come from, and does that change between the winter and
low-DO fortnights?  All 17 releases (2024), surface third and bottom third.

STEP 1  DO at origin (DO0) for every crosser: oxygen from the pc_sp_cycle
        fortnight box at the release hour, at the start cell (j0, i0),
        linearly interpolated in z to the starting depth z0.
STEP 2  the AVAILABLE water at the same hour: every cell of upper Saratoga
        (pcsrc_regions 'spu') and the outer cove (cove cells seaward of pc_lj),
        all levels, each weighted by its volume (dz * A). That is the water
        the crossers were drawn from.
STEP 3  selectivity: each crosser's DO0 percentile within the available water
        at its release (the volume-weighted ECDF of available DO evaluated at
        DO0). A random draw gives a mean of 0.5; below 0.5 = drawn from the
        lower-DO part of the region.
        Per release: crossing-volume-weighted median DO0 and mean percentile;
        available-water median DO.
STEP 3b DO ANOMALY of the inflow vs the seasonal expectation (mg/L), per
        release (crossing-volume-weighted means):
          anom       = mean DO0 - mean DO of the available water at that hour
                       (the 'random draw' expectation; carries the season)
          anom_depth = mean over crossers of E[DO | their starting depth]
                       - available mean: the part due to WHICH DEPTHS the
                       inflow starts at (E[DO|z] = volume-weighted mean of the
                       available water in 2 m depth bins)
          anom_horiz = mean over crossers of DO0 - E[DO | starting depth]:
                       the part due to WHERE at that depth it starts
          anom = anom_depth + anom_horiz; z_anom = anom / std of available DO
        Figure origin_do_anom.png: rows = layer, the three terms per release,
        winter vs low DO.
STEP 4  figure origin_do.png: rows = layer; columns =
          (a) DO0 distribution of crossers vs available water (volume-weighted
              CDFs), winter and low DO
          (b) per-release mean percentile, winter vs low DO (0.5 line = random)
          (c) per-release median DO: available water vs crossers at origin

Output: LO_output/DM_outs/20261201_pc_lj_origin_do/<gtx>/ (origin_do.png,
        releases.csv, crossers.p)

-exclude 'outer cove,mouth': drop those origin zones (pcsrc_regions.spu_zones names,
plus 'outer cove') from BOTH the crossers and the available water; outputs get
_ex_<zones>.

run 20261201_pc_lj_origin_do.py [-exclude 'outer cove,mouth']
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

import pcsrc_regions as pr
import pclj_do_bg as dob

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-exclude', default='', help="comma list of origin zones to drop, e.g. 'outer cove,mouth'")
args = p.parse_args()
EXCL = [z.strip() for z in args.exclude.split(',') if z.strip()]
ETAG = ('_ex_' + '_'.join(z.replace(' ', '') for z in EXCL)) if EXCL else ''

LAYERS = [('surf', '_surf', 'surface third'), ('bot', '', 'bottom third')]
SEASONS = ['winter', 'low DO']
SCOL = {'winter': '#2a78d6', 'low DO': '#e8000d'}
I_LJ = 60

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_layer_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_origin_do' / args.gtx
Lfun.make_dir(out_dir)

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
glon, glat, gh = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
gmask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, glon, glat, gmask == 1)
outer = R['cove'] & (np.indices(glon.shape)[1] > I_LJ)
Zg = pr.spu_zones(glon, glat, gh, R)
ZONE = np.full(glon.shape, '', dtype=object)          # origin zone name per grid cell
ZONE[outer] = 'outer cove'
for k, zn in enumerate(pr.ZNAMES):
    ZONE[Zg == k] = zn
assert all(z in ['outer cove'] + pr.ZNAMES for z in EXCL), EXCL
avail = (R['spu'] | outer) & ~np.isin(ZONE, EXCL)
print('excluded origin zones:', EXCL or 'none')

# ------------------------------------------------- box hour helpers ---
_open = {}


def box_hour(t):
    """(oxygen mg/L (N,M,L) box, z_rho, zeta, h, j-offset, i-offset) at hour t."""
    fn = dob.find_box(Ldir, args.gtx, t)
    if fn not in _open:
        ds = xr.open_dataset(fn)
        j0 = int(np.argmin(np.abs(glat[:, 0] - float(ds.lat_rho[0, 0]))))
        i0 = int(np.argmin(np.abs(glon[0, :] - float(ds.lon_rho[0, 0]))))
        assert np.allclose(glon[j0:j0 + ds.sizes['eta_rho'], i0:i0 + ds.sizes['xi_rho']], ds.lon_rho.values)
        _open[fn] = (ds, pd.DatetimeIndex(ds.ocean_time.values), j0, i0)
    ds, ot, j0, i0 = _open[fn]
    k = ot.get_loc(pd.Timestamp(t))
    return (ds.oxygen.values[k] * 32 / 1000, ds.z_rho.values[k], ds.zeta.values[k], ds.h.values,
            ds.s_w.values, ds.Cs_w.values, float(ds.hc), j0, i0)


def do_at(ox, zr, jb, ib, z):
    """DO at box column (jb, ib) interpolated to z (m, negative down)."""
    return np.array([np.interp(zz, zr[:, j, i], ox[:, j, i]) for j, i, zz in zip(jb, ib, z)])


def wq(v, w, q=0.5):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(c, q), len(v) - 1)])


# ============================================================ STEPS 1-3 ===
rows, CR, AV = [], [], {}
for lay, sfx, lname in LAYERS:
    X = pd.read_pickle(in_dir / ('crossings%s.p' % sfx))
    REL = pd.read_csv(in_dir / ('summary%s.csv' % sfx), parse_dates=['t0'])
    for _, r in REL.iterrows():
        ox, zr, zeta, hb, s_w, Cs_w, hc, j0, i0 = box_hour(r.t0)
        # available water: volume-weighted DO over spu + outer cove, all levels
        S = (hc * s_w[:, None, None] + hb[None] * Cs_w[:, None, None]) / (hc + hb[None])
        dz = np.diff(zeta[None] + (zeta[None] + hb[None]) * S, axis=0)
        mb = avail[j0:j0 + hb.shape[0], i0:i0 + hb.shape[1]]
        Ab = A[j0:j0 + hb.shape[0], i0:i0 + hb.shape[1]]
        av_do = ox[:, mb].ravel()
        av_w = (dz[:, mb] * Ab[mb][None]).ravel()
        # seasonal expectation: available-water mean, and its mean by depth (2 m bins)
        av_d = -zr[:, mb].ravel()
        DB = np.arange(0, 102, 2.0)
        num = np.histogram(av_d, DB, weights=av_w * av_do)[0]
        den = np.histogram(av_d, DB, weights=av_w)[0]
        gd = den > 0
        Ez_c, Ez_v = (0.5 * (DB[1:] + DB[:-1]))[gd], num[gd] / den[gd]
        av_mean = (av_w * av_do).sum() / av_w.sum()
        av_std = np.sqrt((av_w * (av_do - av_mean) ** 2).sum() / av_w.sum())
        o = np.argsort(av_do); av_do, av_w = av_do[o], av_w[o]
        av_cdf = np.cumsum(av_w) / av_w.sum()
        AV[(lay, r.sub_tag)] = (av_do, av_w)
        x = X[X.sub_tag == r.sub_tag]
        x = x[~np.isin(ZONE[x.j0.values, x.i0.values], EXCL)]
        if len(x) == 0:
            continue
        jb, ib = x.j0.values - j0, x.i0.values - i0
        DO0 = do_at(ox, zr, jb, ib, -x.z0.values)
        pct = np.interp(DO0, av_do, av_cdf)
        Ez = np.interp(x.z0.values, Ez_c, Ez_v)          # expected DO at each crosser's starting depth
        ww = x.w.values
        DO0_mean = np.average(DO0, weights=ww)
        CR.append(pd.DataFrame(dict(layer=lay, season=r.season, sub_tag=r.sub_tag, w=x.w.values,
                                    z0=x.z0.values, DO0=DO0, pct=pct, DOexp_z=Ez,
                                    av_mean=av_mean, row=x.index.values)))   # row = index in crossings[_surf].p
        rows.append(dict(layer=lay, season=r.season, sub_tag=r.sub_tag, t0=r.t0, n=len(x),
                         av_DO_med=wq(av_do, av_w), DO0_med=wq(DO0, x.w.values),
                         pct_mean=np.average(pct, weights=x.w.values),
                         av_mean=av_mean, av_std=av_std, DO0_mean=DO0_mean, anom=DO0_mean - av_mean,
                         anom_depth=np.average(Ez, weights=ww) - av_mean,
                         anom_horiz=np.average(DO0 - Ez, weights=ww),
                         z_anom=(DO0_mean - av_mean) / av_std))
    print('STEP 1-3: %s done' % lname)
T = pd.DataFrame(rows)
C = pd.concat(CR, ignore_index=True)
T.to_csv(out_dir / ('releases%s.csv' % ETAG), index=False, float_format='%.4g')
C.to_pickle(out_dir / ('crossers%s.p' % ETAG))


def perm_p(v, isw):
    obs = v[isw].mean() - v[~isw].mean(); n, nw = len(v), isw.sum(); cnt = tot = 0
    for c in itertools.combinations(range(n), nw):
        m = np.zeros(n, bool); m[list(c)] = True
        cnt += abs(v[m].mean() - v[~m].mean()) >= abs(obs) - 1e-12; tot += 1
    return cnt / tot


for lay, _, lname in LAYERS:
    t = T[T.layer == lay]
    print('\n%s (release means, [min-max])' % lname)
    for col, lab in [('av_DO_med', 'available water median DO'), ('DO0_med', 'crossers median DO at origin'),
                     ('pct_mean', 'crossers mean DO percentile'), ('av_mean', 'available water MEAN DO'),
                     ('DO0_mean', 'crossers MEAN DO at origin'), ('anom', 'ANOMALY (crossers - available)'),
                     ('anom_depth', '  depth part'), ('anom_horiz', '  location part'),
                     ('z_anom', 'anomaly / available std')]:
        s = ['%s %.2f [%.2f-%.2f]' % (se, t[t.season == se][col].mean(), t[t.season == se][col].min(),
                                       t[t.season == se][col].max()) for se in SEASONS]
        print('  %-32s %s   p=%.3f' % (lab, '   '.join(s), perm_p(t[col].values, (t.season == 'winter').values)))

# ============================================================ STEP 4 ===
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), gridspec_kw=dict(width_ratios=[1.4, 0.8, 1]))
for r_, (lay, _, lname) in enumerate(LAYERS):
    ax = axs[r_, 0]
    for se in SEASONS:
        c = C[(C.layer == lay) & (C.season == se)]
        o = np.argsort(c.DO0.values)
        ax.plot(c.DO0.values[o], np.cumsum(c.w.values[o]) / c.w.sum(), color=SCOL[se], lw=2.2,
                label='%s crossers (origin)' % se)
        av = [AV[(lay, st)] for st in T[(T.layer == lay) & (T.season == se)].sub_tag]
        v = np.concatenate([a[0] for a in av]); w = np.concatenate([a[1] for a in av])
        o = np.argsort(v)
        ax.plot(v[o], np.cumsum(w[o]) / w.sum(), color=SCOL[se], lw=1.4, ls='--',
                label='%s available water' % se)
    ax.axvline(2, color='#e8000d', lw=0.8, ls=':')
    ax.set_xlabel('DO [mg/L]'); ax.set_ylabel('%s\ncumulative volume fraction' % lname)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='upper left')
    ax = axs[r_, 1]
    t = T[T.layer == lay]
    for k, se in enumerate(SEASONS):
        v = t[t.season == se].pct_mean.values
        ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, color=SCOL[se], s=30, zorder=3)
        ax.plot([k - 0.25, k + 0.25], [v.mean()] * 2, color=SCOL[se], lw=2.5)
    ax.axhline(0.5, color='k', lw=0.8, ls='--')
    ax.set_xticks([0, 1]); ax.set_xticklabels(SEASONS); ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1); ax.set_ylabel('mean DO percentile of origin\n(0.5 = random draw)')
    ax.grid(axis='y', alpha=0.3)
    ax = axs[r_, 2]
    for k, se in enumerate(SEASONS):
        tt = t[t.season == se]
        for m_, (col, mk, lab) in enumerate([('av_DO_med', 's', 'available water'), ('DO0_med', 'o', 'crossers at origin')]):
            xx = k + (m_ - 0.5) * 0.3
            ax.scatter(np.full(len(tt), xx), tt[col], marker=mk, color=SCOL[se], s=26,
                       facecolors='none' if m_ == 0 else SCOL[se], zorder=3,
                       label=lab if k == 1 else None)
    ax.axhline(2, color='#e8000d', lw=0.8, ls=':')
    ax.set_xticks([0, 1]); ax.set_xticklabels(SEASONS); ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel('median DO per release [mg/L]'); ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='upper right')
fig.suptitle('%s: DO at the origin of water crossing Lovejoy (pc_lj) within 7 d vs the water available '
             '(upper Saratoga + outer cove), 2024 fortnights%s' % (args.gtx, '\nEXCLUDING origin zones: ' + ', '.join(EXCL) if EXCL else ''), fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / ('origin_do%s.png' % ETAG), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('\nSTEP 4: saved origin_do%s.png ->' % ETAG, out_dir)

# ----------------------------------------------------------- STEP 3b fig ---
TERMS = [('anom', 'anomaly\n(inflow - expected)'), ('anom_depth', 'depth part'), ('anom_horiz', 'location part')]
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for a_, (lay, _, lname) in enumerate(LAYERS):
    ax = axs[a_]
    t = T[T.layer == lay]
    for k, (col, lab) in enumerate(TERMS):
        for s_, se in enumerate(SEASONS):
            v = t[t.season == se][col].values
            xx = k + (s_ - 0.5) * 0.32
            ax.scatter(xx + np.linspace(-0.05, 0.05, len(v)), v, color=SCOL[se], s=24, zorder=3,
                       label=se if k == 0 else None)
            ax.plot([xx - 0.12, xx + 0.12], [v.mean()] * 2, color=SCOL[se], lw=2.5)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(range(len(TERMS))); ax.set_xticklabels([l for _, l in TERMS])
    ax.set_title(lname, fontsize=11); ax.grid(axis='y', alpha=0.3)
    if a_ == 0:
        ax.set_ylabel('DO anomaly of the inflow at its origin [mg/L]\n(vs random draw from the available water)')
        ax.legend(fontsize=9)
fig.suptitle('%s: DO anomaly of water crossing pc_lj within 7 d, per release, 2024 fortnights%s'
             % (args.gtx, '\nEXCLUDING origin zones: ' + ', '.join(EXCL) if EXCL else ''), fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / ('origin_do_anom%s.png' % ETAG), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('saved origin_do_anom%s.png' % ETAG)
