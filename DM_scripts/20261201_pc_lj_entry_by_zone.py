"""
Where on Lovejoy (pc_lj) does bottom-third (-layer bot) or surface-third
(-layer surf) inflow enter, depending on where in
upper Saratoga it started?  Winter vs low-DO fortnight, 2024.

Reads the bottom-third crossers from 20261201_pc_lj_bottom_source.py
(crossings.p + summary.csv: same releases, same crossing rule: first
outside -> inside step within 7 d, cs at the line <= -2/3), so it runs on the
Mac in seconds.

STEP 1  origin group per crosser: the upper-Saratoga zone of its start cell
        (pcsrc_regions.spu_zones, approved 2026-12-01), or 'outer cove' for
        cove-cohort particles that started seaward of pc_lj.
STEP 2  zone volume at each release = what that zone's particles stand for at
        the release tide: sum over seeded cells of A * stride**2 * (h + zeta0),
        zeta0 from the tef2 segment volumes (pc_lp_p for upper Saratoga, the
        cove segments for the outer cove) -- the same rule as
        pcsrc_regions.release_tide_vol, so it adds up exactly to the crossers'
        weights.
STEP 3  where each crosser enters: position along pc_lj and depth. The
        position is lat interpolated between the last outside frame and the
        first inside frame with the same lon fraction used for cs_x; depth =
        cs_x * h at pc_lj (u-face mean depth at that lat, mean sea level).
STEP 4  table per zone x season (summary.csv):
          V_zone       zone volume per release [m3]
          V_lay        bottom-third crossing volume per release within 7 d [m3]
          efficiency   V_lay / V_zone  (how much of the zone's water does it)
          share        V_lay / all bottom-third crossing volume in the season
          y_med, z_med volume-weighted median entry position (km from the
                       north end of pc_lj) and entry depth [m]
          north_frac   share of the zone's crossing volume entering the north
                       half of pc_lj
          lag_med      volume-weighted median hours to the crossing
STEP 5  figures
          summary.png    share and efficiency per zone, winter vs low DO
          entry_xs.png   pc_lj cross-section per zone (rows) and season
                         (columns): crossing volume per release in
                         along-line x depth bins, looking OUT of the cove
                         (north at left), pc_lj bottom drawn

Output: LO_output/DM_outs/20261201_pc_lj_entry_by_zone/<gtx>/   (-layer surf: every name gets _surf)

run 20261201_pc_lj_entry_by_zone.py
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun

import pcsrc_regions as pr

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-dz', type=float, default=2.0, help='depth bin [m] for the cross-sections')
p.add_argument('-layer', default='bot', choices=['bot', 'surf'])
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
in_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_bottom_source' / args.gtx
out_dir = Ldir['LOo'] / 'DM_outs' / '20261201_pc_lj_entry_by_zone' / args.gtx
Lfun.make_dir(out_dir)
SFX = '' if args.layer == 'bot' else '_surf'
LNAME = {'bot': 'bottom-third', 'surf': 'surface-third'}[args.layer]
LFRAC = {'bot': 2 / 3, 'surf': 1 / 3}[args.layer]          # depth fraction of the layer edge

X = pd.read_pickle(in_dir / ('crossings%s.p' % SFX))
REL = pd.read_csv(in_dir / ('summary%s.csv' % SFX), parse_dates=['t0'])
SEASONS = ['winter', 'low DO']
I_LJ = 60

g = xr.open_dataset(Ldir['grid'] / 'grid.nc')
lon, lat, h = g.lon_rho.values, g.lat_rho.values, g.h.values
A = 1 / (g.pm.values * g.pn.values)
mask = g.mask_rho.values
g.close()
R = pr.regions(Ldir, lon, lat, mask == 1)

# ============================================================ STEP 1 ===
Z = pr.spu_zones(lon, lat, h, R)
GROUPS = ['outer cove', 'mouth', 'Oak Harbor', 'north shore', 'central', 'Skagit arm', 'south trough']
GCOL = {'outer cove': '#8c8a85', 'Oak Harbor': '#b5651d', 'mouth': '#e8a33d', 'Skagit arm': '#1baf7a',
        'north shore': '#2a78d6', 'south trough': '#c2453b', 'central': '#8e6cc9'}
zi = Z[X.j0.values, X.i0.values]
X['zone'] = np.where(X.cohort == 'cove', 'outer cove',
                     np.array(pr.ZNAMES + ['?'])[np.where(zi >= 0, zi, len(pr.ZNAMES))])
print('STEP 1: crossers by origin group\n', X.groupby(['season', 'zone']).size().unstack(0).reindex(GROUPS))

# ============================================================ STEP 2 ===
segds = xr.open_dataset(Ldir['LOo'] / 'extract' / args.gtx / 'tef2'
                        / 'segments_2024.01.01_2025.12.31_wb1_pc1_trapsN00.nc')
Vseg = segds.volume.to_pandas()
segds.close()
outer = R['cove'] & (np.indices(lon.shape)[1] > I_LJ)
cellmask = {'outer cove': (outer & pr.seed_mask(R, 'cove'), 'cove')}
for k, zn in enumerate(pr.ZNAMES):
    cellmask[zn] = ((Z == k) & pr.seed_mask(R, 'spu'), 'spu')
SEGS = {'cove': pr.COVE_SEGS, 'spu': ['pc_lp_p']}


def zeta0(t0, rn):
    V0 = Vseg[SEGS[rn]].sum(axis=1).reindex([t0], method='nearest').values[0]
    return (V0 - (h[R[rn]] * A[R[rn]]).sum()) / A[R[rn]].sum()


vz = []
for _, r in REL.iterrows():
    for zn, (m, rn) in cellmask.items():
        st = pr.SEED[rn]['stride']
        vz.append(dict(sub_tag=r.sub_tag, season=r.season, zone=zn,
                       V_zone=(A[m] * st ** 2 * np.maximum(h[m] + zeta0(r.t0, rn), 0)).sum()))
VZ = pd.DataFrame(vz)
print('\nSTEP 2: zone volume per release [km3]\n',
      (VZ.groupby(['zone', 'season']).V_zone.mean().unstack() / 1e9).reindex(GROUPS).round(3))

# ============================================================ STEP 3 ===
s_lj = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'sections_wb1_pc1' / 'pc_lj.p', 'rb'))
lon_lj = float(np.mean(s_lj.x.values.astype(float)))
sect = pd.read_pickle(Ldir['LOo'] / 'extract' / 'tef2' / 'sect_df_wb1_pc1.p')
fj = np.sort(sect[sect.sn == 'pc_lj'].j.values)                       # u-face rows
lat_f = lat[fj, I_LJ]
h_f = 0.5 * (h[fj, I_LJ] + h[fj, I_LJ + 1])
dy = float(np.diff(lat[:, 0]).mean()) * 111.32                       # km per row
y_n = lat_f.max() + 0.5 * dy / 111.32                                # north end of the line
km = lambda la: (y_n - la) * 111.32                                  # km from the north end


def entry(r):
    jo, io, ji, ii = r.J[-2], r.I[-2], r.J[-1], r.I[-1]
    x0, x1 = lon[jo, io], lon[ji, ii]
    f = np.clip((x0 - lon_lj) / (x0 - x1), 0, 1) if x0 != x1 else 0.5
    la = lat[jo, io] + f * (lat[ji, ii] - lat[jo, io])
    return la, np.interp(la, lat_f, h_f)


E = np.array([entry(r) for r in X.itertuples()])
X['y_km'] = km(E[:, 0])
X['z_m'] = X.cs_x * E[:, 1]
y_mid = km(lat_f).mean()
print('\nSTEP 3: pc_lj %.2f km long (north end = 0), faces j %d-%d, h %.0f-%.0f m'
      % (km(lat_f.min()) + 0.5 * dy, fj.min(), fj.max(), h_f.min(), h_f.max()))


# ============================================================ STEP 4 ===
def wq(v, w, q=0.5):
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, q)])


rows = []
for season in SEASONS:
    xs = X[X.season == season]
    nrel = (REL.season == season).sum()
    Vtot = xs.w.sum()
    for zn in GROUPS:
        x = xs[xs.zone == zn]
        Vz = VZ[(VZ.season == season) & (VZ.zone == zn)].V_zone.mean()
        Vb = x.w.sum() / nrel
        rows.append(dict(season=season, zone=zn, n=len(x), V_zone=Vz, V_lay=Vb,
                         efficiency=Vb / Vz if Vz > 0 else np.nan, share=x.w.sum() / Vtot,
                         y_med=wq(x.y_km.values, x.w.values) if len(x) else np.nan,
                         z_med=wq(x.z_m.values, x.w.values) if len(x) else np.nan,
                         north_frac=x.w[x.y_km < y_mid].sum() / x.w.sum() if len(x) else np.nan,
                         lag_med=wq(x.lag_h.values, x.w.values) if len(x) else np.nan))
T = pd.DataFrame(rows)
T.to_csv(out_dir / ('summary%s.csv' % SFX), index=False, float_format='%.4g')
show = T.copy()
show['V_zone'] = show.V_zone / 1e9; show['V_lay'] = show.V_lay / 1e6
print('\nSTEP 4: %s; V_zone km3, V_lay 1e6 m3 per release' % LNAME)
print(show.to_string(index=False, float_format=lambda v: '%.3g' % v))

# ============================================================ STEP 5 ===
# summary bars
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
yy = np.arange(len(GROUPS))
for ax, col, lab in [(axs[0], 'share', 'share of %s crossing volume' % LNAME),
                     (axs[1], 'efficiency', 'fraction of the zone\'s own volume that crosses (7 d)')]:
    for k, (season, off, hatch) in enumerate([('winter', -0.2, None), ('low DO', 0.2, '///')]):
        v = T[T.season == season].set_index('zone').reindex(GROUPS)[col].values
        ax.barh(yy + off, v, height=0.38, color=[GCOL[gn] for gn in GROUPS], hatch=hatch,
                edgecolor='w', label=season)
        for y_, v_ in zip(yy + off, v):
            ax.text(v_, y_, ' %.2f' % v_, va='center', fontsize=8)
    ax.set_xlabel(lab, fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
axs[0].set_yticks(yy); axs[0].set_yticklabels(GROUPS)
axs[0].invert_yaxis()
axs[0].legend(loc='lower right', fontsize=9)
fig.suptitle('%s: origin of %s inflow through Lovejoy (pc_lj), winter vs low-DO fortnight 2024'
             % (args.gtx, LNAME), fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / ('summary%s.png' % SFX), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)

# cross-sections: x = km from the north end (north at left, looking out of the cove)
o = np.argsort(km(lat_f))                    # faces ordered north -> south
hk = h_f[o]                                  # face depth in plotting order
yb = np.r_[km(lat_f)[o] - 0.5 * dy, km(lat_f)[o][-1] + 0.5 * dy]
zb = np.arange(-np.ceil(h_f.max() / args.dz) * args.dz, 0.01, args.dz)
fig, axs = plt.subplots(len(GROUPS), 2, figsize=(11, 2.1 * len(GROUPS)), sharex=True, sharey=True)
for r_, zn in enumerate(GROUPS):
    Hs = {}
    for season in SEASONS:
        x = X[(X.season == season) & (X.zone == zn)]
        nrel = (REL.season == season).sum()
        Hs[season] = np.histogram2d(x.y_km, x.z_m, bins=[yb, zb], weights=x.w)[0].T / nrel / 1e6
    vmax = max(max(H.max() for H in Hs.values()), 1e-6)
    for c_, season in enumerate(SEASONS):
        ax = axs[r_, c_]
        H = np.ma.masked_where(Hs[season] == 0, Hs[season])
        pcm = ax.pcolormesh(yb, zb, H, cmap='magma_r', vmin=0, vmax=vmax)
        ax.stairs(-hk, yb, baseline=zb[0] - 5, fill=True, color='0.75', zorder=3)
        ax.stairs(-hk * LFRAC, yb, baseline=None, color='0.4', lw=0.8, ls='--', zorder=4)
        t = T[(T.season == season) & (T.zone == zn)].iloc[0]
        ax.text(0.02, 0.94 if args.layer == 'bot' else 0.58, '%s  share %.2f  eff %.3f\n%.1f e6 m3/release' % (zn, t.share, t.efficiency, t.V_lay / 1e6),
                transform=ax.transAxes, fontsize=7.5, zorder=5, va='top',
                bbox=dict(fc='w', ec=GCOL[zn], alpha=0.9, boxstyle='round,pad=0.25'))
        if r_ == 0:
            ax.set_title(season, fontsize=11)
        if c_ == 1:
            cb = fig.colorbar(pcm, ax=axs[r_, :].tolist(), fraction=0.025, pad=0.01)
            cb.set_label('1e6 m3 per\nrelease per bin', fontsize=7)
            cb.ax.tick_params(labelsize=7)
        ax.set_ylim(zb[0], 0)
        ax.tick_params(labelsize=8)
for ax in axs[-1]:
    ax.set_xlabel('km from the north end of pc_lj  (N left, looking out of the cove)', fontsize=8)
for ax in axs[:, 0]:
    ax.set_ylabel('z [m]', fontsize=8)
fig.suptitle('Where %s inflow crosses pc_lj, by origin zone (dashed = %s of the depth)'
             % (LNAME, '2/3' if args.layer == 'bot' else '1/3'), fontsize=11)
fig.savefig(out_dir / ('entry_xs%s.png' % SFX), dpi=200, transparent=True, bbox_inches='tight')
plt.close(fig)
print('\nSTEP 5: saved summary%s.png, entry_xs%s.png ->' % (SFX, SFX), out_dir)
