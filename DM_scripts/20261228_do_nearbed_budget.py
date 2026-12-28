"""
Penn Cove NEAR-BED DO budget: is the water on the bed exchanged more slowly, and
does it sit on a bigger sink per m3, than the deep water just above it?

Eulerian partner to 20261228_pc_nearbed_residence.py (particles). Same two deep
layers as there, per cove segment (pc_lp_m outer, pc_cp_p mid, pc_cp_m inner):
  NB  near-bed     z < -Z and height above bed <= H   (fixed in space)
  UD  upper deep   z < -Z and height above bed >  H
      NB top  z_nb = min(-h + H, -Z) in each column; UD = (below -Z) - NB.
      Columns with h <= Z have neither. Default Z 10 m, H 3 m.
  AB  everything above -Z (only for the DO of the water above UD)

1. CONTENT, hourly, from the pc_cove_o2 box (ocean_his, snapshots on the hour):
   each s-cell counts the fraction of its thickness below a level zc,
       below(zc)_k = clip((zc - z_w[k]) / Hz_k, 0, 1),
   so V and O2 per layer are exact for the fixed levels. Storage = forward
   difference (M[t+1] - M[t]) / 3600, stamped at hh:30 like the avg-file fluxes.
2. LATERAL, hourly avg, from tef2 extractions_avg (pc_cp, pc_lj, pc_lp): the same
   fractions at each face cell from its h and DZ. Subtidal Eulerian split per face
   cell as in 20261228_do_bottom_chain.py: Godin q*f and q*f*O2 per cell, split by
   the sign of filtered q, signs from seg_info_dict sns_list (+ = into the segment).
3. ACROSS THE LAYER TOPS (per segment, from the volume budget):
       W_nb = dV_nb/dt - Q_lat,nb            (+ = down into NB, through z_nb)
       W_Z  = dV_belowZ/dt - Q_lat,belowZ    (+ = down across -Z, into UD)
   UD loses W_nb through its bottom. Adv = W x DO at the interface, where DO at
   the interface is interpolated linearly in z in each column (box O2) and
   area-averaged over the segment.
   K-flux (DIRECT, pc_cove_mix box): AKs x dO/dz at the interface level, AKs
   interpolated between its w levels, dO/dz between the two rho points around
   the level, times the column area; + = down. A check on the residual.
4. BIOLOGY, daily, from the per-cell rate file (20261224_do_rate_maps.py):
   SOD     all to NB (bottom cell is inside NB wherever h > Z).
   Photo (P_new + P_reg) and Cons (Nit + Rem): the file holds totals below Z for
           Z = 0, 5, 10, 15, 20, 30, 50 per cell. The NB part is the below-Z total
           at depth max(Z, h - H), linear in depth between the stored cuts (rate
           uniform per m3 inside each band, zero below h). UD = below-Z - NB.
5. Mix = storage - (In + Out + Adv + Photo + Cons + SOD), i.e. mixing through the
   layer's top (and bottom for UD) + estimate and closure errors.
6. EXCHANGE TIME per layer
       tau_adv = V / (gross subtidal lateral inflow + downward W into the layer)
       tau_tot = V / (that + Q_mix),  Q_mix = Mix / (DO of the layer above - DO of
                 the layer)  [mixing as an equivalent exchange flow; above NB = UD,
                 above UD = AB]
   Sinks per m3: SOD/V, Cons/V, Photo/V. DO_in = flux-weighted DO of the lateral
   + downward inflow.

All terms Godin filtered and sampled daily at 12:30 (the bulk_avg clock); the
per-cell biology is a calendar-day mean. Window = -w0 to -w1 of both 2024 and 2025,
mg/L per day (mmol m-3 x 0.032).

Hourly box sums are cached in the output folder (nearbed_hourly_Z<Z>_H<H>.npz),
~10 min the first time.

Output: LO_output/DM_outs/20261228_do_nearbed_budget/nearbed_budget_Z<Z>_H<H>.png, .csv

run 20261228_do_nearbed_budget.py
run 20261228_do_nearbed_budget.py -Z 15 -H 3
"""
import argparse
import pickle
from time import time as Time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from lo_tools import Lfun, zfun

parser = argparse.ArgumentParser()
parser.add_argument('-Z', type=float, default=10.0)
parser.add_argument('-H', type=float, default=3.0)
parser.add_argument('-w0', type=str, default='07-15')
parser.add_argument('-w1', type=str, default='09-15')
parser.add_argument('-clobber', default=False, type=Lfun.boolean_string)
args = parser.parse_args()
Z, H = args.Z, args.H

GTAGEX = 'wb1_t0_xn11abbur00'
DSTR = '2024.01.01_2025.12.31'
SEGS = ['pc_lp_m', 'pc_cp_p', 'pc_cp_m']                  # mouth -> head
SLAB = {'pc_lp_m': 'Outer cove', 'pc_cp_p': 'Mid cove', 'pc_cp_m': 'Inner cove'}
LAYS = ['NB', 'UD']
LLAB = {'NB': 'near-bed (<= %g m above bed)' % H, 'UD': 'upper deep (%g m to %g m above bed)' % (Z, H)}
LCOL = {'NB': '#c92a2a', 'UD': '#1971c2'}
MGL = 32 / 1000
J0, I0 = 209, 37                                          # pc_cove box origin in the wb1 grid

Ldir = Lfun.Lstart(gridname='wb1')
box_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'box'
ex_dir = Ldir['LOo'] / 'extract' / GTAGEX / 'tef2' / ('extractions_avg_' + DSTR)
rate_fn = (Ldir['LOo'] / 'DM_outs' / '20261224_do_rate_maps' / GTAGEX
           / ('do_rate_maps_cove-spu_%s.nc' % DSTR))
out_dir = Ldir['LOo'] / 'DM_outs' / '20261228_do_nearbed_budget'
out_dir.mkdir(parents=True, exist_ok=True)
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))


def below(zc, zw):
    """fraction of each s-cell below level zc; zw (..., s_w, ...) on axis -3, zc broadcast"""
    hz = np.diff(zw, axis=-3)
    return np.clip((zc - zw[..., :-1, :, :]) / hz, 0, 1)


def at_level(zc, z, a):
    """a (t, s, y, x) on levels z, linearly interpolated to zc (y, x); returns
    (value, index of the level just above zc) -- zc inside the profile"""
    k = (z < zc[None, None]).sum(axis=1)                  # first level above zc
    k = np.clip(k, 1, z.shape[1] - 1)[:, None]
    za, zb = np.take_along_axis(z, k, 1)[:, 0], np.take_along_axis(z, k - 1, 1)[:, 0]
    aa, ab = np.take_along_axis(a, k, 1)[:, 0], np.take_along_axis(a, k - 1, 1)[:, 0]
    w = (zc[None] - zb) / (za - zb)
    return ab + w * (aa - ab), k


# ------------------------------------------------------------------ 1 + 3: hourly box sums
cache = out_dir / ('nearbed_hourly_Z%g_H%g.npz' % (Z, H))
bo = xr.open_dataset(box_dir / ('pc_cove_o2_%s.nc' % DSTR))
bm = xr.open_dataset(box_dir / ('pc_cove_mix_%s.nc' % DSTR))
h = bo.h.values
A = 1 / (bo.pm.values * bo.pn.values)
SM = {}
for sg in SEGS:
    m = np.zeros(h.shape, bool)
    for j, i in sid[sg]['ji_list']:
        m[j - J0, i - I0] = True
    SM[sg] = m & (h > Z)                                   # deep columns only
z_nb = np.minimum(-h + H, -Z)
z_Z = np.full(h.shape, -Z)
if cache.is_file() and not args.clobber:
    C = dict(np.load(cache))
    print('hourly sums from', cache.name)
else:
    tt = Time()
    NT = bo.sizes['ocean_time']
    keys = ['V', 'O2']
    C = {'%s_%s_%s' % (k, L, sg): np.zeros(NT) for k in keys for L in ['NB', 'BZ', 'AB'] for sg in SEGS}
    C.update({'%s_%s_%s' % (k, I, sg): np.zeros(NT) for k in ['DOi', 'Kf'] for I in ['nb', 'Z'] for sg in SEGS})
    CH = 720
    for t0 in range(0, NT, CH):
        sl = slice(t0, min(t0 + CH, NT))
        zw = bo.z_w[sl].values.astype(float)
        zr = bo.z_rho[sl].values.astype(float)
        ox = bo.oxygen[sl].values.astype(float)
        aks = bm.AKs[sl].values.astype(float)
        dz = np.diff(zw, axis=1)
        f_nb, f_bz = below(z_nb, zw), below(z_Z, zw)
        F = {'NB': f_nb, 'BZ': f_bz, 'AB': 1 - f_bz}
        IF = {}
        for I, zc in [('nb', z_nb), ('Z', z_Z)]:
            Oi, k = at_level(zc, zr, ox)
            Ki, _ = at_level(zc, zw, aks)
            dOdz = ((np.take_along_axis(ox, k, 1) - np.take_along_axis(ox, k - 1, 1))
                    / (np.take_along_axis(zr, k, 1) - np.take_along_axis(zr, k - 1, 1)))[:, 0]
            IF[I] = (Oi, Ki * dOdz)                       # mmol m-3, mmol m-2 s-1 (+ = down)
        for sg in SEGS:
            m = SM[sg]
            for L, f in F.items():
                vol = (f * dz)[:, :, m] * A[m]
                C['V_%s_%s' % (L, sg)][sl] = vol.sum(axis=(1, 2))
                C['O2_%s_%s' % (L, sg)][sl] = (vol * ox[:, :, m]).sum(axis=(1, 2))
            for I in ['nb', 'Z']:
                C['DOi_%s_%s' % (I, sg)][sl] = (IF[I][0][:, m] * A[m]).sum(axis=1) / A[m].sum()
                C['Kf_%s_%s' % (I, sg)][sl] = (IF[I][1][:, m] * A[m]).sum(axis=1)
        print('  box hours %d-%d of %d (%.0f s)' % (sl.start, sl.stop, NT, Time() - tt))
    C['t'] = bo.ocean_time.values.astype('datetime64[s]').astype(float)
    np.savez(cache, **C)
bo.close(); bm.close()
th_box = pd.to_datetime(C['t'], unit='s')

# ------------------------------------------------------------------ 2: lateral per section and layer
ex_t = None
LAT = {}


def lat_layers(sect):
    """hourly-avg -> Godin, daily 12:30 split per layer, in the section's + q direction"""
    global ex_t
    if sect in LAT:
        return LAT[sect]
    ex = xr.open_dataset(ex_dir / (sect + '.nc'))
    th = pd.to_datetime(ex.time.values)
    q = ex.q.values.astype(float)
    ox = ex.oxygen.values.astype(float)
    DZ = ex.DZ.values.astype(float)
    hp = ex.h.values
    ex.close()
    zw = -hp[None, None, :] + np.concatenate([np.zeros((len(th), 1, DZ.shape[2])),
                                              np.cumsum(DZ, axis=1)], axis=1)
    fr = lambda zc: np.clip((zc - zw[:, :-1, :]) / DZ, 0, 1)
    f_nb = fr(np.minimum(-hp + H, -Z)[None, None, :])
    f_bz = fr(-Z)
    pos = np.nonzero((th.hour == 12) & (th.minute == 30))[0]
    ex_t = th
    out = {}
    for L, f in [('NB', f_nb), ('BZ', f_bz)]:
        qf = np.nan_to_num(q * f)
        Q = zfun.lowpass(qf, f='godin')[pos]
        Fx = zfun.lowpass(qf * np.nan_to_num(ox), f='godin')[pos]
        out[L] = pd.DataFrame({'Fp': np.where(Q > 0, Fx, 0).sum(axis=(1, 2)),
                               'Fm': np.where(Q < 0, Fx, 0).sum(axis=(1, 2)),
                               'Qp': np.where(Q > 0, Q, 0).sum(axis=(1, 2)),
                               'Qm': np.where(Q < 0, Q, 0).sum(axis=(1, 2))}, index=th[pos])
    LAT[sect] = out
    print('  section %s read' % sect)
    return out


def inward(sect, side, L):
    t = lat_layers(sect)[L]
    if side == 'p':
        return pd.DataFrame({'In': t.Fp, 'Out': t.Fm, 'Qin': t.Qp, 'Qout': t.Qm})
    return pd.DataFrame({'In': -t.Fm, 'Out': -t.Fp, 'Qin': -t.Qm, 'Qout': -t.Qp})


# ------------------------------------------------------------------ 4: biology per segment and layer
R = xr.open_dataset(rate_fn)
ZL = R.Z.values
rj, ri, rarea, rh = R.j.values, R.i.values, R.area.values, R.h.values
BIO = {}
for sg in SEGS:
    cells = [n for n in range(R.sizes['cell'])
             if 0 <= rj[n] - J0 < h.shape[0] and 0 <= ri[n] - I0 < h.shape[1]
             and SM[sg][rj[n] - J0, ri[n] - I0]]
    cells = np.array(cells)
    kz = np.nonzero(ZL >= Z)[0]
    ph = (R.P_new + R.P_reg).values[:, :, cells]          # (day, Z, cell) mmol m-2 d-1
    co = (R.Nit + R.Rem).values[:, :, cells]
    sod = R.SOD.values[:, cells]
    ar, hh = rarea[cells], rh[cells]
    dnb = np.maximum(Z, hh - H)                           # depth of the NB top in each column

    def nb_part(T):
        """below-Z totals T(day, Z, cell) -> total below depth dnb, linear in depth"""
        out = np.zeros((T.shape[0], len(cells)))
        for c in range(len(cells)):
            zz = ZL[kz][ZL[kz] < hh[c]]
            xs = np.r_[zz, hh[c]]
            for d in range(T.shape[0]):
                out[d, c] = np.interp(dnb[c], xs, np.r_[T[d, kz[:len(zz)], c], 0.0])
        return out
    kZ = int(np.nonzero(ZL == Z)[0][0])
    s = 1 / 86400                                         # per day -> per s
    BIO[sg] = pd.DataFrame({
        'Photo_NB': (nb_part(ph) * ar).sum(1) * s, 'Cons_NB': (nb_part(co) * ar).sum(1) * s,
        'Photo_BZ': (ph[:, kZ] * ar).sum(1) * s, 'Cons_BZ': (co[:, kZ] * ar).sum(1) * s,
        'SOD': (sod * ar).sum(1) * s}, index=pd.to_datetime(R.day.values) + pd.Timedelta('12h30min'))
    print('%s: %d deep columns in the rate file (box %d)' % (sg, len(cells), SM[sg].sum()))
R.close()

# ------------------------------------------------------------------ 5: daily budgets per layer
lp = lambda x: zfun.lowpass(np.asarray(x, float), f='godin')
th_mid = th_box[:-1] + pd.Timedelta('30min')
D = {}
for sg in SEGS:
    g = lambda k: C[k + '_' + sg]
    lat = {L: sum(inward(sn[:-2], sn[-1], L) for sn in sid[sg]['sns_list']) for L in ['NB', 'BZ']}
    tday = lat['NB'].index
    ix = th_mid.get_indexer(tday)
    assert (ix >= 0).all()
    hour = {}
    for L in ['NB', 'BZ', 'AB']:
        V, O = g('V_' + L), g('O2_' + L)
        hour['V_' + L] = lp(0.5 * (V[1:] + V[:-1]))[ix]
        hour['O2_' + L] = lp(0.5 * (O[1:] + O[:-1]))[ix]
        hour['dV_' + L] = lp(np.diff(V) / 3600)[ix]
        hour['dO_' + L] = lp(np.diff(O) / 3600)[ix]
    for I in ['nb', 'Z']:
        hour['DOi_' + I] = lp(0.5 * (g('DOi_' + I)[1:] + g('DOi_' + I)[:-1]))[ix]
        hour['Kf_' + I] = lp(0.5 * (g('Kf_' + I)[1:] + g('Kf_' + I)[:-1]))[ix]
    hd = pd.DataFrame(hour, index=tday)
    b = BIO[sg].reindex(tday)
    W_nb = hd.dV_NB - (lat['NB'].Qin + lat['NB'].Qout)
    W_Z = hd.dV_BZ - (lat['BZ'].Qin + lat['BZ'].Qout)
    nb = pd.DataFrame({'storage': hd.dO_NB, 'In': lat['NB'].In, 'Out': lat['NB'].Out,
                       'Adv': W_nb * hd.DOi_nb, 'Photo': b.Photo_NB, 'Cons': b.Cons_NB,
                       'SOD': b.SOD, 'K': hd.Kf_nb, 'V': hd.V_NB, 'O2': hd.O2_NB,
                       'W_top': W_nb, 'W_bot': 0.0, 'DOtop': hd.DOi_nb, 'DObot': np.nan,
                       'Qin': lat['NB'].Qin, 'Qout': lat['NB'].Qout,
                       'DOabove': (hd.O2_BZ - hd.O2_NB) / (hd.V_BZ - hd.V_NB)})
    ud = pd.DataFrame({'storage': hd.dO_BZ - hd.dO_NB, 'In': lat['BZ'].In - lat['NB'].In,
                       'Out': lat['BZ'].Out - lat['NB'].Out,
                       'Adv': W_Z * hd.DOi_Z - W_nb * hd.DOi_nb,
                       'Photo': b.Photo_BZ - b.Photo_NB, 'Cons': b.Cons_BZ - b.Cons_NB, 'SOD': 0.0,
                       'K': hd.Kf_Z - hd.Kf_nb, 'V': hd.V_BZ - hd.V_NB, 'O2': hd.O2_BZ - hd.O2_NB,
                       'W_top': W_Z, 'W_bot': W_nb, 'DOtop': hd.DOi_Z, 'DObot': hd.DOi_nb,
                       'Qin': lat['BZ'].Qin - lat['NB'].Qin, 'Qout': lat['BZ'].Qout - lat['NB'].Qout,
                       'DOabove': hd.O2_AB / hd.V_AB})
    for L, d in [('NB', nb), ('UD', ud)]:
        d = d.dropna(subset=['storage', 'In', 'Photo']).copy()
        d['Mix'] = d.storage - d[['In', 'Out', 'Adv', 'Photo', 'Cons', 'SOD']].sum(axis=1)
        d['DO'] = d.O2 / d.V
        D[(sg, L)] = d
    print('%s: V NB %.4f, UD %.4f km3; W_nb %+.1f, W_Z %+.1f m3/s (2024-25 mean)'
          % (sg, nb.V.mean() / 1e9, ud.V.mean() / 1e9, W_nb.mean(), W_Z.mean()))

# ------------------------------------------------------------------ 6: window means, exchange times
md = lambda ixx: ixx.strftime('%m-%d')
TERMS = ['storage', 'In', 'Out', 'Adv', 'Mix', 'K', 'Photo', 'Cons', 'SOD']
rows, ex = [], []
for (sg, L), d in D.items():
    w = d[(md(d.index) >= args.w0) & (md(d.index) <= args.w1)]
    x = w[TERMS].mul(86400 * MGL / w.V, axis=0)
    for c in TERMS:
        rows.append({'seg': sg, 'layer': L, 'term': c, 'mean': x[c].mean(), 'std': x[c].std()})
    Wd_top = w.W_top.clip(lower=0)                         # down into the layer from above
    Wu_bot = (-w.W_bot).clip(lower=0)                      # up into the layer from below (UD)
    Qa = w.Qin + Wd_top + Wu_bot
    Fa = w.In + Wd_top * w.DOtop + (Wu_bot * w.DObot).fillna(0)
    dDO = (w.DOabove - w.DO)
    Qmix = (w.Mix / dDO).clip(lower=0)
    ex.append({'seg': sg, 'layer': L, 'V_km3': w.V.mean() / 1e9,
               'Q_lat_in': w.Qin.mean(), 'Q_vert_in': (Wd_top + Wu_bot).mean(), 'Q_mix': Qmix.mean(),
               'tau_adv_d': (w.V / Qa).mean() / 86400, 'tau_tot_d': (w.V / (Qa + Qmix)).mean() / 86400,
               'DO': (w.DO * MGL).mean(), 'DO_in': Fa.sum() / Qa.sum() * MGL,
               'DO_above': (w.DOabove * MGL).mean(),
               'SOD_per_m3': x.SOD.mean(), 'Cons_per_m3': x.Cons.mean(), 'Photo_per_m3': x.Photo.mean(),
               'Mix_resid': x.Mix.mean(), 'K_direct': x.K.mean()})
T = pd.DataFrame(rows)
E = pd.DataFrame(ex).set_index(['seg', 'layer'])
T.to_csv(out_dir / ('nearbed_budget_Z%g_H%g_terms.csv' % (Z, H)), index=False)
E.to_csv(out_dir / ('nearbed_budget_Z%g_H%g.csv' % (Z, H)))
print('\nwindow %s to %s, below %g m, near-bed <= %g m above bed; mg/L per day' % (args.w0, args.w1, Z, H))
print(T.pivot_table(index='term', columns=['seg', 'layer'], values='mean').reindex(TERMS)[SEGS]
      .to_string(float_format=lambda v: '%7.3f' % v))
print()
print(E.loc[SEGS].to_string(float_format=lambda v: '%8.3f' % v))

# ------------------------------------------------------------------ figure
BT = ['storage', 'In', 'Out', 'Adv', 'Mix', 'Photo', 'Cons', 'SOD']
BLAB = {'storage': 'dDO/dt', 'In': 'In', 'Out': 'Out', 'Adv': 'Adv', 'Mix': 'Mix+err',
        'Photo': 'Photo', 'Cons': 'Cons', 'SOD': 'SOD'}
fig = plt.figure(figsize=(9, 6.5))
G = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.38)
gs = G[0].subgridspec(1, 3, wspace=0.12)
gb = G[1].subgridspec(1, 3, wspace=0.38)
L = iter('abcdefghi')
ax0 = None
for col, sg in enumerate(SEGS):
    ax = fig.add_subplot(gs[0, col], sharey=ax0)
    ax0 = ax0 or ax
    xx = np.arange(len(BT))
    for n, Ly in enumerate(LAYS):
        t = T[(T.seg == sg) & (T.layer == Ly)].set_index('term').reindex(BT)
        ax.bar(xx + (n - 0.5) * 0.38, t['mean'], 0.38, yerr=t['std'], color=LCOL[Ly],
               error_kw=dict(lw=0.5, capsize=0), label=LLAB[Ly])
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels([BLAB[c] for c in BT], rotation=60, fontsize=8)
    ax.grid(axis='y', color='lightgray', lw=0.5)
    ax.text(0.03, 0.97, '(%s) %s' % (next(L), SLAB[sg]), transform=ax.transAxes, va='top', fontsize=9)
    if col:
        plt.setp(ax.get_yticklabels(), visible=False)
    else:
        ax.set_ylabel('mg L$^{-1}$ d$^{-1}$')
# bottom row: exchange time, sink per m3, DO
PAN = [('exchange time [d]', [('tau_adv_d', 'advective', None), ('tau_tot_d', '+ mixing', '//')]),
       ('sink [mg L$^{-1}$ d$^{-1}$]', [('SOD_per_m3', 'SOD', None), ('Cons_per_m3', 'Cons', '//')]),
       ('DO [mg L$^{-1}$]', [('DO', 'layer', None), ('DO_in', 'inflow', '//')])]
for col, (yl, items) in enumerate(PAN):
    ax = fig.add_subplot(gb[0, col])
    xx = np.arange(len(SEGS))
    wbar = 0.8 / (2 * len(items))
    for n, Ly in enumerate(LAYS):
        for m_, (c, lab, hat) in enumerate(items):
            v = E.loc[[(sg, Ly) for sg in SEGS], c].values
            if c.endswith('per_m3'):
                v = -v
            off = (n * len(items) + m_ - (2 * len(items) - 1) / 2) * wbar
            ax.bar(xx + off, v, wbar, color=LCOL[Ly], hatch=hat, edgecolor='w', lw=0,
                   label=lab if n == 0 else None)
    ax.set_xticks(xx); ax.set_xticklabels([SLAB[s].split()[0] for s in SEGS], fontsize=8)
    ax.set_ylabel(yl, fontsize=8)
    ax.grid(axis='y', color='lightgray', lw=0.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(fontsize=7, frameon=False, loc='upper left', handlelength=1.2, ncol=2)
    ax.text(0.97, 0.97, '(%s)' % next(L), transform=ax.transAxes, ha='right', va='top', fontsize=9)
h_, l_ = ax0.get_legend_handles_labels()
fig.legend(h_, l_, loc='upper center', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.95))
fig.suptitle('Penn Cove deep water below %g m, %s to %s (2024 + 2025)' % (Z, args.w0, args.w1), fontsize=10)
fig.savefig(out_dir / ('nearbed_budget_Z%g_H%g.png' % (Z, H)), dpi=300, bbox_inches='tight', transparent=True)
plt.close(fig)
