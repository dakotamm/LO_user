"""
Penn Cove DO budget of the layer BELOW A DENSITY SURFACE (item 1 of the supply-split review).
Below a fixed depth, wind-driven up/down movement of the oxycline counts as vertical advection.
Below a density surface that movement only changes the layer volume, so it cannot change the
layer-mean DO; what changes DO_b is lateral exchange, biology and real transfer across the surface.

BUDGET per density class sigma_c (fixed in time), hourly, mmol/s:
    M = O2 content, V = volume of the bottom-attached water with sigma0 >= sigma_c
    V dDO_b/dt = dM/dt - DO_b dV/dt                                    'storage'
               = lat' + bio + Air + X'
    lat'  = sum_faces q f (DO_face - DO_b)       external section(s), f = fraction of the face cell
            (in / out by the sign of q f)        in the class (same column rule as the extraction)
    bio   = P_new + P_reg + Nit + Rem + SOD;  Air only where the layer outcrops (normally 0)
    X'    = storage - lat' - bio - Air           everything crossing the density surface, relative to DO_b
          = xadv' + xmix + verr
    E     = dV/dt - Q_lat                        volume crossing the surface INTO the layer [m3/s]
                                                 (water made dense enough by mixing, or the reverse)
    xadv' = E (DO_c - DO_b)                      DO_c = area-mean O2 on the surface (his, to hh:30)
    xmix  = sum a AKs dO2/dz on the surface      (his, to hh:30)
    verr  = X' - xadv' - xmix                    uneven E over the surface, his vs avg, closure
  Rivers are fresh and enter at the surface, so they are not in any class layer.
  Heave (the surface moving up and down without water crossing it) is dV/dt = Q_lat + E with E = 0:
  it changes M but not DO_b.

  Every hourly term is Godin filtered per class and sampled daily at 12:30 (as the fixed-Z budget).

WHICH SURFACE (chosen daily, then each term is read off at that class, linear in sigma; each class
budget is exact at fixed sigma, so moving between classes from day to day adds no term):
    'oxycline'  the class whose volume equals the volume below the day's oxycline depth (z_50 from
                20261228_pc_clines seg_daily.csv; inner = pc_cp_m, cove = mean of its three segments)
    'iso10'     the class whose volume equals the volume below 10 m: same mean volume as the
                fixed 10 m layer, but its top moves with the density field
  Per volume [mmol m-3 d-1] = term * 86400 / V(sigma*).

INPUTS (Mac)
  20261231_pc_do_sigma_layers/<gtx>/sigma_2024.01.01_2024.12.31.nc   (apogee, this thread)
  extract/<gtx>/tef2/extractions_avg_2024.01.01_2025.12.31/<sect>.nc (q, oxygen, salt, temp, DZ, h)
  20261228_do_zbudget_segments_terms/<gtx>/segterms_*.nc             (V below fixed Z, for the targets)
  20261228_pc_clines/<gtx>_2024.01.01_2025.12.31/seg_daily.csv       (oxycline depth per segment)
  20261230_pc_do_supply_split/supply_split_daily_Z10.csv             (fixed 10 m, for comparison)

OUTPUT  LO_output/DM_outs/20261231_pc_do_sigma_split/
    sigma_split_daily.csv            region x layer, all terms per volume + sigma*, surface depth, E
    sigma_split_<region>_2024.png    time series, surface depth, variance shares vs fixed 10 m
Then:  python 20261231_pc_do_supply_wind_regress.py -src sigma

python 20261231_pc_do_sigma_split.py
"""
import argparse
import pickle

import gsw
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-year', type=int, default=2024)
p.add_argument('-sfn', default='', help='sigma file override (testing)')
args = p.parse_args()
YR = str(args.year)

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261231_pc_do_sigma_split'
Lfun.make_dir(out_dir)
DSTR = '2024.01.01_2025.12.31'
ex_dir = Ldir['LOo'] / 'extract' / args.gtx / 'tef2' / ('extractions_avg_' + DSTR)
REG = {'inner': ['pc_cp_m'], 'cove': ['pc_cp_m', 'pc_cp_p', 'pc_lp_m']}
RLAB = {'cove': 'Penn Cove (west of pc_lp)', 'inner': 'inner cove (west of pc_cp)'}
MGL = 32 / 1000
S2D = 86400
DT = 3600.0
LON0, LAT0 = -122.65, 48.22                 # SA from SP: lon/lat dependence is negligible here


def lp(x):
    return zfun.lowpass(np.asarray(x, dtype=float), f='godin')


# ------------------------------------------------------------------ class file
sfn = args.sfn or str(D / '20261231_pc_do_sigma_layers' / args.gtx / ('sigma_%s.01.01_%s.12.31.nc' % (YR, YR)))
SG = xr.open_dataset(sfn)
SIG = SG.sig.values
NC = len(SIG)
th = pd.to_datetime(SG.time_avg.values)
thh = pd.to_datetime(SG.time_his.values)
assert (np.diff(th) == np.timedelta64(1, 'h')).all() and th[0].minute == 30, 'avg clock'
pos = np.nonzero((th.hour == 12) & (th.minute == 30))[0]
tday = th[pos].normalize()
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))


def to_avg_clock(x):
    """his (hh:00) -> avg (hh:30), linear in time, per class column."""
    ts, ta = thh.view('int64') / 1e9, th.view('int64') / 1e9
    return np.stack([np.interp(ta, ts, x[:, c]) for c in range(x.shape[1])], axis=1)


def section_class_flux(sn):
    """Hourly Q_in, Q_out, F_in, F_out (nt, NC) below each class through section sn (+ into region)."""
    ex = xr.open_dataset(ex_dir / (sn[:-2] + '.nc')).sel(time=slice(th[0], th[-1]))
    assert (pd.to_datetime(ex.time.values) == th).all(), sn + ': extraction and class-file clocks differ'
    sgn = 1.0 if sn[-1] == 'p' else -1.0
    h = ex.h.values
    out = {k: np.zeros((len(th), NC)) for k in ['Qin', 'Qout', 'Fin', 'Fout']}
    for i0 in range(0, len(th), 500):
        sl = slice(i0, min(i0 + 500, len(th)))
        q = sgn * ex.q[sl].values.astype(float)                     # (nt, N, np)
        ox = ex.oxygen[sl].values.astype(float)
        DZ = ex.DZ[sl].values.astype(float)
        nt, N, npt = q.shape
        zw = -h[None, None, :] + np.concatenate([np.zeros((nt, 1, npt)), np.cumsum(DZ, axis=1)], axis=1)
        zr = 0.5 * (zw[:, 1:] + zw[:, :-1])
        SA = gsw.SA_from_SP(np.maximum(ex.salt[sl].values, 0), -zr, LON0, LAT0)
        sg = gsw.sigma0(SA, gsw.CT_from_pt(SA, ex.temp[sl].values))
        for c, s in enumerate(SIG):
            dense = sg >= s                                          # (nt, N, np)
            allden = dense.all(axis=1)
            kk = np.where(allden, N, np.argmin(dense, axis=1))      # first lighter point from the bottom
            k1 = np.clip(kk, 1, N - 1)
            g = lambda X, k: np.take_along_axis(X, k[:, None, :], axis=1)[:, 0, :]
            s_lo, s_hi, z_lo, z_hi = g(sg, k1 - 1), g(sg, k1), g(zr, k1 - 1), g(zr, k1)
            fr = np.clip((s - s_lo) / np.where(s_hi != s_lo, s_hi - s_lo, -1e-12), 0, 1)
            zc = np.where(allden, zw[:, -1, :], np.where(kk > 0, z_lo + fr * (z_hi - z_lo), -h[None, :]))
            qf = q * np.clip((zc[:, None, :] - zw[:, :-1, :]) / DZ, 0, 1)
            qi, qo = np.where(qf > 0, qf, 0.0), np.where(qf < 0, qf, 0.0)
            out['Qin'][sl, c] = np.nansum(qi, axis=(1, 2))
            out['Qout'][sl, c] = np.nansum(qo, axis=(1, 2))
            out['Fin'][sl, c] = np.nansum(qi * ox, axis=(1, 2))
            out['Fout'][sl, c] = np.nansum(qo * ox, axis=(1, 2))
    ex.close()
    return out


# ------------------------------------------------------------------ targets: volume below the oxycline / 10 m
st = xr.open_dataset(D / '20261228_do_zbudget_segments_terms' / args.gtx / ('segterms_' + DSTR + '.nc'))
st = st.sel(time=slice(th[0], th[-1]))
assert (pd.to_datetime(st.time.values) == th).all(), 'segterms clock'
ZST = st.Z.values
OX = pd.read_csv(D / '20261228_pc_clines' / (args.gtx + '_' + DSTR) / 'seg_daily.csv', index_col=0, parse_dates=True)
OX.index = OX.index.normalize()
OXR = {'inner': OX['pc_cp_m_DO'], 'cove': OX[['pc_cp_m_DO', 'pc_cp_p_DO', 'pc_lp_m_DO']].mean(axis=1)}

ZF = pd.read_csv(D / '20261230_pc_do_supply_split' / 'supply_split_daily_Z10.csv', index_col=0, parse_dates=True)

TV = ['storage', 'lat_p', 'lat_in_p', 'lat_out_p', 'bio', 'air', 'xvert_p', 'xadv_p', 'xmix', 'verr',
      'E', 'dVdt', 'Qlat']
ALL = []
for reg, sl in REG.items():
    # ---- hourly per class
    seg = lambda vn: SG[vn].sel(seg=sl).sum('seg').values.astype(float)          # (nt, NC)
    V, M = seg('V'), seg('O2')
    ok = V > 1e3                                                                 # class present
    DOb = np.where(ok, M / np.where(ok, V, 1), 0.0)
    bio = seg('P_new') + seg('P_reg') + seg('Nit') + seg('Rem') + seg('SOD')
    air = seg('Air')
    dVdt, dMdt = np.gradient(V, DT, axis=0), np.gradient(M, DT, axis=0)
    Qin = np.zeros_like(V); Qout = np.zeros_like(V); Fin = np.zeros_like(V); Fout = np.zeros_like(V)
    sns = [sn for s in sl for sn in sid[s]['sns_list']]
    names = [sn[:-2] for sn in sns]
    for sn in [sn for sn in sns if names.count(sn[:-2]) == 1]:
        print('%s: external section %s' % (reg, sn))
        fx = section_class_flux(sn)
        Qin += fx['Qin']; Qout += fx['Qout']; Fin += fx['Fin']; Fout += fx['Fout']
    A, Da, Oa = [to_avg_clock(seg(k)) for k in ['A', 'Da', 'Oa']]
    Za = to_avg_clock(seg('Za'))
    hasA = A > 1.0
    DOc = np.where(hasA, Oa / np.where(hasA, A, 1), 0.0)
    E = dVdt - (Qin + Qout)
    hr = {'storage': dMdt - DOb * dVdt,
          'lat_in_p': Fin - Qin * DOb, 'lat_out_p': Fout - Qout * DOb,
          'bio': bio, 'air': air, 'E': E, 'dVdt': dVdt, 'Qlat': Qin + Qout,
          'xadv_p': E * np.where(hasA, DOc - DOb, 0.0), 'xmix': Da,
          'V': V, 'DOb': DOb, 'A': A, 'Za': Za}
    hr['lat_p'] = hr['lat_in_p'] + hr['lat_out_p']
    hr['xvert_p'] = hr['storage'] - hr['lat_p'] - hr['bio'] - hr['air']
    hr['verr'] = hr['xvert_p'] - hr['xadv_p'] - hr['xmix']
    dl = {k: lp(v)[pos] for k, v in hr.items()}                                  # daily (nday, NC)

    # ---- daily targets
    Vz = lp(st.V.sel(seg=sl).sum('seg').values)[pos]                             # (nday, nZ)
    ox = OXR[reg].reindex(tday).interpolate(limit_direction='both').values
    targets = {'oxycline': np.array([np.interp(o, ZST, Vz[i]) for i, o in enumerate(ox)]),
               'iso10': Vz[:, list(ZST).index(10.0)]}
    for lay, Vt in targets.items():
        rows = []
        for i in range(len(tday)):
            v = dl['V'][i]
            if not np.isfinite(v).all() or not np.isfinite(Vt[i]):
                rows.append({}); continue
            use = v > 1e3
            vv, ss = v[use][::-1], SIG[use][::-1]                              # increasing volume
            vv = np.maximum.accumulate(vv)
            if Vt[i] > vv[-1] or Vt[i] < vv[0]:
                rows.append({}); continue
            s_star = np.interp(Vt[i], vv, ss)
            at = lambda x: np.interp(s_star, SIG, x)
            r = {k: at(dl[k][i]) for k in TV}
            r['sig_star'] = s_star
            r['V'] = Vt[i]
            r['z_surf'] = -at(dl['Za'][i]) / max(at(dl['A'][i]), 1.0)
            r['DOb'] = at(dl['DOb'][i]) * MGL
            r['z_oxy'] = ox[i]
            rows.append(r)
        X = pd.DataFrame(rows, index=tday)
        for k in ['storage', 'lat_p', 'lat_in_p', 'lat_out_p', 'bio', 'air', 'xvert_p', 'xadv_p', 'xmix', 'verr']:
            X[k] = X[k] * S2D / X.V
        X['T_flush'] = X.V / (X.Qlat.clip(lower=0) + 1e-9) / S2D
        X['region'], X['layer'] = reg, lay
        ALL.append(X)
        x = X.dropna(subset=['storage'])
        print('\n==== %s, layer %s (%d days): sigma* %.2f (%.2f-%.2f), surface %.1f m (oxycline %.1f m)'
              % (reg, lay, len(x), x.sig_star.mean(), x.sig_star.quantile(.1), x.sig_star.quantile(.9),
                 x.z_surf.mean(), x.z_oxy.mean()))
        print('  share of storage variance: ' + ', '.join(
            '%s %.2f' % (k, x[k].cov(x.storage) / x.storage.var()) for k in
            ['lat_p', 'xadv_p', 'xmix', 'verr', 'bio', 'air']))
        print('  std [mmol m-3 d-1]: ' + ', '.join('%s %.2f' % (k, x[k].std()) for k in
              ['storage', 'lat_p', 'xvert_p', 'xadv_p', 'xmix', 'verr', 'bio']))
        print('  E mean %+.1f m3/s (std %.1f), heave dV/dt std %.1f m3/s, Q_lat std %.1f m3/s'
              % (x.E.mean(), x.E.std(), x.dVdt.std(), x.Qlat.std()))
        zf = ZF[ZF.region == reg].copy()
        zf.index = zf.index.normalize()
        j = x.join(zf[['storage', 'vadv_p', 'vmix']].add_suffix('_z10'), how='inner')
        print('  vs fixed 10 m: std storage %.2f -> %.2f; r(storage) %.2f; r(vadv_z10, heave dV/dt/V) %.2f;'
              ' r(vadv_z10, xadv_p) %.2f'
              % (j.storage_z10.std(), j.storage.std(), j.storage.corr(j.storage_z10),
                 j.vadv_p_z10.corr(j.dVdt / j.V), j.vadv_p_z10.corr(j.xadv_p)))

R = pd.concat(ALL)
R.to_csv(out_dir / 'sigma_split_daily.csv', float_format='%.5g')

# ------------------------------------------------------------------ figures
COL = {'storage': 'k', 'lat_p': '#0072B2', 'xadv_p': '#E69F00', 'xmix': '#CC79A7', 'bio': '#009E73',
       'verr': '0.6'}
LAB = {'storage': 'storage (dDO$_b$/dt)', 'lat_p': "lateral'", 'xadv_p': "cross-surface advection'",
       'xmix': 'cross-surface mixing', 'bio': 'biology', 'verr': 'leftover'}
for reg in REG:
    x = R[(R.region == reg) & (R.layer == 'oxycline')]
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 0.8, 1])
    ax = fig.add_subplot(gs[0, :])
    for k in ['storage', 'lat_p', 'xadv_p', 'xmix', 'bio']:
        ax.plot(x.index, x[k], color=COL[k], lw=1.4 if k == 'storage' else 1, label=LAB[k])
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylabel('below the oxycline isopycnal\n[mmol m$^{-3}$ d$^{-1}$]')
    ax.set_title('%s, %s: DO budget of the water denser than the oxycline' % (RLAB[reg], YR), loc='left')
    ax.legend(ncol=5, fontsize=8, loc='upper left')
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, :], sharex=fig.axes[0])
    ax.plot(x.index, x.z_oxy, color='0.5', lw=1, label='oxycline depth (z$_{50}$)')
    ax.plot(x.index, x.z_surf, color='k', lw=1, label='mean depth of the chosen isopycnal (his)')
    ax.invert_yaxis()
    ax.set_ylabel('depth [m]')
    ax2 = ax.twinx()
    ax2.plot(x.index, x.sig_star, color='#D55E00', lw=1)
    ax2.set_ylabel(r'$\sigma_0^*$', color='#D55E00')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.3)
    # variance shares: fixed 10 m vs iso10 vs oxycline
    ax = fig.add_subplot(gs[2, :2])
    zf = ZF[ZF.region == reg].copy()
    zf.index = zf.index.normalize()
    zf = zf.loc[YR].dropna(subset=['storage', 'vadv_p'])
    cases = [('fixed 10 m', zf, {'lat_p': 'lat_p', 'xadv_p': 'vadv_p', 'xmix': 'vmix', 'verr': 'verr', 'bio': 'bio'})]
    for lay in ['iso10', 'oxycline']:
        y = R[(R.region == reg) & (R.layer == lay)].dropna(subset=['storage'])
        cases.append((lay + ' isopycnal', y, {k: k for k in ['lat_p', 'xadv_p', 'xmix', 'verr', 'bio']}))
    wd = 0.25
    for n, (lab, y, mp) in enumerate(cases):
        sh = [y[mp[k]].cov(y.storage) / y.storage.var() for k in ['lat_p', 'xadv_p', 'xmix', 'verr', 'bio']]
        ax.bar(np.arange(5) + (n - 1) * wd, sh, wd, label='%s (std storage %.1f)' % (lab, y.storage.std()),
               color=['0.2', '#56B4E9', '#E69F00'][n])
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(["lateral'", "vertical / cross-\nsurface advection'", 'mixing', 'leftover', 'biology'])
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylabel('share of storage variance')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    ax = fig.add_subplot(gs[2, 2])
    ax.plot(x.index, x.E, color='#E69F00', lw=0.8, label='E (into layer)')
    ax.plot(x.index, x.dVdt, color='0.5', lw=0.8, label='dV/dt (heave + E)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylabel('m$^3$ s$^{-1}$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(axis='x', labelrotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / ('sigma_split_%s_%s.png' % (reg, YR)), dpi=150, transparent=True)
    plt.close(fig)
print('saved', out_dir)
