"""
What sets the physical DO supply below 10 m in Penn Cove, and which part does the wind act on?
Follow-up to the storage terciles (20261229_pc_do_consumption_terciles.py -metric storage).

THE SPLIT
  Below a fixed depth the volume cannot change, so the lateral volume flux in through the section
  (Q_lat) leaves again across z = -Z (W = -Q_lat). In the budget the lateral O2 flux and the
  vertical residual therefore share a large Q_lat * DO term that cancels (r ~ -0.99). Referencing
  both to the layer's own mean DO_b(t) removes it:

      supply = lat + vert = lat' + vert'
      lat'   = sum_faces,hours q f (DO_face - DO_b)          [direct, from extractions_avg]
             = lat'_in  (inflowing faces:  Q_in  (DO_in  - DO_b))
             + lat'_out (outflowing faces: Q_out (DO_out - DO_b))
      vert'  = supply - lat'                                  [residual]
             = vertical advection relative to DO_b (DO at z = -Z differs from DO_b)
               + vertical mixing across z = -Z + closure error

  f = fraction of each face cell below z = -Z (as the zbudget scripts), q signed + into the region.
  Only the region's EXTERNAL sections are used (inner: pc_cp; cove: pc_lp). Internal sections
  cancel in lat but not in the in/out split.

INPUTS (all on the Mac)
  hourly DO_b, V_b   20261228_do_zbudget_segments_terms/<gtx>/segterms_*.nc (O2, V below Z)
  faces              extract/<gtx>/tef2/extractions_avg_*/<sect>.nc (q, oxygen, DZ, h; hh:30 clock)
  budget (daily)     20261228_do_zbudget_segments/daily_<seg>.p (storage, lat, riv, vert, photo, ...)
  forcing            20261112_pc_ind_var_ts/ind_var_ts.p (tau_al + up-cove, tau_cr + toward the north
                     shore, |tau|, drho, D2), lobe-drivers daily CSV (3-river flow)
  Godin (24-24-25 h) on the hourly products, sampled daily at 12:30 as in the budget.

VERTICAL SPLIT (if DM_outs/20261230_pc_do_vert_flux/<gtx>/vflux_<year>.01.01_<year>.12.31.nc exists,
  from 20261230_pc_do_vert_flux.py on apogee, his snapshots at hh:00):
      vert'  = vadv' + vmix + verr
      vadv'  = -(sum a w O2 - DO_b sum a w) at z = -Z     advection across -Z relative to DO_b
      vmix   = sum a AKs dO2/dz at z = -Z                  mixing (+ down, into the layer)
      verr   = vert' - vadv' - vmix                         snapshot vs average, interpolation, closure

OUTPUT  LO_output/DM_outs/20261230_pc_do_supply_split/
    supply_split_daily.csv           per region: all terms [mmol m-3 d-1], Q_in, DO_in - DO_b, ...
    supply_split_<region>.png        time series + correlation with forcing + lagged wind correlation

python 20261230_pc_do_supply_split.py
"""
import argparse
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lo_tools import Lfun, zfun

p = argparse.ArgumentParser()
p.add_argument('-gtx', default='wb1_t0_xn11abbur00')
p.add_argument('-zb', type=float, default=10.0)
p.add_argument('-year', type=int, default=2024)
args = p.parse_args()

Ldir = Lfun.Lstart(gridname='wb1')
D = Ldir['LOo'] / 'DM_outs'
out_dir = D / '20261230_pc_do_supply_split'
Lfun.make_dir(out_dir)
DSTR = '2024.01.01_2025.12.31'
ex_dir = Ldir['LOo'] / 'extract' / args.gtx / 'tef2' / ('extractions_avg_' + DSTR)
REG = {'inner': ['pc_cp_m'], 'cove': ['pc_cp_m', 'pc_cp_p', 'pc_lp_m']}
RLAB = {'cove': 'Penn Cove (west of pc_lp)', 'inner': 'inner cove (west of pc_cp)'}
MGL = 32 / 1000
S2D = 86400


def lp(x):
    return zfun.lowpass(np.asarray(x, dtype=float), f='godin')


# ------------------------------------------------------------------ hourly layer DO and volume
st = xr.open_dataset(D / '20261228_do_zbudget_segments_terms' / args.gtx / ('segterms_' + DSTR + '.nc')).sel(Z=args.zb)
th = pd.to_datetime(st.time.values)
pos = np.nonzero((th.hour == 12) & (th.minute == 30))[0]
tday = th[pos].normalize()
sid = pickle.load(open(Ldir['LOo'] / 'extract' / 'tef2' / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))

H = pd.read_pickle(D / '20261112_pc_ind_var_ts' / 'ind_var_ts.p')
H['drho'] = H[['drho_pc_cp', 'drho_pc_lj', 'drho_pc_lp']].mean(axis=1)
H['tau_mag'] = np.hypot(H['tau_ew'], H['tau_ns'])
FV = ['tau_al', 'tau_cr', 'tau_mag', 'drho', 'D2']
F = H[FV].resample('D').mean()
LB = pd.read_csv(D / '20261229_pc_lobe_drivers' / 'daily_ztop20_zsal20_mid.csv', index_col=0, parse_dates=True)
F['Q_3riv'] = LB['Q_3riv']
FV = FV + ['Q_3riv']
FLAB = {'tau_al': r'$\tau_{al}$ (+ up-cove)', 'tau_cr': r'$\tau_{cr}$ (+ north)', 'tau_mag': r'|$\tau$|',
        'drho': r'$\Delta\rho$', 'D2': 'D2', 'Q_3riv': 'river Q'}

vf_fn = D / '20261230_pc_do_vert_flux' / args.gtx / ('vflux_%d.01.01_%d.12.31.nc' % (args.year, args.year))
VF = xr.open_dataset(vf_fn).sel(Z=args.zb) if vf_fn.exists() else None
print('vertical flux file: ' + ('found' if VF is not None else 'not found (%s)' % vf_fn.name))

ALL = []
for reg, sl in REG.items():
    O2b = st.O2.sel(seg=sl).sum('seg').values                 # mmol
    Vb = st.V.sel(seg=sl).sum('seg').values                   # m3
    DOb = O2b / Vb                                            # mmol m-3, hourly

    # external sections of the region (an internal one appears on both sides)
    sns = [sn for s in sl for sn in sid[s]['sns_list']]
    names = [sn[:-2] for sn in sns]
    ext = [sn for sn in sns if names.count(sn[:-2]) == 1]
    Qin = np.zeros(len(th)); Qout = np.zeros(len(th)); Fin = np.zeros(len(th)); Fout = np.zeros(len(th))
    for sn in ext:
        ex = xr.open_dataset(ex_dir / (sn[:-2] + '.nc'))
        assert (pd.to_datetime(ex.time.values) == th).all(), sn + ': clocks differ'
        sgn = 1.0 if sn[-1] == 'p' else -1.0
        q = sgn * ex.q.values.astype(float)                  # + into the region
        ox = ex.oxygen.values.astype(float)
        DZ = ex.DZ.values.astype(float)
        zw = -ex.h.values[None, None, :] + np.concatenate([np.zeros((len(th), 1, DZ.shape[2])),
                                                           np.cumsum(DZ, axis=1)], axis=1)
        ex.close()
        qf = q * np.clip((-args.zb - zw[:, :-1, :]) / DZ, 0, 1)
        qi, qo = np.where(qf > 0, qf, 0.0), np.where(qf < 0, qf, 0.0)
        Qin += np.nansum(qi, axis=(1, 2)); Qout += np.nansum(qo, axis=(1, 2))
        Fin += np.nansum(qi * ox, axis=(1, 2)); Fout += np.nansum(qo * ox, axis=(1, 2))
        print('%s: external section %s' % (reg, sn))

    h = {'lat_in_p': Fin - Qin * DOb, 'lat_out_p': Fout - Qout * DOb, 'lat_chk': Fin + Fout,
         'Qin': Qin, 'Qout': Qout, 'Fin': Fin, 'Fout': Fout, 'Vb': Vb, 'DOb': DOb}
    d = pd.DataFrame({k: lp(v)[pos] for k, v in h.items()}, index=tday)

    # daily budget below Z (sum of the region's segments)
    bud = [pickle.load(open(D / '20261228_do_zbudget_segments' / ('daily_%s.p' % s), 'rb'))[args.zb] for s in sl]
    B = sum(b[['storage', 'lat', 'riv', 'vert', 'photo', 'cons_wc', 'SOD']] for b in bud)
    B.index = B.index.normalize()
    d = d.join(B, how='inner')
    print('%s: lat check r %.5f, rms diff %.3g vs std %.3g mmol/s'
          % (reg, np.corrcoef(d.lat, d.lat_chk)[0, 1], np.sqrt(((d.lat - d.lat_chk)**2).mean()), d.lat.std()))

    # per volume, mmol m-3 d-1
    pv = lambda x: x * S2D / d.Vb
    out = pd.DataFrame(index=d.index)
    out['storage'] = pv(d.storage)
    out['supply'] = pv(d.lat + d.riv + d.vert)
    out['lat_raw'] = pv(d.lat)
    out['vert_raw'] = pv(d.vert)
    out['lat_p'] = pv(d.lat_in_p + d.lat_out_p)
    out['lat_in_p'] = pv(d.lat_in_p)
    out['lat_out_p'] = pv(d.lat_out_p)
    out['vert_p'] = out.supply - out.lat_p
    out['bio'] = pv(d.photo + d.cons_wc + d.SOD)
    out['Qin'] = d.Qin                                         # m3/s below Z
    out['dDO_in'] = (d.Fin / d.Qin - d.DOb) * MGL              # mg/L, inflow DO minus layer DO
    out['dDO_out'] = (d.Fout / d.Qout - d.DOb) * MGL
    out['DOb'] = d.DOb * MGL
    out['T_flush'] = d.Vb / d.Qin / 86400                      # d, below-Z volume / inflow
    if VF is not None:
        v = VF.sel(seg=sl).sum('seg')
        tv = pd.to_datetime(v.time.values)
        dob = pd.Series(DOb, index=th).reindex(th.union(tv)).interpolate('time').reindex(tv).values
        hv = {'vadv': -(v.WOa.values - dob * v.Wa.values), 'vmix': v.Da.values,
              'w_i': v.Wa.values / v.A.values, 'AKs_i': v.Ka.values / v.A.values}
        pv_ = np.nonzero((tv.hour == 12) & (tv.minute == 0))[0]
        dv = pd.DataFrame({k: lp(x)[pv_] for k, x in hv.items()}, index=tv[pv_].normalize())
        dv = dv.reindex(out.index)
        out['vadv_p'] = dv.vadv * S2D / d.Vb
        out['vmix'] = dv.vmix * S2D / d.Vb
        out['verr'] = out.vert_p - out.vadv_p - out.vmix
        out['AKs_i'] = dv.AKs_i
        out['w_i'] = dv.w_i
    out['region'] = reg
    ALL.append(out)

    # ------------------------------------------------------------ numbers (year)
    X = out.loc[str(args.year)].join(F)
    TV = ['storage', 'supply', 'lat_raw', 'vert_raw', 'lat_p', 'lat_in_p', 'lat_out_p', 'vert_p', 'bio']
    if VF is not None:
        TV += ['vadv_p', 'vmix', 'verr', 'AKs_i']
        X = X.dropna(subset=['vadv_p'])
        print('  storage variance share (cov/var): ' + ', '.join(
            '%s %.2f' % (k, X[k].cov(X.storage) / X.storage.var()) for k in ['lat_p', 'vadv_p', 'vmix', 'verr', 'bio']))
    print('\n==== %s %d: std and r with storage [mmol m-3 d-1]' % (reg, args.year))
    for v in TV:
        print('  %-10s mean %+6.2f  std %5.2f  r(storage) %+.2f' % (v, X[v].mean(), X[v].std(), X[['storage', v]].corr().iloc[0, 1]))
    print('  Qin mean %.0f m3/s, dDO_in %+.2f mg/L, dDO_out %+.2f mg/L, flushing %.1f d'
          % (X.Qin.mean(), X.dDO_in.mean(), X.dDO_out.mean(), X.T_flush.median()))
    R = pd.DataFrame({fv: [X[[v, fv]].corr().iloc[0, 1] for v in TV + ['Qin', 'dDO_in']] for fv in FV},
                     index=TV + ['Qin', 'dDO_in'])
    pd.set_option('display.width', 200)
    print('  r with same-day forcing:')
    print(R.round(2).to_string())
    lags = np.arange(-3, 4)
    LV = ['storage', 'lat_p', 'vert_p'] + (['vadv_p', 'vmix'] if VF is not None else [])
    LG = {v: [X[v].corr(X['tau_cr'].shift(L)) for L in lags] for v in LV}
    LM = {v: [X[v].corr(X['tau_mag'].shift(L)) for L in lags] for v in LV}

    # ------------------------------------------------------------ figure
    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, .7, 1], hspace=.45, wspace=.3)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(X.index, X.storage, color='k', lw=1.4, label='storage')
    ax.plot(X.index, X.lat_p, color='#0072B2', lw=1, label="lateral' (section, rel. to layer DO)")
    if VF is not None:
        ax.plot(X.index, X.vadv_p, color='#E69F00', lw=1, label="vertical advection'")
        ax.plot(X.index, X.vmix, color='#CC79A7', lw=1, label='vertical mixing')
    else:
        ax.plot(X.index, X.vert_p, color='#D55E00', lw=1, label="vertical' (residual: mixing + interface)")
    ax.plot(X.index, X.bio, color='#009E73', lw=1, label='biology (photo + consumption)')
    ax.axhline(0, color='k', lw=.6)
    ax.set_ylabel('below %g m [mmol m$^{-3}$ d$^{-1}$]' % args.zb)
    ax.set_title('%s, %d: DO budget below %g m' % (RLAB[reg], args.year, args.zb), loc='left')
    ax.legend(fontsize=8, ncol=4, loc='upper left', frameon=False)
    ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, :], sharex=fig.axes[0])
    ax.plot(X.index, X.tau_al, color='#56B4E9', lw=1, label=r'$\tau_{al}$ (+ up-cove)')
    ax.plot(X.index, X.tau_cr, color='#CC79A7', lw=1, label=r'$\tau_{cr}$ (+ toward north shore)')
    ax.axhline(0, color='k', lw=.6)
    ax.set_ylabel('wind stress [Pa]')
    ax.legend(fontsize=8, ncol=2, loc='upper left', frameon=False)
    ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[2, 0])
    sv = ['storage', 'lat_p', 'lat_in_p', 'lat_out_p', 'vert_p'] + (['vadv_p', 'vmix'] if VF is not None else [])
    xx = np.arange(len(FV))
    wdt = .8 / len(sv)
    cols = {'storage': 'k', 'lat_p': '#0072B2', 'lat_in_p': '#56B4E9', 'lat_out_p': '#999999', 'vert_p': '#D55E00',
            'vadv_p': '#E69F00', 'vmix': '#CC79A7'}
    for n, v in enumerate(sv):
        ax.bar(xx + (n - len(sv) / 2 + .5) * wdt, R.loc[v, FV], wdt, color=cols[v], label=v)
    ax.set_xticks(xx, [FLAB[f] for f in FV], fontsize=8, rotation=30)
    ax.axhline(0, color='k', lw=.6)
    ax.set_ylabel('r, same day')
    ax.set_title('correlation with forcing', loc='left', fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=.3, axis='y')

    for j, (LL, nm) in enumerate([(LG, r'$\tau_{cr}$'), (LM, r'|$\tau$|')]):
        ax = fig.add_subplot(gs[2, 1 + j])
        for v in LV:
            ax.plot(lags, LL[v], 'o-', color=cols[v], label=v)
        ax.axhline(0, color='k', lw=.6)
        ax.axvline(0, color='k', lw=.4, ls=':')
        ax.set_xlabel('lag [d] (+ = wind leads)')
        ax.set_ylabel('r')
        ax.set_title('lagged r with %s' % nm, loc='left', fontsize=10)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=.3)
    fig.savefig(out_dir / ('supply_split_%s_Z%g_%d.png' % (reg, args.zb, args.year)), dpi=150,
                bbox_inches='tight', transparent=True)
    plt.close(fig)

pd.concat(ALL).to_csv(out_dir / ('supply_split_daily_Z%g.csv' % args.zb), float_format='%.5g')
print('saved', out_dir)
