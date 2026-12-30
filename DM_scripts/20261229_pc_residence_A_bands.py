"""
Step 2 check: which constituents make the stationary-tide layered exchange A_lay of 20261229_pc_residence_tidal_split.py
semiannual?  Same per-cell utide fit (q_tid, 11 tides + S1), reconstructed per band:
    A_D1 = K1 O1 P1 Q1      A_D2 = M2 S2 N2 K2      A_D4 = M4 MS4 M6
layered / lateral exchange of each (hourly dA), cached; amplitude + Greenwich phase per cell saved for every constituent.

OUTPUT LO_output/DM_outs/20261229_pc_residence_tidal_split/A_bands.npz, A_coefs.npz
python 20261229_pc_residence_A_bands.py
"""
import numpy as np
import pandas as pd
import utide
import xarray as xr

from lo_tools import Lfun, zfun

GTX = 'wb1_t0_xn11abbur00'
Ldir = Lfun.Lstart(gridname='wb1')
ext_dir = Ldir['LOo'] / 'extract' / GTX / 'tef2' / 'extractions_avg_2024.01.01_2025.12.31'
out_dir = Ldir['LOo'] / 'DM_outs' / '20261229_pc_residence_tidal_split'
SECTS = ['pc_cp', 'pc_lj', 'pc_lp']
CONS = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1', 'M4', 'MS4', 'M6', 'S1']
KW = dict(lat=48.23, method='ols', conf_int='none', constit=CONS, nodal=True, trend=False, verbose=False)
BANDS = {'A_D1': ['K1', 'O1', 'P1', 'Q1'], 'A_D2': ['M2', 'S2', 'N2', 'K2'], 'A_D4': ['M4', 'MS4', 'M6']}


def lay_lat(q, dA):
    Qcol, Acol = q.sum(1), dA.sum(1)
    lay = 0.5 * np.abs(q - (Qcol / Acol)[:, None, :] * dA).sum((1, 2))
    lat = 0.5 * np.abs(Qcol - (Qcol.sum(1) / Acol.sum(1))[:, None] * Acol).sum(1)
    return lay, lat


out, coef = {}, {}
for sn in SECTS:
    X = xr.open_dataset(ext_dir / ('%s.nc' % sn))
    TH = pd.DatetimeIndex(X.time.values)
    q = -X.q.to_numpy()                                   # + into the cove
    dA = X.DZ.to_numpy() * X.dd.to_numpy()[None, None, :]
    X.close()
    q_tid = q - zfun.lowpass(q, f='godin')
    ok = np.isfinite(q_tid).all((1, 2))
    NT, NZ, NP = q.shape
    P = {k: np.full(q.shape, np.nan) for k in BANDS}
    amp = np.full((len(CONS), NZ, NP), np.nan)
    pha = np.full((len(CONS), NZ, NP), np.nan)
    tt = TH.values
    for iz in range(NZ):
        for ip in range(NP):
            c = utide.solve(tt[ok], q_tid[ok, iz, ip], **KW)
            c['mean'] = 0.0
            nm = list(c.name)
            amp[:, iz, ip] = [c.A[nm.index(k)] for k in CONS]
            pha[:, iz, ip] = [c.g[nm.index(k)] for k in CONS]
            for k, cc in BANDS.items():
                P[k][:, iz, ip] = utide.reconstruct(tt, c, constit=cc, verbose=False).h
        print('  %s z %d/%d' % (sn, iz + 1, NZ), flush=True)
    for k in BANDS:
        out['%s_%s_lay' % (sn, k)], out['%s_%s_lat' % (sn, k)] = lay_lat(P[k], dA)
    coef['%s_amp' % sn], coef['%s_pha' % sn] = amp, pha
    coef['%s_dA' % sn] = np.nanmean(dA, 0)
np.savez(out_dir / 'A_bands.npz', T=TH.values, **out)
np.savez(out_dir / 'A_coefs.npz', CONS=np.array(CONS), **coef)
print('saved', out_dir)
