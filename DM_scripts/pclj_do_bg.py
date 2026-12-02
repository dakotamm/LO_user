"""
DO map for the background of the pc_lj track figures (20261201_pc_lj_zone_tracks.py,
20261201_pc_lj_depth_origin.py, option -do_bg): the DO SNAPSHOT at the release
hour, averaged over the layer that matches the figure.

  surf  mean DO of the top third of the water column    (depth fraction >= -1/3)
  bot   mean DO of the bottom third                     (depth fraction <= -2/3)
Depth fraction = (z - zeta) / (h + zeta), the same definition as cs in the
crossings. Each level is weighted by its thickness (z_w from Vtransform 2,
the LO default). oxygen [mmol m-3] * 32/1000 = mg/L.

Source: the longest pc_sp_cycle box in LO_output/extract/<gtx>/box/ whose time
range holds the release hour (the two fortnight boxes, 2024.01.21_2024.02.04
and 2024.08.28_2024.09.12, cover the first-flood releases + 7 d and the whole
map window).

Colours (Dakota's convention): everything below 2 mg/L one crimson (#e8000d,
a hard break), deep_r from 2 (dark) to 10 mg/L (light) above.

use:
    import pclj_do_bg as dob
    lon_b, lat_b, DO, box_name, t = dob.layer_do(Ldir, gtx, t0, 'bot')
    cmap, norm = dob.do_cmap()
"""
import numpy as np
import pandas as pd
import xarray as xr
import cmocean
from matplotlib.colors import Normalize

DO_MIN, DO_MAX = 2.0, 10.0
HYPOX = '#e8000d'


def do_cmap():
    cm = cmocean.cm.deep_r.copy()
    cm.set_under(HYPOX)
    cm.set_over(cm(1.0))
    return cm, Normalize(DO_MIN, DO_MAX)


def find_box(Ldir, gtx, t0):
    t0 = pd.Timestamp(t0)
    best = None
    for fn in sorted((Ldir['LOo'] / 'extract' / gtx / 'box').glob('pc_sp_cycle_*.nc')):
        a, b = fn.stem.split('_')[-2:]
        ta = pd.Timestamp(a.replace('.', '-'))
        tb = pd.Timestamp(b.replace('.', '-')) + pd.Timedelta(days=1)
        if ta <= t0 <= tb and (best is None or tb - ta > best[1]):
            best = (fn, tb - ta)
    if best is None:
        raise FileNotFoundError('no pc_sp_cycle box holds %s' % t0)
    return best[0]


def layer_do(Ldir, gtx, t0, layer):
    """(lon, lat, masked DO [mg/L], box file name, box time) for the layer at hour t0."""
    fn = find_box(Ldir, gtx, t0)
    ds = xr.open_dataset(fn)
    ot = pd.DatetimeIndex(ds.ocean_time.values)
    k = ot.get_loc(pd.Timestamp(t0))                         # exact hour, or KeyError
    zeta = ds.zeta.values[k]
    h = ds.h.values
    hc = float(ds.hc)
    S = (hc * ds.s_w.values[:, None, None] + h[None] * ds.Cs_w.values[:, None, None]) / (hc + h[None])
    z_w = zeta[None] + (zeta[None] + h[None]) * S
    dz = np.diff(z_w, axis=0)
    frac = (0.5 * (z_w[1:] + z_w[:-1]) - zeta[None]) / (h[None] + zeta[None])
    sel = (frac >= -1 / 3) if layer == 'surf' else (frac <= -2 / 3)
    wgt = np.where(sel, dz, 0.0)
    ox = ds.oxygen.values[k] * 32 / 1000
    W = wgt.sum(axis=0)
    DO = (ox * wgt).sum(axis=0) / np.where(W > 0, W, np.nan)
    DO = np.ma.masked_where((ds.mask_rho.values != 1) | ~np.isfinite(DO), DO)
    out = (ds.lon_rho.values, ds.lat_rho.values, DO, fn.name, ot[k])
    ds.close()
    return out


def local_norm(lon, lat, DO, aa):
    """Colour scale stretched to THIS map's DO range inside the window aa
    [lon0, lon1, lat0, lat1]; the crimson break at 2 mg/L is kept, so the
    scale runs from max(2, map minimum) to the map maximum."""
    m = (lon >= aa[0]) & (lon <= aa[1]) & (lat >= aa[2]) & (lat <= aa[3])
    v = np.ma.compressed(np.ma.masked_invalid(DO[m]))
    return Normalize(max(float(v.min()), DO_MIN), float(v.max()))


def inset_cbar(ax, norm, cmap, label='DO at release [mg/L]'):
    """Colorbar hugging the right side of one map (for per-map scales)."""
    from matplotlib.cm import ScalarMappable
    cax = ax.inset_axes([1.02, 0.08, 0.03, 0.84])
    cb = ax.figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                            extend='min' if norm.vmin <= DO_MIN else 'neither')
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=7)
    return cb
