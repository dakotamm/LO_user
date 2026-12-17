"""
Clip the NOAA NCEI CUDEM 1/9 arc-second topobathy tile that covers Penn Cove to
a small NetCDF, so section scripts can read real bathymetry with xarray alone.

Source (downloaded 2026-12-16, public bulk download):
    https://coast.noaa.gov/htdata/raster2/elevation/NCEI_ninth_Topobathy_2014_8483/
        wash_pugetsound/ncei19_n48x25_w122x75_2024v1.tif
    tile = lat 48.00-48.25, lon -122.75 to -122.50; ~3 m; z [m] positive up,
    vertical datum NAVD88 (CUDEM convention for these WA tiles)
    DOI https://doi.org/10.25921/ds9v-ky35
    saved as LO_data/topo/cudem/ncei19_n48x25_w122x75_2024v1.tif

Needs tifffile (not in denv): run once with it on the path, e.g.
    python -I 20261216_cudem_pc_clip.py -pylib <dir holding tifffile>

Output: LO_data/topo/cudem/cudem_pc_clip.nc  (lon, lat, z), window CLIP.
"""
import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('-pylib', default='', type=str)
args = p.parse_args()
if args.pylib:
    sys.path.append(args.pylib)       # appended, so denv's own numpy wins
import numpy as np
import xarray as xr
import tifffile

CLIP = [-122.76, -122.55, 48.19, 48.25]       # Penn Cove + the pc_* sections
d = Path.home() / 'LO_data' / 'topo' / 'cudem'
fn = d / 'ncei19_n48x25_w122x75_2024v1.tif'

with tifffile.TiffFile(fn) as tf:
    pg = tf.pages[0]
    sx, sy, _ = pg.tags['ModelPixelScaleTag'].value
    _, _, _, x0, y0, _ = pg.tags['ModelTiepointTag'].value
    nodata = float(pg.tags['GDAL_NODATA'].value) if 'GDAL_NODATA' in pg.tags else None
    z = pg.asarray()
ny, nx = z.shape
# GDAL_AREA_OR_POINT = Area: tiepoint is the upper-left CORNER, so centres sit half a cell in
lon = x0 + sx * (np.arange(nx) + 0.5)
lat = y0 - sy * (np.arange(ny) + 0.5)
print('tile %d x %d, lon %.4f..%.4f, lat %.4f..%.4f, dx %.2e deg' % (nx, ny, lon[0], lon[-1], lat[-1], lat[0], sx))
ix = (lon >= CLIP[0]) & (lon <= CLIP[1])
iy = (lat >= CLIP[2]) & (lat <= CLIP[3])
zc = z[np.ix_(iy, ix)].astype('float32')
if nodata is not None:
    zc[zc == nodata] = np.nan
ds = xr.Dataset({'z': (('lat', 'lon'), zc[::-1])},
                coords={'lat': lat[iy][::-1], 'lon': lon[ix]},
                attrs={'source': fn.name, 'doi': 'https://doi.org/10.25921/ds9v-ky35',
                       'z': 'elevation [m], positive up, NAVD88', 'clip': str(CLIP)})
out = d / 'cudem_pc_clip.nc'
ds.to_netcdf(out)
print('z range %.1f to %.1f m; saved %s (%d x %d)' % (np.nanmin(zc), np.nanmax(zc), out, ix.sum(), iy.sum()))
