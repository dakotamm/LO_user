"""
Penn Cove bottom DO time series, wb1_t0_xn11abbur00 vs King County CTD casts,
2024-2025, at the two KC Penn Cove stations (PENNCOVEENT = mouth,
PENNCOVEWEST = inner cove).

Model: bottom cell (s_rho index 0) of the lowpassed daily mooring extraction
LO_output/extract/<gtx>/moor/KCEcology_2024_2025/<station>_*.nc, which sits on
the KC station positions.
Obs:   deepest sample of each KC CTD cast at that station, from the combined
obsmod pickles (combined_ctd_<year>_<gtx>.p, source kc_whidbeyBasin).
Panel c: station map over the Penn Cove window used in the domain figure
(section_lines/pc.p bbox + PAD cells, cells outside wb.p drawn as land).
Stats: bias = mean(model - obs) and rmse, pairing each cast with the model's
lowpassed value on the cast's (UTC) day.

Mascarenas et al. 2026 R2 style: 9 in wide, 10 pt text, bold 14 pt panel
letters, dpi 500, transparent.

Runs on the mac.
Output: LO_output/DM_outs/20261216_pc_bottom_DO_ts/

run 20261216_pc_bottom_DO_ts.py
"""
import pickle
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath

from lo_tools import Lfun
from lo_tools import plotting_functions as pfun

GTX = 'wb1_t0_xn11abbur00'
YEARS = [2024, 2025]
STATIONS = {'PENNCOVEENT': 'Penn Cove mouth (PENNCOVEENT)',
            'PENNCOVEWEST': 'inner Penn Cove (PENNCOVEWEST)'}
UM_TO_MGL = 32 / 1000
MOD_C = '#4565e8'
HYPOXIC = 2.0
LAND_COLOR = '#f2f2f2'
PAD = 10                   # cells of margin around the pc polygon (as in the domain figure)

Ldir = Lfun.Lstart()
out_dir = Ldir['LOo'] / 'DM_outs' / '20261216_pc_bottom_DO_ts'
Lfun.make_dir(out_dir)
moor_dir = Ldir['LOo'] / 'extract' / GTX / 'moor' / 'KCEcology_2024_2025'

# ---- obs: deepest sample per KC CTD cast ----
O = []
for yr in YEARS:
    d = pickle.load(open(Ldir['LOo'] / 'obsmod' / f'combined_ctd_{yr}_{GTX}.p', 'rb'))
    O.append(d['obs'])
obs = pd.concat(O, ignore_index=True)
obs = obs[(obs.source == 'kc_whidbeyBasin') & obs.name.isin(STATIONS)
          & obs['DO (uM)'].notna()].copy()
# mixed tz-naive / tz-aware times in these pickles: coerce to UTC
obs['time'] = pd.to_datetime(obs.time, utc=True).dt.tz_convert(None)
bot = obs.loc[obs.groupby('cid').z.idxmin()].copy()
bot['DO'] = bot['DO (uM)'] * UM_TO_MGL

plt.close('all')
fig, axd = plt.subplot_mosaic([['PENNCOVEENT', 'map'], ['PENNCOVEWEST', 'map']],
                              figsize=(9, 4.6), layout='constrained',
                              gridspec_kw=dict(width_ratios=[3, 1.6]))
axd['PENNCOVEWEST'].sharex(axd['PENNCOVEENT'])
axd['PENNCOVEENT'].tick_params(labelbottom=False)
axs = [axd['PENNCOVEENT'], axd['PENNCOVEWEST']]
rows = []
for i, (sn, title) in enumerate(STATIONS.items()):
    ax = axs[i]
    fn = sorted(moor_dir.glob(f'{sn}_*.nc'))[0]
    ds = xr.open_dataset(fn)
    t = pd.to_datetime(ds.ocean_time.values)
    do = ds.oxygen.values[:, 0] * UM_TO_MGL
    h = float(ds.h)
    ds.close()
    mod = pd.Series(do, index=t.normalize())

    b = bot[bot.name == sn].sort_values('time')
    m_at = mod.reindex(b.time.dt.normalize()).values
    ok = ~np.isnan(m_at)
    dd = m_at[ok] - b.DO.values[ok]
    bias, rmse = dd.mean(), np.sqrt((dd ** 2).mean())
    rows.append(dict(station=sn, n=int(ok.sum()), model_h=h,
                     obs_depth_median=-b.z.median(), bias=bias, rmse=rmse))

    ax.axhline(HYPOXIC, color='gray', ls='--', lw=0.8, zorder=1)
    ax.plot(t, do, '-', color=MOD_C, lw=1.2, zorder=2)
    ax.scatter(b.time, b.DO, s=22, c='k', ec='w', lw=0.5, zorder=3)
    ax.grid(color='lightgray', linestyle='--', alpha=0.5)
    ax.set_ylim(0, 12)
    ax.set_ylabel(r'Bottom DO [mg L$^{-1}$]')
    ax.text(0.01, 0.95, 'ab'[i], transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='top')
    ax.text(0.05, 0.94, title, transform=ax.transAxes, va='top')
    ax.text(0.99, 0.95, f'bias={bias:.1f}, rmse={rmse:.1f} mg/L (n={ok.sum()})',
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
            fontstyle='italic')

axs[0].legend(handles=[
    Line2D([], [], color=MOD_C, lw=1.2, label='Model (bottom cell, lowpassed)'),
    Line2D([], [], marker='o', ls='', color='k', mec='w', label='KC CTD (deepest sample)')],
    loc='upper center', bbox_to_anchor=(0.5, 0.85), ncols=2, frameon=False, fontsize=8.5)
axs[1].set_xlim(pd.Timestamp('2024-01-01'), pd.Timestamp('2026-01-01'))
axs[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))

# ---- c: station map, Penn Cove window = pc bbox + PAD cells, wb-clipped ----
ax = axd['map']
ds = xr.open_dataset(Ldir['data'] / 'grids' / 'wb1' / 'grid.nc')
lon, lat, mask = ds.lon_rho.values, ds.lat_rho.values, ds.mask_rho.values
ds.close()
plon, plat = pfun.get_plon_plat(lon, lat)
sl = Ldir['LOo'] / 'section_lines'
pc = pd.read_pickle(sl / 'pc.p')
wbp = pd.read_pickle(sl / 'wb.p')
in_wb = MplPath(np.c_[wbp.x, wbp.y]).contains_points(
    np.c_[lon.ravel(), lat.ravel()]).reshape(lon.shape)
dlon, dlat = np.diff(plon[0]).mean(), np.diff(plat[:, 0]).mean()
aa_pc = [pc.x.min() - PAD * dlon, pc.x.max() + PAD * dlon,
         pc.y.min() - PAD * dlat, pc.y.max() + PAD * dlat]
land = np.ma.masked_where((mask == 1) & in_wb, np.ones(mask.shape))
ax.pcolormesh(plon, plat, land, shading='flat', rasterized=True,
              cmap=mpl.colors.ListedColormap([LAND_COLOR]))
pfun.add_coast(ax, color='k', linewidth=0.5)
st = obs.groupby('name')[['lon', 'lat']].mean()
# label placement: ENT sits near the east edge, so its label runs leftward
for sn, (dy, va, ha) in {'PENNCOVEENT': (0.005, 'bottom', 'right'),
                         'PENNCOVEWEST': (-0.005, 'top', 'center')}.items():
    x, y = st.loc[sn, 'lon'], st.loc[sn, 'lat']
    ax.scatter(x, y, s=30, c='k', ec='w', lw=0.6, zorder=5)
    ax.text(x + (0.004 if ha == 'right' else 0), y + dy, sn, ha=ha, va=va,
            fontsize=8, zorder=6,
            path_effects=[pe.withStroke(linewidth=2.5, foreground='w')])
ax.axis(aa_pc)
pfun.dar(ax)
ax.set_xticks([-122.75, -122.70, -122.65], ['-122.75', '-122.70', '-122.65'])
ax.set_yticks([48.20, 48.22, 48.24, 48.26], ['48.20', '48.22', '48.24', '48.26'])
ax.tick_params(labelsize=8)
ax.text(0.04, 0.96, 'c', transform=ax.transAxes, fontsize=14, fontweight='bold',
        va='top', path_effects=[pe.withStroke(linewidth=3, foreground='w')])

fn = out_dir / 'pc_bottom_DO_ts.png'
plt.savefig(fn, bbox_inches='tight', dpi=500, transparent=True)
plt.close('all')
stats = pd.DataFrame(rows)
stats.to_csv(out_dir / 'pc_bottom_DO_ts_stats.csv', index=False)
print(stats.to_string(index=False, float_format='%.2f'))
print('saved ' + str(fn))
