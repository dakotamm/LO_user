"""
Along-channel path through the Saratoga Passage head (tef2 segment pc_lp_p, collection wb1_pc1) from the middle
of sp_mid to the middle of skagit_sp, through WATER cells of the segment only. Used for ds/dx and drawn on the map.

kind='mid' (default): least-cost path, cost of a step = step length / (distance to the nearest land cell), so it
    runs down the middle of the channel (a medial line). Land = mask_rho == 0 on the full grid, so the
    section lines (open water) do not repel it.
kind='thalweg': cost = step length / h, so it follows the deepest water.
8-connected steps between rho cells (lengths from pm, pn). The reported length is that of the path after a
7-cell running mean of its coordinates, which removes the grid staircase (the raw 8-connected length is kept too).

from sp_head_path import along_path;  lon, lat, L_km, L_raw_km = along_path('mid')
"""
import pickle

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from lo_tools import Lfun


def along_path(kind='mid'):
    Ldir = Lfun.Lstart(gridname='wb1')
    tef2_dir = Ldir['LOo'] / 'extract' / 'tef2'
    sect_df = pd.read_pickle(tef2_dir / 'sect_df_wb1_pc1.p')
    seg = pickle.load(open(tef2_dir / 'seg_info_dict_wb1_pc1_trapsN00.p', 'rb'))
    G = xr.open_dataset(Ldir['grid'] / 'grid.nc')
    lon, lat, mask, h = G.lon_rho.values, G.lat_rho.values, G.mask_rho.values, G.h.values
    dx, dy = 1 / G.pm.values, 1 / G.pn.values
    ji = [tuple(x) for x in seg['pc_lp_p']['ji_list']]
    idx = {c: n for n, c in enumerate(ji)}
    if kind == 'mid':
        dland = ndimage.distance_transform_edt(mask == 1) * np.sqrt(dx * dy)   # m to the nearest land cell
        w = 1 / np.where(dland > 0, dland, np.nan)     # land cells never enter the graph
    else:
        w = 1 / h
    rows, cols, cost = [], [], []
    for (j, i), n in idx.items():
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                m = idx.get((j + dj, i + di))
                if m is None or m == n:
                    continue
                step = np.hypot(di * dx[j, i], dj * dy[j, i])
                rows.append(n)
                cols.append(m)
                cost.append(step * 0.5 * (w[j, i] + w[j + dj, i + di]))
    A = coo_matrix((cost, (rows, cols)), shape=(len(ji), len(ji))).tocsr()

    def end_cell(sn, side):
        d = sect_df[sect_df.sn == sn].iloc[len(sect_df[sect_df.sn == sn]) // 2]   # the middle face
        return (d.jrp, d.irp) if side > 0 else (d.jrm, d.irm)

    a = idx[end_cell('sp_mid', +1)]       # pc_lp_p is on sp_mid's + side
    b = idx[end_cell('skagit_sp', -1)]    # and on skagit_sp's - side ([[tef2-wb1-pc1-collection]])
    _, pred = dijkstra(A, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a:
        path.append(pred[path[-1]])
    path = [ji[n] for n in path[::-1]]
    px = np.array([lon[j, i] for j, i in path])
    py = np.array([lat[j, i] for j, i in path])
    km = lambda x, y: np.hypot(np.diff(x) * 111.32 * np.cos(np.deg2rad(y.mean())), np.diff(y) * 110.57).sum()
    L_raw = km(px, py)
    k = 7
    pad = lambda v: np.concatenate([np.full(k // 2, v[0]), v, np.full(k // 2, v[-1])])
    sx = np.convolve(pad(px), np.ones(k) / k, 'valid')
    sy = np.convolve(pad(py), np.ones(k) / k, 'valid')
    return sx, sy, km(sx, sy), L_raw


if __name__ == '__main__':
    for kd in ['mid', 'thalweg']:
        x, y, L, Lr = along_path(kd)
        print('%s: %d cells, length %.1f km (raw 8-connected %.1f km)' % (kd, len(x), L, Lr))
