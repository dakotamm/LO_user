"""
Flow-threshold hydrologic seasons for 2024-2025 (replaces the fixed-month storm / transition / freshet / low flow).

flow   = Skagit + Stillaguamish + Snohomish daily model forcing (daily_flow.csv), 30-day CENTRED running mean
         (a seasonal time scale: single storms do not flip the class, multi-week wet / dry spells do)
classes = record terciles of that smoothed flow over 2024-2025: low / moderate / high
          (thresholds printed; ~590 and ~880 m3/s)
cleanup = a run shorter than MINRUN days sitting between two runs of the same class joins them
          (only one such run, a 1-day 'moderate' on 2024-12-03)

from flow_seasons import flow_seasons;  cls, q30, thr = flow_seasons()   # cls: daily pd.Series of class names
"""
import numpy as np
import pandas as pd

from lo_tools import Lfun

FS_ORDER = ['high flow', 'moderate flow', 'low flow']
FS_COL = {'high flow': '#0072B2', 'moderate flow': '#009E73', 'low flow': '#D55E00'}


def flow_seasons(win=30, minrun=7):
    Ldir = Lfun.Lstart(gridname='wb1')
    RV = pd.read_csv(Ldir['LOo'] / 'DM_outs' / '20260806_river_hydrographs' / 'daily_flow.csv', index_col=0, parse_dates=True)
    q = RV[['skagit', 'stillaguamish', 'snohomish']].sum(1)
    q30 = q.rolling(win, center=True, min_periods=win // 2).mean().loc['2024-01-01':'2025-12-31']
    thr = q30.quantile([1 / 3, 2 / 3]).to_numpy()
    c = pd.Series(np.where(q30 <= thr[0], 'low flow', np.where(q30 <= thr[1], 'moderate flow', 'high flow')), index=q30.index)
    run = (c != c.shift()).cumsum()
    R = c.groupby(run).agg(['first', 'size'])
    for k in range(2, len(R)):                                    # short run between two equal runs -> merge
        if R['size'].iloc[k - 1] < minrun and R['first'].iloc[k - 2] == R['first'].iloc[k]:
            c[run == R.index[k - 1]] = R['first'].iloc[k]
    return c, q30, thr


if __name__ == '__main__':
    c, q30, thr = flow_seasons()
    print('thresholds %.0f / %.0f m3/s' % tuple(thr))
    run = (c != c.shift()).cumsum()
    print(c.groupby(run).agg(lambda s: '%s .. %s  %s (%d d)' % (s.index[0].date(), s.index[-1].date(), s.iloc[0], len(s))).to_string(index=False))
