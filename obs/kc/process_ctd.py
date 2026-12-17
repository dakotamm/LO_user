"""
Code to process the King County Water Quality CTD data for Puget Sound.

To process King County QCed dataset received by Dakota Mascarenas from Greg Ikeda, King County, via file transfer on 2024/04/05 and updated the same way via file transfer on 2026/05/01.

Station information downloaded by Dakota Mascarenas from: https://data.kingcounty.gov/Environment-Waste-Management/WLRD-Sites/wbhs-bbzf

Initial author date: 2023/07/13

Finalized for public use: 2025/09/04

Written by: Dakota Mascarenas

Most recent update: 2026/12/11

"""

import pandas as pd
import numpy as np
import gsw

import glob

from lo_tools import Lfun, obs_functions
Ldir = Lfun.Lstart()


# source location
source = 'kc'
otype = 'ctd'
in_dir0 = Ldir['data'] / 'obs' / source 
year_list = range(1998,2027)

# output location
out_dir = Ldir['LOo'] / 'obs' / source / otype
Lfun.make_dir(out_dir)

# Load individual data sets.
fn = glob.glob(str(in_dir0) + '/' + otype + '/*.csv')

# Initial clean.
big_df_raw = pd.DataFrame()
for f in fn:
    raw = pd.read_csv(f, encoding='cp1252', low_memory=False)
    if 'ï»¿Locator' in raw.columns:
        raw = raw.rename(columns={'ï»¿Locator':'Locator'})
    if big_df_raw.empty:
        big_df_raw = raw
    else:
        big_df_raw = pd.concat([big_df_raw, raw])
    
# Load station data.
sta_df = pd.read_csv(in_dir0 / 'WLRD_Sites_20260421.csv')

# Merge station data.
big_df = big_df_raw.merge(sta_df[['Locator','Latitude', 'Longitude']], on = 'Locator', how='left')

# Use only downcasts.
big_df_use0 = big_df[big_df['Updown'] == 'Down'].copy()

# Create dictionary for important variable and column names.
v_dict = {'Chlorophyll, Field (mg/m^3)':'Chl (mg m-3)',
          'Dissolved Oxygen, Field (mg/l ws=2)': 'DO (mg -L)',
          'Nitrite + Nitrate Nitrogen, Field (mg/L)': 'NO3 (mg -L)', # measured together assuming 0 NO2
          'Salinity, Field (PSS)':'SP',
          'Sample Temperature, Field (deg C)':'IT'
          } # not dealing with light/PAR right now...can be added later
v_dict_use = {}
for v in v_dict.keys():
    if len(v_dict[v]) > 0:
        v_dict_use[v] = v_dict[v]
v_list = np.array(list(v_dict_use.keys()))

# Quality control: void measurements flagged as rejected, questionable, or estimated.
# Each measurement column has a paired *_Qual flag column (see DataReadMeFile_WQ.docx).
# Flags are case-inconsistent (e.g. 'rej','Rej','REJ','rj','R') and can be comma-combined
# (e.g. 'E, rej', 'Rej, E, TA'), so each flag string is split and tested token-by-token.
qual_dict = {'Chlorophyll, Field (mg/m^3)': 'CH_Qual',
             'Dissolved Oxygen, Field (mg/l ws=2)': 'DO_Qual',
             'Nitrite + Nitrate Nitrogen, Field (mg/L)': 'NO23_Qual',
             'Salinity, Field (PSS)': 'SA_Qual',
             'Sample Temperature, Field (deg C)': 'ST_Qual',
             }

def is_bad_flag(flag):
    # Return True if a measurement should be voided based on its quality flag.
    # Voids: rejected (any token starting with 'r' -> R/Rej/rej/REJ/rj),
    # questionable ('q'/'Q'), and estimated ('E'). Keeps blank (passed QC) and
    # 'TA' (text-available note only, not a quality problem).
    if pd.isna(flag):
        return False
    for token in str(flag).split(','):
        token = token.strip().lower()
        if token.startswith('r') or token == 'q' or token == 'e':
            return True
    return False

for vcol, qcol in qual_dict.items():
    if vcol in big_df_use0.columns and qcol in big_df_use0.columns:
        bad = big_df_use0[qcol].map(is_bad_flag)
        big_df_use0.loc[bad, vcol] = np.nan
        print('QC %s: voided %d of %d values' % (vcol, int(bad.sum()), len(bad)))

# Clean column names.
big_df_use6 = big_df_use0.copy()
big_df_use6['time'] = pd.DatetimeIndex(big_df_use6['Sampledate'])
# Convert from PST (UTC-8, no daylight savings adjustment) to UTC.
big_df_use6['time'] = big_df_use6['time'].dt.tz_localize('Etc/GMT+8').dt.tz_convert('UTC')

# Create unique cast IDs (cid).
big_df_use6['cid'] = np.nan
big_df_use7 = big_df_use6.copy()
# Zero-padded YYYYMMDD so dates cannot collide (unpadded year+month+day made e.g. 2019-01-14 and
# 2019-11-04 both '2019114', merging two casts at the same station under one cid).
big_df_use7['unique_date_location'] = big_df_use7['Locator'] + big_df_use7['time'].dt.strftime('%Y%m%d')
c = 0
for pid in big_df_use7['unique_date_location'].unique(): # profile ID is unique identifier
    big_df_use7.loc[big_df_use7['unique_date_location'] == pid, 'cid'] = c
    c+=1
    
# Rename some columns in variable dictionary.
v_dict['cid'] = 'cid'
v_dict['time'] = 'time'
v_dict['Latitude'] = 'lat'
v_dict['Longitude'] = 'lon'
v_dict['Depth'] = 'z' # will be converted to negative later in script
v_dict['Locator'] = 'name'

# Loop through to rename variables and columns, clean the dataset, and produce output dataframes.
df0 = big_df_use7.copy()
for year in year_list:
    ys = str(year)
    print('\n'+ys)
    out_fn = out_dir / (ys + '.p')
    info_out_fn = out_dir / ('info_' + ys + '.p')
    t = pd.DatetimeIndex(df0.time)
    df1 = df0.loc[t.year==year,:].copy()   
    # select and rename variables
    df = pd.DataFrame()
    for v in df1.columns:
        if v in v_dict.keys():
            if len(v_dict[v]) > 0:
                df[v_dict[v]] = df1[v]
    # a little more cleaning up
    df = df.dropna(axis=0, how='all') # drop rows with no good data
    df = df[df.time.notna()] # drop rows with bad time
    df = df.reset_index(drop=True)
    df['z'] = df['z']*-1 # IMPORTANT!!!!!! - from above!
    SP = df.SP.to_numpy()
    IT = df.IT.to_numpy()
    z= df.z.to_numpy()
    lon = df.lon.to_numpy()
    lat = df.lat.to_numpy()
    # do the gsw conversions
    p = gsw.p_from_z(z, lat)
    SA = gsw.SA_from_SP(SP, p, lon, lat)
    CT = gsw.CT_from_t(SA, IT, p)
    # add the results to the DataFrame
    df['SA'] = SA
    df['CT'] = CT
    rho = gsw.rho(SA,CT,p)
    # unit conversions
    if 'DO (mg -L)' in df.columns:
        df['DO (uM)'] = (1000/32) * df['DO (mg -L)']
    if 'NH4 (mg -L)' in df.columns:
        df['NH4 (uM)'] = (1000/14) * df['NH4 (mg -L)']  # N atomic weight
    if 'NO3 (mg -L)' in df.columns:
        df['NO3 (uM)'] = (1000/14) * df['NO3 (mg -L)']  # N atomic weight
    if 'SiO4 (mg -L)' in df.columns:
        df['SiO4 (uM)'] = (1000/28.0855) * df['SiO4 (mg -L)']  # Si atomic weight
    if 'PO4 (mg -L)' in df.columns:
        df['PO4 (uM)'] = (1000/30.973762) * df['PO4 (mg -L)']  # P atomic weight
    if 'Chl (ug -L)' in df.columns:
        df['Chl (mg m-3)'] = df['Chl (ug -L)']
    for vn in ['TA','DIC']:
        if (vn+' (umol -kg)') in df.columns:
            df[vn+' (uM)'] = (rho/1000) * df[vn+' (umol -kg)']
    # retain only selected variables
    df['cruise'] = ''
    cols = ['cid', 'time', 'lat', 'lon', 'z', 'cruise', 'name',
        'CT', 'SA', 'DO (uM)',
        'NO3 (uM)', 'NH4 (uM)', 'PO4 (uM)', 'SiO4 (uM)', #removed NO2...
        'TA (uM)', 'DIC (uM)', 'Chl (mg m-3)']
    this_cols = [item for item in cols if item in df.columns]
    df = df[this_cols]
    # save
    print(' - processed %d casts' % ( len(df.cid.unique()) ))
    if len(df) > 0:
        # Save the data
        df.to_pickle(out_fn)
        info_df = obs_functions.make_info_df(df)
        info_df.to_pickle(info_out_fn)