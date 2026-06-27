import requests
import netCDF4
import pandas as pd
from pathlib import Path
import os
import argparse

def fetch_goes_xrs_data(start_date, end_date):
    """
    Download GOES-16 XRS 1-minute averaged data.
    """
    base_url = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science"
    
    dates = pd.date_range(start_date, end_date, freq='D')
    all_data = []
    
    for date in dates:
        url = f"{base_url}/{date.year}/{date.month:02d}/sci_xrsf-l2-avg1m_g16_d{date.strftime('%Y%m%d')}_v2-2-0.nc"
        
        local_path = Path(f"data/raw/goes/goes16_{date.strftime('%Y%m%d')}.nc")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not local_path.exists():
            try:
                print(f"Downloading GOES: {url}")
                r = requests.get(url, timeout=60, stream=True)
                if r.status_code == 200:
                    with open(local_path, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                    print(f"Downloaded: {local_path.name}")
                else:
                    print(f"Not found: {date.date()} (HTTP {r.status_code})")
                    continue
            except Exception as e:
                print(f"Failed {date.date()}: {e}")
                continue
        
        try:
            with netCDF4.Dataset(local_path) as nc:
                time_var = nc.variables['time'][:]
                xrsa = nc.variables['xrsa_flux'][:]
                xrsb = nc.variables['xrsb_flux'][:]
                
                time_units = nc.variables['time'].units
                times = netCDF4.num2date(time_var, time_units)
                
                df = pd.DataFrame({
                    'time_utc': pd.to_datetime([str(t) for t in times]),
                    'goes_xrsa': xrsa,
                    'goes_xrsb': xrsb
                })
                all_data.append(df)
        except Exception as e:
            print(f"Parse error {local_path.name}: {e}")
    
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined.sort_values('time_utc', inplace=True)
        
        out_path = Path('data/processed/goes_xrs.parquet')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out_path)
        print(f"Saved GOES XRS: {len(combined):,} rows")
        return combined
    return None

def fetch_sdo_aia_data(target_date_str, email="your@email.com"):
    """
    Download a sample SDO/AIA 131A image for the given date.
    Uses SunPy Fido or drms. For hackathon, downloading one context image per event is best.
    We will use sunpy to keep it robust.
    """
    try:
        from sunpy.net import Fido, attrs as a
        import astropy.units as u
        
        print(f"Querying SDO/AIA data for {target_date_str}...")
        
        t_start = pd.to_datetime(target_date_str)
        t_end = t_start + pd.Timedelta(minutes=5)
        
        # We query AIA 131 Angstrom (sensitive to flaring plasma)
        res = Fido.search(a.Time(t_start, t_end), 
                          a.Instrument.aia, 
                          a.Wavelength(131 * u.angstrom))
        
        if len(res) == 0 or len(res[0]) == 0:
            print("No SDO/AIA data found for this time window.")
            return False
            
        print(f"Found {len(res[0])} files. Downloading the first one for context...")
        
        out_dir = Path("data/raw/sdo")
        out_dir.mkdir(parents=True, exist_ok=True)
        
        files = Fido.fetch(res[0, 0], path=str(out_dir))
        
        if files and len(files) > 0:
            print(f"✅ Flawlessly downloaded SDO/AIA image to: {files[0]}")
            return True
        else:
            print("Download failed.")
            return False
            
    except ImportError:
        print("Required libraries (sunpy) not found. Please 'pip install sunpy'.")
        return False
    except Exception as e:
        print(f"Failed to fetch SDO data: {e}")
        return False

def add_goes_features(feature_df, goes_df):
    """
    Merge GOES XRS data into feature matrix.
    """
    goes_resampled = goes_df.set_index('time_utc').resample('1min').mean()
    
    feature_df = feature_df.merge(
        goes_resampled[['goes_xrsa', 'goes_xrsb']],
        left_on='time_utc', right_index=True, how='left'
    )
    
    feature_df['goes_hardness_ratio'] = feature_df['goes_xrsa'] / (feature_df['goes_xrsb'] + 1e-15)
    
    if 'soft_xray_rate' in feature_df.columns:
        feature_df['solexs_goes_ratio'] = feature_df['soft_xray_rate'] / (feature_df['goes_xrsb'] + 1e-15)
        
    return feature_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-goes', action='store_true')
    parser.add_argument('--download-sdo', action='store_true')
    parser.add_argument('--start', type=str, default='2024-05-10')
    parser.add_argument('--end', type=str, default='2024-05-10')
    parser.add_argument('--email', type=str, default='team@hackathon.com', help='Email for SDO JSOC')
    
    args = parser.parse_args()
    
    if args.download_goes:
        fetch_goes_xrs_data(args.start, args.end)
        
    if args.download_sdo:
        fetch_sdo_aia_data(args.start, args.email)
        
    if not args.download_goes and not args.download_sdo:
        parser.print_help()
