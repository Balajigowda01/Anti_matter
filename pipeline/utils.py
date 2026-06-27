import astropy.time as atime

# Aditya-L1 mission reference epoch
AL1_EPOCH_UTC = "2023-09-02T00:00:00"
AL1_EPOCH_UNIX = atime.Time(AL1_EPOCH_UTC, format='isot', scale='utc').unix

def convert_to_utc(time_array, format_hint=None):
    """
    Robustly convert any time format to UTC timestamps.
    Tries formats in order of likelihood for Aditya-L1 data.
    """
    if format_hint == 'mission_elapsed':
        return AL1_EPOCH_UNIX + time_array
    
    if format_hint == 'mjd':
        return atime.Time(time_array, format='mjd', scale='utc').unix
    
    # Auto-detect: try each format
    for fmt in ['unix', 'mjd', 'cxcsec', 'gps']:
        try:
            t = atime.Time(time_array[0], format=fmt, scale='utc')
            # Sanity check: result should be between 2023 and 2026
            if 1.69e9 < t.unix < 1.80e9:
                return atime.Time(time_array, format=fmt, scale='utc').unix
        except Exception:
            continue
    
    raise ValueError(f"Cannot determine time format. First value: {time_array[0]}")
