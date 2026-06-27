import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import numpy as np
import pandas as pd
import argparse

def plot_overview(solexs_df, hel1os_df, suit_df, velc_df, goes_events, output_path):
    """
    4-panel overview of one day of data.
    """
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(4, 1, hspace=0.05)
    
    # Panel 1: SoLEXS soft X-ray (log scale)
    ax1 = fig.add_subplot(gs[0])
    ax1.semilogy(solexs_df['time_utc'], solexs_df['soft_xray_rate'], color='#3498db', linewidth=0.8, label='SoLEXS')
    if 'background' in solexs_df.columns:
        ax1.semilogy(solexs_df['time_utc'], solexs_df['background'], color='gray', linewidth=0.5, linestyle='--', label='Background B(t)')
    
    # Mark GOES flare events
    for _, ev in goes_events.iterrows():
        ax1.axvline(ev['peak_time'], color='red', alpha=0.7, linewidth=1.5)
        ax1.text(ev['peak_time'], ax1.get_ylim()[1] * 0.8, ev['goes_class'], fontsize=8, color='red', rotation=90)
    
    ax1.set_ylabel('SoLEXS Rate\n(counts/s)', fontsize=9)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_xticklabels([])
    
    # Panel 2: HEL1OS hard X-ray
    ax2 = fig.add_subplot(gs[1])
    ax2.semilogy(hel1os_df['time_utc'], hel1os_df['hard_xray_rate'], color='#e74c3c', linewidth=0.8, label='HEL1OS')
    ax2.set_ylabel('HEL1OS Rate\n(counts/s)', fontsize=9)
    ax2.set_xticklabels([])
    
    # Panel 3: Hardness Ratio (key precursor)
    ax3 = fig.add_subplot(gs[2])
    hr = hel1os_df['hard_xray_rate'] / (solexs_df['soft_xray_rate'] + 1e-10)
    ax3.plot(solexs_df['time_utc'], hr, color='#f39c12', linewidth=0.8, label='H/S Ratio')
    ax3.set_ylabel('Hardness Ratio\nH/S', fontsize=9)
    ax3.set_xticklabels([])
    
    # Panel 4: SUIT UV flux
    ax4 = fig.add_subplot(gs[3])
    ax4.plot(suit_df['time_utc'], suit_df['suit_total_flux'] if 'suit_total_flux' in suit_df.columns else suit_df['total_flux'], color='#9b59b6', linewidth=0.8, label='SUIT UV')
    ax4.set_ylabel('SUIT UV Flux\n(DN/s)', fontsize=9)
    ax4.set_xlabel('UTC Time', fontsize=9)
    
    plt.suptitle('Aditya-L1 Multi-Instrument Overview — EDA', fontsize=14, fontweight='bold')
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved overview: {output_path}")

def plot_flare_zoom(solexs_df, hel1os_df, goes_event, window_minutes=60, output_dir='reports/eda'):
    """
    Zoom into ±30 minutes around each flare peak.
    """
    peak = goes_event['peak_time']
    mask = ((solexs_df['time_utc'] >= peak - pd.Timedelta(minutes=30)) & 
            (solexs_df['time_utc'] <= peak + pd.Timedelta(minutes=30)))
    
    if not mask.any():
        return
        
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    
    axes[0].plot(solexs_df[mask]['time_utc'], solexs_df[mask]['soft_xray_rate'], label='SoLEXS Soft X-ray')
    axes[0].axvline(peak, color='red', label=f"GOES Peak: {goes_event['goes_class']}")
    axes[0].legend()
    
    # Hard X-ray
    mask_h = ((hel1os_df['time_utc'] >= peak - pd.Timedelta(minutes=30)) & 
              (hel1os_df['time_utc'] <= peak + pd.Timedelta(minutes=30)))
    if mask_h.any():
        axes[1].plot(hel1os_df[mask_h]['time_utc'], hel1os_df[mask_h]['hard_xray_rate'], color='red', label='HEL1OS Hard X-ray')
        axes[1].axvline(peak, color='red', alpha=0.5)
        hard_peak_idx = hel1os_df[mask_h]['hard_xray_rate'].idxmax()
        if pd.notna(hard_peak_idx):
            hard_peak_time = hel1os_df.loc[hard_peak_idx, 'time_utc']
            lead_seconds = (peak - hard_peak_time).total_seconds()
            axes[1].axvline(hard_peak_time, color='orange', label=f'Hard peak (lead: {lead_seconds/60:.1f} min)')
        axes[1].legend()
    
    flare_class = goes_event['goes_class']
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fname = f"{output_dir}/eda_flare_{flare_class}_{peak.strftime('%Y%m%d_%H%M')}.pdf"
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"Saved flare zoom: {fname}")

def generate_eda_statistics(feature_df, output_path):
    """
    Compute and save statistical summary of the feature matrix.
    """
    stats = {}
    
    for col in ['nowcast_label', 'forecast_label_5', 'forecast_label_10', 'forecast_label_30']:
        if col in feature_df.columns:
            n_pos = feature_df[col].sum()
            n_total = len(feature_df)
            stats[col] = {
                'n_positive': int(n_pos),
                'n_negative': int(n_total - n_pos),
                'imbalance_ratio': f"1:{int((n_total-n_pos)/max(n_pos,1))}"
            }
    
    nan_pct = feature_df.isnull().mean() * 100
    inf_count = np.isinf(feature_df.select_dtypes(include=np.number)).sum()
    
    print("\n" + "="*60)
    print("EDA STATISTICAL REPORT")
    print("="*60)
    print(f"Total time bins: {len(feature_df):,}")
    if 'time_utc' in feature_df.columns:
        print(f"Date range: {feature_df['time_utc'].min()} → {feature_df['time_utc'].max()}")
    print(f"\nClass Balance:")
    for col, s in stats.items():
        print(f"  {col}: {s['n_positive']} events (ratio {s['imbalance_ratio']})")
    print(f"\nData Quality:")
    print(f"  Features with >5% NaN: {(nan_pct > 5).sum()} / {len(nan_pct)}")
    print(f"  Features with Inf values: {(inf_count > 0).sum()}")
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stats).to_csv(output_path)
    print(f"Saved statistics to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, help='Date to run EDA on (YYYY-MM-DD)')
    args = parser.parse_args()
    
    print("EDA scripts initialized. Note: requires actual data DataFrames to be passed to functions in a real run.")
    # Example usage would load data and call these functions.
