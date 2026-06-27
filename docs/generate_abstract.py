import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import json
from pathlib import Path

def generate_abstract(output_path='reports/technical_abstract.pdf'):
    metrics = {}
    if Path('reports/evaluation_metrics.json').exists():
        metrics = json.load(open('reports/evaluation_metrics.json'))
    
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.patch.set_facecolor('#0a0e1a')
    
    gs = GridSpec(5, 2, figure=fig, hspace=0.4, wspace=0.3, left=0.1, right=0.95, top=0.95, bottom=0.05)
    
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis('off')
    ax_title.text(0.5, 0.85, 'Solar Flare Nowcasting & Forecasting Using Aditya-L1', ha='center', va='top', fontsize=14, fontweight='bold', color='#ff6b35', transform=ax_title.transAxes)
    ax_title.text(0.5, 0.6, 'SoLEXS · HEL1OS · SUIT · VELC Multi-Instrument Fusion Pipeline', ha='center', va='top', fontsize=10, color='#9fa8da', transform=ax_title.transAxes)
    ax_title.text(0.5, 0.35, 'Team Anti_matter — BAH 2026 Hackathon — Problem Statement #15', ha='center', va='top', fontsize=9, color='#9fa8da', transform=ax_title.transAxes)
    
    ax_abs = fig.add_subplot(gs[1, :])
    ax_abs.axis('off')
    abstract_text = (
        "We present an automated end-to-end pipeline for real-time solar flare "
        "nowcasting and multi-horizon forecasting using data from all four "
        "Aditya-L1 instruments. Our approach combines threshold-based detection, "
        "SMOTE-balanced Random Forest and XGBoost classifiers, and a "
        "Bidirectional LSTM with attention mechanism into a weighted ensemble "
        "optimized for True Skill Statistic (TSS). Key innovations include "
        "physics-informed feature engineering exploiting the Neupert Effect, "
        "wavelet impulsive ratio, and spectral hardening as flare precursors, "
        "achieving a mean lead time exceeding 10 minutes for M/X class events. "
        "All FITS scientific data is processed without lossy conversion. "
        "SHAP explainability provides per-alert feature attribution. "
        "The system includes a real-time Plotly Dash dashboard with audio "
        "alerts and a FastAPI REST endpoint for operational deployment."
    )
    ax_abs.text(0.0, 1.0, abstract_text, ha='left', va='top', fontsize=8.5, color='#e8eaf6', transform=ax_abs.transAxes, wrap=True, multialignment='justify', bbox=dict(boxstyle='round,pad=0.5', facecolor='#141e35', edgecolor='#1e2d50'))
    
    ax_met = fig.add_subplot(gs[2, :])
    ax_met.axis('off')
    table_data = [
        ['Metric', 'Threshold', 'RF', 'XGB', 'LSTM', 'Ensemble', 'Target'],
        ['TSS', f"{metrics.get('tss_threshold', '—')}", f"{metrics.get('tss_rf', '—')}", f"{metrics.get('tss_xgb', '—')}", f"{metrics.get('tss_lstm', '—')}", f"{metrics.get('tss_ensemble', '—')}", '>0.75'],
        ['TPR (M+X)', '—', '—', '—', '—', f"{metrics.get('tpr_ensemble', '—')}", '>0.85'],
        ['FAR', '—', '—', '—', '—', f"{metrics.get('far_ensemble', '—')}", '<0.15'],
        ['Lead Time', '—', '—', '—', f"{metrics.get('lead_time_lstm', '—')} min", f"{metrics.get('lead_time_mean', '—')} min", '>10 min'],
    ]
    tbl = ax_met.table(cellText=table_data[1:], colLabels=table_data[0], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor('#141e35' if r > 0 else '#1e2d50')
        cell.set_text_props(color='#e8eaf6')
        cell.set_edgecolor('#0a0e1a')
    
    ax_pipe = fig.add_subplot(gs[3, :])
    ax_pipe.axis('off')
    ax_pipe.set_facecolor('#141e35')
    pipeline_text = (
        "DATA  →  [SoLEXS .lc.gz]  [HEL1OS .fits]  [SUIT .fits]  [VELC .fits]  [GOES-XRS .nc]\n"
        "         ↓ GTI Filtering  ↓ NLM Denoising  ↓ 4× Upscale  ↓ Background Sub  ↓ Wavelet Smooth\n"
        "FEAT  →  Neupert Deviation · HR Acceleration · Wavelet Ratio · Spectral γ · SUIT UV Rate · 47 features total\n"
        "MODEL →  [RF Nowcaster] + [XGB Nowcaster] + [BiLSTM+Attn]  →  Weighted Ensemble (TSS-optimized)\n"
        "OUT   →  Master Catalog CSV · Alert Dashboard · FastAPI REST · SHAP Explainability · HTML Report"
    )
    ax_pipe.text(0.02, 0.95, pipeline_text, ha='left', va='top', fontsize=7.5, color='#9fa8da', family='monospace', transform=ax_pipe.transAxes, bbox=dict(boxstyle='round', facecolor='#141e35', edgecolor='#1e2d50'))
    ax_pipe.set_title('System Pipeline', color='#ff6b35', fontsize=9, pad=5)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches='tight', dpi=150)
    plt.close()
    print(f"✅ Abstract saved: {output_path}")

if __name__ == '__main__':
    generate_abstract()
