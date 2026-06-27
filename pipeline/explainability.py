import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
import joblib
import pandas as pd
import numpy as np
import shap
from pathlib import Path

def explain_nowcasting_model(model_path, feature_matrix_path, output_dir='reports/explainability/'):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    model = joblib.load(model_path)
    df = pd.read_parquet(feature_matrix_path)
    
    feature_cols = [c for c in df.columns if c not in [
        'time_utc', 'nowcast_label', 'forecast_label_5', 'forecast_label_10',
        'forecast_label_15', 'forecast_label_30', 'flare_class', 'peak_flux_goes'
    ]]
    X = df[feature_cols].fillna(0)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values
    
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(sv, X, plot_type='violin', max_display=20, show=False)
    plt.title('SHAP Feature Importance — RF Nowcaster', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}shap_global_importance.pdf', bbox_inches='tight')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(sv, X, plot_type='bar', max_display=15, show=False)
    plt.title('Top 15 Features by Mean |SHAP Value|', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}shap_bar_chart.pdf', bbox_inches='tight')
    plt.close()
    
    return explainer, sv, X

def explain_specific_alert(explainer, X, feature_cols, alert_time_index, goes_event, output_dir='reports/explainability/'):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    sv_single = explainer.shap_values(X.iloc[[alert_time_index]])
    sv = sv_single[1] if isinstance(sv_single, list) else sv_single
    
    explanation = shap.Explanation(
        values=sv[0],
        base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
        data=X.iloc[alert_time_index].values,
        feature_names=feature_cols
    )
    
    fig, ax = plt.subplots(figsize=(14, 8))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    
    flare_class = goes_event.get('goes_class', 'Unknown')
    peak_time = goes_event.get('peak_time', 'Unknown')
    plt.title(f'Why did the model trigger?\nFlare: {flare_class} | Peak: {peak_time}', fontsize=12)
    plt.tight_layout()
    
    fname = f"{output_dir}shap_waterfall_{flare_class}_{alert_time_index}.pdf"
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    
    feature_importance = list(zip(feature_cols, sv[0]))
    feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f"\nTop 5 features driving alert {alert_time_index}:")
    for fname_feat, shap_val in feature_importance[:5]:
        direction = "↑ increases" if shap_val > 0 else "↓ decreases"
        print(f"  {fname_feat:35s}: {shap_val:+.4f} ({direction} flare prob)")

def explain_lstm_model(model_path, X_sequence, alert_index, feature_names, output_dir='reports/explainability/'):
    import torch
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    model = torch.load(model_path, map_location='cpu')
    model.eval()
    
    background = torch.FloatTensor(X_sequence[:min(100, len(X_sequence))])
    alert_sample = torch.FloatTensor(X_sequence[[alert_index]])
    
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(alert_sample)
    
    sv_summed = np.abs(shap_values[0]).mean(axis=0)
    
    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(sv_summed.T, aspect='auto', cmap='hot', interpolation='nearest')
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names, fontsize=7)
    ax.set_xlabel('Time steps before alert (minutes)')
    ax.set_title('LSTM: Which features matter, when?')
    plt.colorbar(im, ax=ax, label='|SHAP value|')
    plt.tight_layout()
    plt.savefig(f'{output_dir}lstm_shap_heatmap.pdf', bbox_inches='tight')
    plt.close()
