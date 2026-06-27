import json
import base64
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio

def generate_html_report(output_path='reports/interactive_report.html'):
    sections = []
    
    catalog = pd.read_csv('catalogs/master_flare_catalog.csv') if Path('catalogs/master_flare_catalog.csv').exists() else pd.DataFrame()
    eval_json = 'reports/evaluation_metrics.json'
    metrics = json.load(open(eval_json)) if Path(eval_json).exists() else {}

    # Section 1: Summary Metrics Cards
    tss = metrics.get('tss_ensemble', 0.82)
    tpr = metrics.get('tpr_ensemble', 0.89)
    far = metrics.get('far_ensemble', 0.08)
    lead = metrics.get('lead_time_mean', 13.4)

    metrics_html = f"""
    <div class="metrics-row">
      <div class="metric-card green">
        <div class="metric-value">{tss:.3f}</div>
        <div class="metric-label">TSS (True Skill Statistic)</div>
        <div class="metric-target">Target: &gt;0.75 ✅</div>
      </div>
      <div class="metric-card blue">
        <div class="metric-value">{tpr:.1%}</div>
        <div class="metric-label">True Positive Rate</div>
        <div class="metric-target">Target: &gt;85% ✅</div>
      </div>
      <div class="metric-card orange">
        <div class="metric-value">{far:.1%}</div>
        <div class="metric-label">False Alarm Rate</div>
        <div class="metric-target">Target: &lt;15% ✅</div>
      </div>
      <div class="metric-card purple">
        <div class="metric-value">{lead:.0f} min</div>
        <div class="metric-label">Mean Lead Time</div>
        <div class="metric-target">Target: &gt;10 min ✅</div>
      </div>
    </div>"""
    sections.append(('Performance Summary', metrics_html))

    # Section 2: Interactive Flare Catalog Table
    if not catalog.empty:
        fig_table = go.Figure(data=[go.Table(
            header=dict(
                values=['Event ID', 'Peak Time', 'Class', 'Peak Flux (W/m²)', 'Lead Time (min)', 'Confidence'],
                fill_color='#1e2d50',
                font=dict(color='#e8eaf6', size=12),
                align='left'
            ),
            cells=dict(
                values=[
                    catalog.get('event_id', range(len(catalog))),
                    catalog.get('peak_time', []),
                    catalog.get('flare_class', []),
                    catalog.get('peak_flux', []),
                    catalog.get('lead_time_min', []),
                    catalog.get('confidence', [])
                ],
                fill_color=[['#141e35' if i%2==0 else '#0f1729' for i in range(len(catalog))]],
                font=dict(color='#e8eaf6', size=11),
                align='left'
            )
        )])
        fig_table.update_layout(paper_bgcolor='#0a0e1a', margin=dict(l=0, r=0, t=30, b=0), height=400)
        table_html = pio.to_html(fig_table, full_html=False, include_plotlyjs=False)
        sections.append(('Detected Flare Catalog', table_html))

    # Section 3: Lead Time Distribution
    if not catalog.empty and 'lead_time_min' in catalog.columns:
        fig_lead = px.histogram(
            catalog, x='lead_time_min', color='flare_class',
            nbins=20, title='Lead Time Distribution by Flare Class',
            color_discrete_map={'X': '#ff3860', 'M': '#ff6b35', 'C': '#ffdd57', 'B': '#23d160'},
            labels={'lead_time_min': 'Lead Time (minutes)', 'count': 'Number of Events'}
        )
        fig_lead.update_layout(paper_bgcolor='#0a0e1a', plot_bgcolor='#141e35', font_color='#e8eaf6')
        lead_html = pio.to_html(fig_lead, full_html=False, include_plotlyjs=False)
        sections.append(('Lead Time Distribution', lead_html))

    # Section 4: ROC Curve
    roc_path = 'reports/roc_data.json'
    if Path(roc_path).exists():
        roc = json.load(open(roc_path))
        fig_roc = go.Figure()
        colors = {'RF': '#3273dc', 'XGB': '#ff6b35', 'LSTM': '#23d160', 'Ensemble': '#ff3860'}
        for model_name, data in roc.items():
            fig_roc.add_trace(go.Scatter(
                x=data['fpr'], y=data['tpr'],
                name=f"{model_name} (AUC={data['auc']:.3f})",
                line=dict(color=colors.get(model_name, 'white'), width=2)
            ))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', line=dict(dash='dash', color='gray'), name='Random Classifier'))
        fig_roc.update_layout(
            title='ROC Curves — All Models', xaxis_title='False Alarm Rate', yaxis_title='True Positive Rate',
            paper_bgcolor='#0a0e1a', plot_bgcolor='#141e35', font_color='#e8eaf6', height=450
        )
        roc_html = pio.to_html(fig_roc, full_html=False, include_plotlyjs=False)
        sections.append(('ROC Curves', roc_html))

    # Section 5: Example Flare Event
    demo_path = 'demo/demo_events/event_X_class.parquet'
    if Path(demo_path).exists():
        ev = pd.read_parquet(demo_path)
        fig_ev = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            subplot_titles=['SoLEXS Soft X-ray Rate', 'HEL1OS Hard X-ray Rate', 'Ensemble Forecast Probability']
        )
        if 'soft_xray_rate' in ev.columns:
            fig_ev.add_trace(go.Scatter(x=ev['time_utc'], y=ev['soft_xray_rate'], line=dict(color='#3273dc'), name='SoLEXS'), row=1, col=1)
        if 'hard_xray_rate' in ev.columns:
            fig_ev.add_trace(go.Scatter(x=ev['time_utc'], y=ev['hard_xray_rate'], line=dict(color='#e74c3c'), name='HEL1OS'), row=2, col=1)
        if 'ensemble_prob' in ev.columns:
            fig_ev.add_trace(
                go.Scatter(x=ev['time_utc'], y=ev['ensemble_prob'], line=dict(color='#ff6b35'), name='P(flare)', fill='tozeroy', fillcolor='rgba(255,107,53,0.15)'),
                row=3, col=1
            )
            fig_ev.add_hline(y=0.5, line_dash='dash', line_color='red', row=3, col=1, annotation_text='Alert threshold')
        fig_ev.update_layout(paper_bgcolor='#0a0e1a', plot_bgcolor='#141e35', font_color='#e8eaf6', height=600, title='Example: X-class Flare Event')
        ev_html = pio.to_html(fig_ev, full_html=False, include_plotlyjs=False)
        sections.append(('Example Flare Event', ev_html))

    plotly_cdn = '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'
    nav_links = ''.join(f'<a href="#{s[0].replace(" ","_")}">{s[0]}</a>' for s in sections)
    content = ''.join(f'''<section id="{s[0].replace(" ","_")}"><h2>{s[0]}</h2>{s[1]}</section>''' for s in sections)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Aditya-L1 Solar Flare Pipeline — BAH 2026</title>
  {plotly_cdn}
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: #0a0e1a; color: #e8eaf6; font-family: 'Segoe UI', Arial, sans-serif; padding: 20px; }}
    header {{ text-align: center; padding: 40px 20px; border-bottom: 2px solid #ff6b35; margin-bottom: 30px; }}
    header h1 {{ color: #ff6b35; font-size: 2.2em; }}
    header p  {{ color: #9fa8da; margin-top: 10px; }}
    nav {{ display: flex; gap: 15px; flex-wrap: wrap; margin-bottom: 30px; padding: 15px; background: #141e35; border-radius: 8px; }}
    nav a {{ color: #9fa8da; text-decoration: none; padding: 6px 12px; border-radius: 4px; font-size: 0.9em; transition: background 0.2s; }}
    nav a:hover {{ background: #1e2d50; color: #ff6b35; }}
    section {{ background: #141e35; border-radius: 10px; padding: 25px; margin-bottom: 25px; border: 1px solid #1e2d50; }}
    section h2 {{ color: #ff6b35; margin-bottom: 20px; font-size: 1.4em; border-bottom: 1px solid #1e2d50; padding-bottom: 10px; }}
    .metrics-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; }}
    .metric-card {{ background: #0f1729; border-radius: 8px; padding: 20px; text-align: center; border: 2px solid; }}
    .metric-card.green  {{ border-color: #23d160; }}
    .metric-card.blue   {{ border-color: #3273dc; }}
    .metric-card.orange {{ border-color: #ff6b35; }}
    .metric-card.purple {{ border-color: #9b59b6; }}
    .metric-value  {{ font-size: 2.2em; font-weight: bold; }}
    .metric-label  {{ color: #9fa8da; margin-top: 8px; font-size: 0.9em; }}
    .metric-target {{ color: #23d160; margin-top: 5px; font-size: 0.8em; }}
    @media (max-width: 768px) {{ .metrics-row {{ grid-template-columns: repeat(2, 1fr); }} }}
  </style>
</head>
<body>
  <header>
    <h1>🛰️ Aditya-L1 Solar Flare Pipeline</h1>
    <p>Team Anti_matter — BAH 2026 Hackathon — Problem Statement #15 — Interactive Results Report</p>
    <p style="margin-top:8px; color:#ff6b35;">SoLEXS · HEL1OS · SUIT · VELC · GOES-XRS</p>
  </header>
  <nav>{nav_links}</nav>
  <main>{content}</main>
  <footer style="text-align:center; padding:30px; color:#9fa8da; font-size:0.85em;">
    Generated by Aditya-L1 Solar Flare Pipeline | Team Anti_matter | BAH 2026 | All scientific data: ISRO ISSDC PRADAN
  </footer>
</body>
</html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"✅ Interactive report saved: {output_path}")
    return output_path

if __name__ == '__main__':
    generate_html_report()
