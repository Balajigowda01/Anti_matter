import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objs as go
from dash import dash_table
import pandas as pd
import numpy as np
import os
import sys
import argparse
from datetime import datetime
import json
from pathlib import Path

def ensure_demo_health_file():
    health = {
        'solexs': {'status': 'online', 'color': 'green',
                   'last_valid_utc': datetime.utcnow().isoformat(),
                   'gti_coverage_pct': 94.2, 'snr': 45.3},
        'hel1os': {'status': 'online', 'color': 'green',
                   'last_valid_utc': datetime.utcnow().isoformat(),
                   'gti_coverage_pct': 91.7, 'snr': 38.1},
        'suit':   {'status': 'online', 'color': 'green',
                   'last_valid_utc': datetime.utcnow().isoformat(),
                   'gti_coverage_pct': 88.5, 'snr': 52.4},
        'velc':   {'status': 'online', 'color': 'green',
                   'last_valid_utc': datetime.utcnow().isoformat(),
                   'gti_coverage_pct': 85.3, 'snr': 29.8}
    }
    Path('logs').mkdir(exist_ok=True)
    with open('logs/instrument_health.json', 'w') as f:
        json.dump(health, f, indent=2)

parser = argparse.ArgumentParser()
parser.add_argument('--demo', action='store_true')
parser.add_argument('--event', default='X_class')
args, _ = parser.parse_known_args()

if args.demo:
    ensure_demo_health_file()


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

app = dash.Dash(__name__, title="Solar Flare Nowcasting & Forecasting")

# Inject CSS variables
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --bg-primary: #0a0e1a;
                --bg-secondary: #0f1729;
                --bg-card: #141e35;
                --accent-solar: #ff6b35;
                --accent-hot: #ff3860;
                --accent-warn: #ffdd57;
                --accent-safe: #23d160;
                --accent-blue: #3273dc;
                --text-primary: #e8eaf6;
                --text-secondary: #9fa8da;
                --border: #1e2d50;
            }
            body {
                background-color: var(--bg-primary);
                color: var(--text-primary);
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 10px;
            }
            .card {
                background-color: var(--bg-card);
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 10px;
                margin-bottom: 10px;
            }
            #alert-banner {
                position: fixed;
                top: -100px;
                left: 0;
                width: 100%;
                text-align: center;
                padding: 15px;
                font-size: 24px;
                font-weight: bold;
                color: #fff;
                z-index: 1000;
                transition: top 0.5s ease-in-out;
                box-shadow: 0 4px 6px rgba(0,0,0,0.3);
                cursor: pointer;
            }
            #alert-banner.show {
                top: 0;
            }
            .modal {
                display: none;
                position: fixed;
                z-index: 2000;
                left: 0;
                top: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0,0,0,0.7);
            }
            .modal-content {
                background-color: var(--bg-card);
                margin: 10% auto;
                padding: 20px;
                border: 1px solid var(--border);
                width: 80%;
                border-radius: 8px;
                color: var(--text-primary);
            }
            .close-btn {
                color: var(--text-secondary);
                float: right;
                font-size: 28px;
                font-weight: bold;
                cursor: pointer;
            }
            .close-btn:hover, .close-btn:focus {
                color: var(--text-primary);
                text-decoration: none;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Global state for demo
DEMO_MODE = True
t = np.linspace(-60, 60, 120)
flux = np.exp(-(t/10)**2) * 1e-4
demo_df = pd.DataFrame({
    'time_utc': pd.date_range('2024-01-01', periods=120, freq='1min'),
    'soft_xray_rate': flux * 1e7 + np.random.normal(0, 5e4, 120),
    'hard_xray_rate': flux * 5e6 + np.random.normal(0, 2e4, 120),
    'hr_ratio_accel': np.where((t > -15) & (t < 0), 0.8, 0.1) + np.random.normal(0, 0.05, 120),
    'wavelet_impulsive_ratio': np.where(t > -10, 0.9, 0.2) + np.random.normal(0, 0.05, 120),
    'p10': 1 / (1 + np.exp(-(t+15)/5)),
    'nowcast_prob': 1 / (1 + np.exp(-(t+5)/2)),
    'flare_class': 'X (SYNTHETIC)'
})
current_idx = 0
alert_log_data = []
paused = False
pause_duration = 0
last_flare_info = "Last flare: None"

app.layout = html.Div([
    html.Div(id="alert-banner", children=""),
    dcc.Store(id='alert-store', data=None),
    html.Div(id='audio-trigger', style={'display': 'none'}),
    html.Audio(id='alert-sound', src='/assets/alert.wav'),
    
    # SHAP Modal
    html.Div(id="shap-modal", className="modal", children=[
        html.Div(className="modal-content", children=[
            html.Span("×", id="close-modal", className="close-btn"),
            html.H2("Why did this alert trigger? (SHAP Explanation)"),
            dcc.Loading(dcc.Graph(id="shap-plot"))
        ])
    ]),
    
    # Top Bar
    html.Div(className='card', style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center'}, children=[
        html.Div([
            html.Strong("🛰️ ADITYA-L1 SOLAR MONITOR  "),
            html.Span(id='instrument-status-bar')
        ], style={'flex': 1}),
        html.Div([
            html.Div(id='clock', style={'fontSize': '20px', 'fontWeight': 'bold'}),
            html.Div(id='solar-activity-level', style={'fontSize': '16px', 'color': 'var(--accent-safe)'})
        ], style={'flex': 1, 'textAlign': 'center'}),
        html.Div([
            html.Div(id='last-flare', children="Last flare: M2.3 at 14:32 UTC — 2h 14m ago"),
            html.Div("Today's events: 3 B-class, 1 C-class", style={'color': 'var(--text-secondary)'})
        ], style={'flex': 1, 'textAlign': 'right'})
    ]),
    
    # Health Panel (Collapsible simulation)
    html.Details(className='card', children=[
        html.Summary("Instrument Health Monitor", style={'cursor': 'pointer', 'fontWeight': 'bold', 'color': 'var(--accent-blue)'}),
        html.Div(id='health-panel', style={'marginTop': '10px', 'display': 'flex', 'justifyContent': 'space-around'}, children=[
            html.Div("SoLEXS: 60 samp/min (100% GTI)"),
            html.Div("HEL1OS: 60 samp/min (100% GTI)"),
            html.Div("SUIT: 1 img/min (100%)"),
            html.Div("VELC: OFFLINE", style={'color': 'var(--accent-hot)'})
        ])
    ]),
    
    html.Div([
        # Row 1: X-ray panels
        html.Div([
            html.Div(className='card', children=[
                dcc.Graph(id='solexs-plot', config={'displayModeBar': False, 'responsive': True}, style={'height': '280px'})
            ], style={'width': '50%', 'display': 'inline-block', 'verticalAlign': 'top', 'paddingRight': '8px', 'boxSizing': 'border-box'}),
            html.Div(className='card', children=[
                dcc.Graph(id='hel1os-plot', config={'displayModeBar': False, 'responsive': True}, style={'height': '280px'})
            ], style={'width': '50%', 'display': 'inline-block', 'verticalAlign': 'top', 'paddingLeft': '8px', 'boxSizing': 'border-box'})
        ], style={'width': '100%', 'marginBottom': '15px'}),

        # Row 2: Precursor + Probability
        html.Div([
            html.Div(className='card', children=[
                dcc.Graph(id='precursor-plot', config={'displayModeBar': False, 'responsive': True}, style={'height': '280px'})
            ], style={'width': '50%', 'display': 'inline-block', 'verticalAlign': 'top', 'paddingRight': '8px', 'boxSizing': 'border-box'}),
            html.Div(className='card', children=[
                dcc.Graph(id='forecast-plot', config={'displayModeBar': False, 'responsive': True}, style={'height': '280px'})
            ], style={'width': '50%', 'display': 'inline-block', 'verticalAlign': 'top', 'paddingLeft': '8px', 'boxSizing': 'border-box'})
        ], style={'width': '100%', 'marginBottom': '15px'}),

        # Row 3: Alert log
        html.Div([
            html.Div(className='card', children=[
                html.Div([
                    html.Div([
                        html.H4("Alert Log", style={'color': '#e8eaf6', 'margin': '0', 'fontSize': '1.1em'}),
                        html.Button("Explain Last Alert", id='btn-explain-alert', style={'backgroundColor': '#3273dc', 'color': 'white', 'border': 'none', 'borderRadius': '4px', 'padding': '5px 12px', 'cursor': 'pointer', 'fontSize': '0.85em'})
                    ], style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center', 'marginBottom': '10px', 'padding': '0 5px'}),
                    html.Div(id='alert-log-table')
                ])
            ], style={'width': '100%', 'display': 'inline-block', 'verticalAlign': 'top', 'boxSizing': 'border-box'})
        ], style={'width': '100%'})
    ], style={'padding': '10px 15px', 'backgroundColor': '#0a0e1a', 'minHeight': '100vh'}),
    dcc.Interval(id='interval-1s', interval=1000, n_intervals=0)
])

# Audio trigger
app.clientside_callback(
    """
    function(data) { 
        if(data && data.play) {
            var audio = document.getElementById('alert-sound');
            if(audio) audio.play();
            var banner = document.getElementById('alert-banner');
            if(banner) {
                banner.className = 'show';
                banner.style.backgroundColor = data.color;
                banner.innerText = data.text;
                setTimeout(function() { banner.className = ''; }, 10000);
            }
        }
        return ""; 
    }
    """,
    Output('audio-trigger', 'children'),
    Input('alert-store', 'data')
)

@app.callback(Output('clock', 'children'), Input('interval-1s', 'n_intervals'))
def update_clock(n):
    return datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')

@app.callback(
    [Output('shap-modal', 'style'), Output('shap-plot', 'figure')],
    [Input('btn-explain-alert', 'n_clicks'), Input('close-modal', 'n_clicks')],
    [State('alert-store', 'data')]
)
def toggle_modal(btn_open, btn_close, alert_data):
    ctx = dash.callback_context
    if not ctx.triggered:
        return {'display': 'none'}, go.Figure()
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'close-modal':
        return {'display': 'none'}, go.Figure()
        
    if button_id == 'btn-explain-alert':
        # Generate dummy SHAP plot for now since model may not be loaded
        features = ['hr_ratio_accel', 'wavelet_impulsive_ratio', 'soft_xray_rate', 'hard_xray_rate', 'suit_total_flux']
        sv = [0.4, 0.3, 0.2, 0.1, -0.05]
        
        # If we had actual data/model:
        # sv = cached_explainer.shap_values(feature_df.iloc[[alert_data['index']]])[1][0]
        
        sorted_idx = np.argsort(np.abs(sv))
        fig = go.Figure(go.Bar(
            x=[sv[i] for i in sorted_idx],
            y=[features[i] for i in sorted_idx],
            orientation='h',
            marker_color=['#ff6b35' if sv[i] > 0 else '#3273dc' for i in sorted_idx]
        ))
        fig.update_layout(
            title="Features driving the alert (Green=For Flare, Blue=Against)",
            paper_bgcolor='#0a0e1a',
            plot_bgcolor='#141e35',
            font=dict(color='#e8eaf6'),
            height=400,
            xaxis=dict(title="SHAP Value")
        )
        return {'display': 'block'}, fig
        
    return {'display': 'none'}, go.Figure()

def render_alert_log(alert_log_data):
    if not alert_log_data:
        return html.Div("No alerts yet.", style={'color': '#9fa8da', 'padding': '10px', 'fontSize': '0.9em'})
    
    header = html.Tr([
        html.Th("Time (UTC)", style={'width': '160px', 'minWidth': '160px', 'color': '#ff6b35', 'padding': '6px 8px', 'borderBottom': '1px solid #1e2d50', 'fontSize': '0.85em', 'whiteSpace': 'nowrap'}),
        html.Th("Class", style={'width': '100px', 'minWidth': '100px', 'color': '#ff6b35', 'padding': '6px 8px', 'borderBottom': '1px solid #1e2d50', 'fontSize': '0.85em'}),
        html.Th("Type", style={'width': '90px', 'minWidth': '90px', 'color': '#ff6b35', 'padding': '6px 8px', 'borderBottom': '1px solid #1e2d50', 'fontSize': '0.85em'}),
        html.Th("Conf.", style={'width': '60px', 'minWidth': '60px', 'color': '#ff6b35', 'padding': '6px 8px', 'borderBottom': '1px solid #1e2d50', 'fontSize': '0.85em'}),
    ], style={'backgroundColor': '#1e2d50'})
    
    rows = []
    for i, entry in enumerate(alert_log_data[:20]):
        flare_class = str(entry.get('class', '?'))
        class_colors = {'X': '#ff3860', 'M': '#ff6b35', 'C': '#ffdd57', 'B': '#23d160'}
        cls_color = class_colors.get(flare_class.split()[0] if flare_class else '?', '#9fa8da')
        
        msg = entry.get('message', '')
        alert_type = 'FORECAST' if 'FORECAST' in msg else 'NOWCAST'
        type_icon = '⚠️' if alert_type == 'FORECAST' else '⚡'
        confidence = 0.95
        conf_str = f"{confidence*100:.0f}%" if confidence else "—"
        bg_color = '#141e35' if i % 2 == 0 else '#0f1729'
        
        row = html.Tr([
            html.Td(str(entry.get('time', ''))[:19], style={'padding': '5px 8px', 'fontSize': '0.8em', 'color': '#9fa8da', 'whiteSpace': 'nowrap', 'fontFamily': 'monospace'}),
            html.Td(flare_class, style={'padding': '5px 8px', 'fontSize': '0.85em', 'color': cls_color, 'fontWeight': 'bold'}),
            html.Td(f"{type_icon} {alert_type}", style={'padding': '5px 8px', 'fontSize': '0.78em', 'color': '#e8eaf6', 'whiteSpace': 'nowrap'}),
            html.Td(conf_str, style={'padding': '5px 8px', 'fontSize': '0.82em', 'color': '#23d160', 'textAlign': 'center'}),
        ], style={'backgroundColor': bg_color, 'borderBottom': '1px solid #1e2d50'})
        rows.append(row)
        
    return html.Div([
        html.Table(
            [html.Thead(header), html.Tbody(rows)],
            style={'width': '100%', 'borderCollapse': 'collapse', 'tableLayout': 'fixed'}
        )
    ], style={'overflowY': 'auto', 'overflowX': 'hidden', 'maxHeight': '300px', 'border': '1px solid #1e2d50', 'borderRadius': '6px'})

@app.callback(
    [Output('solexs-plot', 'figure'), Output('hel1os-plot', 'figure'),
     Output('precursor-plot', 'figure'), Output('forecast-plot', 'figure'),
     Output('solar-activity-level', 'children'), Output('solar-activity-level', 'style'),
     Output('alert-log-table', 'children'), Output('alert-store', 'data'), Output('last-flare', 'children')],
    [Input('interval-1s', 'n_intervals')]
)
def update_metrics(n):
    global current_idx, DEMO_MODE, alert_log_data, paused, pause_duration, last_flare_info
    
    global demo_df
    
    if paused:
        pause_duration -= 1
        if pause_duration <= 0:
            paused = False
    if current_idx < len(demo_df) - 1 and not paused:
        current_idx += 1
        
    df_slice = demo_df.iloc[:current_idx+1]
    current_row = df_slice.iloc[-1]
    
    forecast_prob = current_row.get('p10', 0)
    nowcast_prob = current_row.get('nowcast_prob', 0)
    flare_class = current_row.get('flare_class', 'A')
    time_str = str(current_row['time_utc']).split('.')[0]
    
    act_level = "QUIET"
    act_color = "var(--accent-safe)"
    alert_trigger = None
    
    if forecast_prob > 0.75 and 'forecast_alerted' not in current_row:
        paused = True
        pause_duration = 5
        demo_df.at[current_idx, 'forecast_alerted'] = True
        msg = f"⚡ FORECAST TRIGGERED — {flare_class} class"
        alert_log_data.insert(0, {'time': time_str, 'class': flare_class, 'message': msg})
        alert_trigger = {'play': True, 'color': 'var(--accent-warn)', 'text': f"⚡ FORECAST ALERT — {flare_class} CLASS — CONFIDENCE: {int(forecast_prob*100)}% — LEAD TIME: ~10 MIN"}
        act_level = "ACTIVE"
        act_color = "var(--accent-warn)"
        
    if nowcast_prob > 0.75 and 'nowcast_alerted' not in current_row:
        paused = True
        pause_duration = 5
        demo_df.at[current_idx, 'nowcast_alerted'] = True
        msg = f"✅ FLARE CONFIRMED — {flare_class} class"
        alert_log_data.insert(0, {'time': time_str, 'class': flare_class, 'message': msg})
        alert_trigger = {'play': True, 'color': 'var(--accent-hot)', 'text': f"✅ FLARE CONFIRMED — {flare_class} CLASS PEAKING"}
        last_flare_info = f"Last flare: {flare_class} at {time_str} UTC"
        act_level = "STORM"
        act_color = "var(--accent-hot)"
        
    layout_dark = dict(
        plot_bgcolor='#141e35', paper_bgcolor='#141e35',
        font=dict(color='#e8eaf6'), margin=dict(l=30, r=10, t=30, b=30), height=200,
        xaxis=dict(showgrid=True, gridcolor='#1e2d50'), yaxis=dict(showgrid=True, gridcolor='#1e2d50')
    )
        
    fig_solexs = go.Figure(go.Scatter(x=df_slice['time_utc'], y=df_slice.get('soft_xray_rate', []), line=dict(color='#3273dc')))
    fig_solexs.update_layout(title="SoLEXS Soft X-ray", **layout_dark)
    fig_solexs.update_yaxes(rangemode='nonnegative', type='log', title_text='Rate (counts/s)')
    
    fig_hel1os = go.Figure(go.Scatter(x=df_slice['time_utc'], y=df_slice.get('hard_xray_rate', []), line=dict(color='#ff6b35')))
    fig_hel1os.update_layout(title="HEL1OS Hard X-ray", **layout_dark)
    fig_hel1os.update_yaxes(rangemode='nonnegative', type='log', title_text='Rate (counts/s)')
    
    fig_prec = go.Figure()
    if 'hr_ratio_accel' in df_slice.columns:
        fig_prec.add_trace(go.Scatter(x=df_slice['time_utc'], y=df_slice['hr_ratio_accel'], name='HR Accel', line=dict(color='#ff3860')))
    if 'wavelet_impulsive_ratio' in df_slice.columns:
        fig_prec.add_trace(go.Scatter(x=df_slice['time_utc'], y=df_slice['wavelet_impulsive_ratio'], name='Wavelet', line=dict(color='#23d160')))
    fig_prec.update_layout(title="Precursor Signals", **layout_dark)
    
    fig_forecast = go.Figure()
    if 'p10' in df_slice.columns:
        fig_forecast.add_trace(go.Scatter(x=df_slice['time_utc'], y=df_slice['p10'], name='Forecast', line=dict(color='#ffdd57')))
    if 'nowcast_prob' in df_slice.columns:
        fig_forecast.add_trace(go.Scatter(x=df_slice['time_utc'], y=df_slice['nowcast_prob'], name='Nowcast', line=dict(color='#ff3860')))
    fig_forecast.add_hline(y=0.75, line_dash="dash", line_color="white")
    fig_forecast.update_layout(title="Probability Curves", **layout_dark)
    fig_forecast.update_yaxes(range=[0, 1.05])
    
    if nowcast_prob > 0.75:
        act_level = "STORM"
        act_color = "var(--accent-hot)"
    elif forecast_prob > 0.75:
        act_level = "ACTIVE"
        act_color = "var(--accent-warn)"
        
    return fig_solexs, fig_hel1os, fig_prec, fig_forecast, f"Status: {act_level}", {'fontSize': '16px', 'color': act_color}, render_alert_log(alert_log_data), alert_trigger, last_flare_info

@app.callback(
    Output('instrument-status-bar', 'children'),
    Input('interval-1s', 'n_intervals')
)
def update_instrument_status(n):
    health_path = Path('logs/instrument_health.json')
    if not health_path.exists():
        instruments = ['solexs', 'hel1os', 'suit', 'velc']
        health = {i: {'color': 'gray'} for i in instruments}
    else:
        with open(health_path) as f:
            health = json.load(f)
    
    color_map = {'green': '#23d160', 'red': '#ff3860', 'yellow':'#ffdd57', 'gray': '#9fa8da'}
    dots = []
    for inst in ['solexs', 'hel1os', 'suit', 'velc']:
        info  = health.get(inst, {})
        color = color_map.get(info.get('color', 'gray'), '#9fa8da')
        label = inst.upper()
        dots.append(
            html.Span([
                html.Span('●', style={'color': color, 'fontSize': '1.2em', 'marginRight': '3px'}),
                html.Span(f'[{label}]', style={'color': '#9fa8da', 'fontSize': '0.85em', 'marginRight': '10px'})
            ])
        )
    return dots

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help="Run in demo mode")
    parser.add_argument('--event', type=str, default="X_class", help="Event class (X_class, M_class, etc.)")
    args = parser.parse_args()
    
    if args.demo:
        DEMO_MODE = True

        event_path = Path(f"demo/demo_events/event_{args.event}.parquet")
        if event_path.exists():
            demo_df = pd.read_parquet(event_path)
            if 'p10' not in demo_df.columns:
                demo_df['p10'] = np.linspace(0, 0.9, len(demo_df))
            if 'nowcast_prob' not in demo_df.columns:
                demo_df['nowcast_prob'] = np.where(demo_df['p10'] > 0.8, 0.9, 0.1)
            print(f"Loaded demo event {args.event} with {len(demo_df)} rows")
        else:
            print(f"Warning: Demo file {event_path} not found. Generating synthetic event inline.")
            # Create fallback using new synthetic methods to fix bugs if file missing
            try:
                from demo.demo_runner import DemoRunner
                runner = DemoRunner()
                demo_df = runner._create_pure_synthetic(args.event.split('_')[0])
            except Exception as e:
                print("Fallback generation failed:", e)
                demo_df = pd.DataFrame()

    app.run(debug=False, port=8050)



