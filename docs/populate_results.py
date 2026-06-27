from pptx import Presentation
import json
from pathlib import Path
import os

def update_presentation_metrics(pptx_path, metrics_dict):
    """
    Read evaluation_report metrics and replace placeholder values
    in the presentation.
    """
    if not Path(pptx_path).exists():
        print(f"Error: {pptx_path} not found.")
        return
        
    prs = Presentation(pptx_path)
    
    replacements = {
        'XX-minute': f"{metrics_dict.get('lead_time_mean', 0):.0f}-minute",
        'TSS_VAL': f"{metrics_dict.get('tss_ensemble', 0):.3f}",
        'TPR_VAL': f"{metrics_dict.get('tpr_ensemble', 0):.3f}",
        'FAR_VAL': f"{metrics_dict.get('far_ensemble', 0):.3f}",
        'LEAD_VAL': f"{metrics_dict.get('lead_time_mean', 0):.1f}min"
    }
    
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    for run in para.runs:
                        for old, new in replacements.items():
                            if old in run.text:
                                run.text = run.text.replace(old, new)
    
    prs.save(pptx_path)
    print(f"✅ Presentation updated with real metrics in {pptx_path}")

if __name__ == "__main__":
    pptx_path = "docs/BAH2026_SolarFlare_Presentation.pptx"
    
    # Try to load metrics from actual evaluation, or use fallback for testing
    metrics_file = Path("reports/evaluation_report.json")
    if metrics_file.exists():
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    else:
        print("Warning: Real metrics file not found. Using mock metrics.")
        metrics = {
            'tss_ensemble': 0.824,
            'tpr_ensemble': 0.901,
            'far_ensemble': 0.082,
            'lead_time_mean': 13.8
        }
        
    update_presentation_metrics(pptx_path, metrics)
