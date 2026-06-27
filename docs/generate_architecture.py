import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def draw_box(ax, center, text, width=2.5, height=1, color='lightblue'):
    x = center[0] - width / 2
    y = center[1] - height / 2
    rect = patches.Rectangle((x, y), width, height, linewidth=2, edgecolor='black', facecolor=color)
    ax.add_patch(rect)
    ax.text(center[0], center[1], text, horizontalalignment='center', verticalalignment='center', fontsize=12, fontweight='bold')

def draw_arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=2))

def generate_architecture():
    os.makedirs("docs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')
    
    # Coordinates (x, y)
    row_y = [8, 6, 4, 2, 0]
    
    # Row 1 (Data Sources) - Blue
    data_nodes = [
        ((2, row_y[0]), "SoLEXS\n.lc.gz"),
        ((5, row_y[0]), "HEL1OS\n.fits"),
        ((8, row_y[0]), "SUIT\n.fits"),
        ((11, row_y[0]), "VELC\n.fits"),
        ((14, row_y[0]), "GOES\nAPI")
    ]
    for pos, txt in data_nodes:
        draw_box(ax, pos, txt, color='lightblue')
        
    # Row 2 (Ingestion) - Green
    ingest_nodes = [
        ((2, row_y[1]), "solexs_reader"),
        ((5, row_y[1]), "hel1os_reader"),
        ((8, row_y[1]), "suit_reader"),
        ((11, row_y[1]), "velc_reader"),
        ((14, row_y[1]), "ground_truth\n_builder")
    ]
    for pos, txt in ingest_nodes:
        draw_box(ax, pos, txt, color='lightgreen')
        
    # Connect Row 1 -> Row 2
    for i in range(5):
        draw_arrow(ax, (data_nodes[i][0][0], data_nodes[i][0][1]-0.5), (ingest_nodes[i][0][0], ingest_nodes[i][0][1]+0.5))
        
    # Row 3 (Processing) - Green
    proc_nodes = [
        ((5, row_y[2]), "preprocessing.py"),
        ((8, row_y[2]), "image_preprocessing.py"),
        ((11, row_y[2]), "feature_engineering.py")
    ]
    for pos, txt in proc_nodes:
        draw_box(ax, pos, txt, color='lightgreen', width=3)
        
    # Connect Row 2 -> Row 3
    for i in range(4):
        draw_arrow(ax, (ingest_nodes[i][0][0], ingest_nodes[i][0][1]-0.5), (5, row_y[2]+0.5)) # everything into preprocessing
    draw_arrow(ax, (5, row_y[2]-0.5), (11, row_y[2]+0.5)) # prep to feature eng
    draw_arrow(ax, (8, row_y[2]-0.5), (11, row_y[2]+0.5)) # img prep to feature eng
    draw_arrow(ax, (14, row_y[1]-0.5), (11, row_y[2]+0.5)) # GT to feature eng
    
    # Row 4 (Models) - Orange
    model_nodes = [
        ((3, row_y[3]), "Threshold\nDetector"),
        ((6, row_y[3]), "Random\nForest"),
        ((9, row_y[3]), "XGBoost"),
        ((12, row_y[3]), "BiLSTM\n+Attention")
    ]
    for pos, txt in model_nodes:
        draw_box(ax, pos, txt, color='orange')
        draw_arrow(ax, (11, row_y[2]-0.5), (pos[0], pos[1]+0.5)) # Features to all models
        
    draw_box(ax, (8, row_y[3]-1.5), "Weighted Ensemble", color='orange', width=4)
    for pos, txt in model_nodes:
        draw_arrow(ax, (pos[0], pos[1]-0.5), (8, row_y[3]-1))
        
    # Row 5 (Outputs) - Red
    out_nodes = [
        ((3, row_y[4]), "Master\nCatalog CSV"),
        ((7, row_y[4]), "Alert Log"),
        ((11, row_y[4]), "Dashboard"),
        ((14, row_y[4]), "Evaluation\nPDF")
    ]
    for pos, txt in out_nodes:
        draw_box(ax, pos, txt, color='salmon')
        draw_arrow(ax, (8, row_y[3]-2), (pos[0], pos[1]+0.5))
        
    plt.title("Aditya-L1 Solar Flare Pipeline Architecture", fontsize=20, fontweight='bold', pad=20)
    
    out_path = "docs/architecture.pdf"
    plt.savefig(out_path, bbox_inches='tight')
    print(f"Generated architecture diagram at {out_path}")

if __name__ == "__main__":
    generate_architecture()
