import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, ArrowStyle
import matplotlib.lines as mlines
import numpy as np
from matplotlib.patches import BoxStyle
import matplotlib.patheffects as path_effects

# Set style
plt.style.use('default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
plt.rcParams['font.size'] = 9
plt.rcParams['axes.linewidth'] = 0.8

def create_flow_diagram():
    """Create the Data Flow Diagram PNG"""
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 14))
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 21)
    ax.set_facecolor('#f8f9fa')
    ax.axis('off')
    
    # Title
    ax.text(5, 20.2, 'SYSTEM DATA FLOW DIAGRAM — Customer/Patient Segmentation System', 
            ha='center', va='center', fontsize=13, fontweight='bold', color='#1a1a2e')
    ax.text(5, 19.5, '23CSE301 Lab Session 02 | [CO1][BTL3]', 
            ha='center', va='center', fontsize=10, style='italic', color='#4a4a6a')
    
    # Box definitions: (x, y, width, height, title, subtitle, color)
    boxes = [
        (2.0, 17.0, 6.0, 1.0, 'RAW DATA INPUT', 'Excel / CSV / Database feed', '#e8f4f8'),
        (2.0, 15.0, 6.0, 1.2, 'DATA LOADING & VALIDATION', 'Load worksheet, Check schema, Flag bad rows', '#d4e9f7'),
        (2.0, 13.0, 6.0, 1.2, 'MISSING VALUE IMPUTATION (A8)', 'Mean / Median / Mode imputation', '#c5e1f5'),
        (2.0, 11.0, 6.0, 1.2, 'ENCODING & PREPROCESSING', 'Binary, Nominal (OHE), Ordinal (Label)', '#b5d9f2'),
        (2.0, 9.0, 6.0, 1.2, 'NORMALIZATION / SCALING (A9)', 'Min-Max [0,1] or Z-Score standard', '#a5d0f0'),
        (2.0, 7.0, 6.0, 1.2, 'SIMILARITY SCORING ENGINE', 'Jaccard, SMC, Cosine (A5/A6)', '#95c8ed'),
        (2.0, 5.0, 6.0, 1.2, 'SEGMENTATION / CLASSIFICATION', 'Heatmap (A7), Logistic Regression', '#85bfeb'),
        (2.0, 3.0, 6.0, 1.2, 'OUTPUT & REPORTING', 'Segment labels, Heatmap, Statistics', '#75b6e8'),
    ]
    
    # Draw boxes with gradient-like colors
    for x, y, w, h, title, subtitle, color in boxes:
        # Box shadow
        shadow = Rectangle((x+0.05, y-0.05), w, h, facecolor='#d0d0d0', alpha=0.3, 
                          edgecolor='none', zorder=1)
        ax.add_patch(shadow)
        
        # Main box
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
                           facecolor=color, edgecolor='#2c5f8a', linewidth=1.8,
                           zorder=2)
        ax.add_patch(box)
        
        # Title text
        ax.text(x + w/2, y + h*0.7, title, ha='center', va='center', 
                fontsize=10, fontweight='bold', color='#1a1a2e', zorder=3)
        
        # Subtitle text
        ax.text(x + w/2, y + h*0.3, subtitle, ha='center', va='center',
                fontsize=7.5, color='#2c3e50', zorder=3)
    
    # Arrows between boxes
    arrow_y_positions = [16.2, 14.2, 12.2, 10.2, 8.2, 6.2, 4.2]
    for y in arrow_y_positions:
        arrow = FancyArrowPatch((5, y+0.5), (5, y-0.3), 
                                arrowstyle='->,head_width=0.5,head_length=0.4',
                                color='#2c5f8a', linewidth=2, zorder=4)
        ax.add_patch(arrow)
    
    # Side note boxes
    notes = [
        (8.5, 13.2, 1.0, 'Median for outliers', '#fff3cd'),
        (8.5, 11.2, 1.0, 'No print in functions', '#d1ecf1'),
        (8.5, 9.2, 1.0, 'Z-Score recommended', '#d4edda'),
        (8.5, 7.2, 0.8, 'JC for sparse data', '#f8d7da'),
    ]
    
    for x, y, h, text, color in notes:
        # Note box
        note = FancyBboxPatch((x, y), 1.6, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                             facecolor=color, edgecolor='#856404', linewidth=0.8,
                             linestyle='--', zorder=2)
        ax.add_patch(note)
        ax.text(x + 0.8, y + h/2, text, ha='center', va='center',
                fontsize=6.5, color='#856404', zorder=3, fontweight='bold')
        
        # Small connector
        ax.plot([8.0, 8.5], [y + h/2, y + h/2], 'b--', linewidth=0.8, alpha=0.5, zorder=1)
    
    # Legend
    legend_x, legend_y = 0.5, 3.5
    ax.text(legend_x, legend_y + 0.8, 'LEGEND:', fontweight='bold', fontsize=8, color='#1a1a2e')
    
    legend_items = [
        ('#e8f4f8', 'Data Processing Stage'),
        ('#fff3cd', 'Important Note'),
        ('->', 'Data Flow Direction'),
    ]
    
    for i, (color, label) in enumerate(legend_items):
        y_pos = legend_y - i * 0.4
        if color == '->':
            ax.plot([legend_x, legend_x + 0.8], [y_pos, y_pos], 'b-', linewidth=2)
            ax.plot([legend_x + 0.7, legend_x + 0.8], [y_pos, y_pos], 'b-', 
                    marker='>', markersize=8, markevery=[1])
        else:
            rect = Rectangle((legend_x, y_pos-0.1), 0.6, 0.25, 
                           facecolor=color, edgecolor='#2c5f8a', linewidth=1)
            ax.add_patch(rect)
        ax.text(legend_x + 1.0, y_pos, label, fontsize=7, va='center', color='#2c3e50')
    
    plt.tight_layout()
    plt.savefig('flow_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("✅ Flow diagram saved as 'flow_diagram.png'")

def create_architecture_diagram():
    """Create the Architecture Diagram PNG"""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 16))
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-0.5, 24)
    ax.set_facecolor('#f8f9fa')
    ax.axis('off')
    
    # Title
    ax.text(6, 23.2, 'SYSTEM ARCHITECTURE — Customer/Patient Segmentation System', 
            ha='center', va='center', fontsize=13, fontweight='bold', color='#1a1a2e')
    ax.text(6, 22.5, '23CSE301 Lab Session 02 | [CO1][BTL3]', 
            ha='center', va='center', fontsize=10, style='italic', color='#4a4a6a')
    
    # Layer 1: Data Ingestion
    ax.text(1.0, 21.0, 'LAYER 1: DATA INGESTION', fontweight='bold', fontsize=10, color='#1a1a2e')
    box1 = FancyBboxPatch((1.0, 19.0), 10.0, 1.5, boxstyle="round,pad=0.08,rounding_size=0.1",
                         facecolor='#d4edda', edgecolor='#28a745', linewidth=2)
    ax.add_patch(box1)
    ax.text(6.0, 20.2, 'Data Sources: Excel, CSV, Database', ha='center', va='center', 
            fontsize=9, fontweight='bold')
    ax.text(6.0, 19.7, 'Components: pandas.read_excel(), Schema Validator', ha='center', va='center',
            fontsize=8, color='#2c3e50')
    ax.text(6.0, 19.3, 'Output: Raw DataFrame', ha='center', va='center',
            fontsize=8, style='italic', color='#6c757d')
    
    # Arrow 1
    arrow1 = FancyArrowPatch((6, 19.0), (6, 18.0), arrowstyle='->,head_width=0.5,head_length=0.4',
                            color='#28a745', linewidth=2)
    ax.add_patch(arrow1)
    
    # Layer 2: Preprocessing
    ax.text(1.0, 17.5, 'LAYER 2: PREPROCESSING PIPELINE', fontweight='bold', fontsize=10, color='#1a1a2e')
    box2 = FancyBboxPatch((1.0, 15.0), 10.0, 2.0, boxstyle="round,pad=0.08,rounding_size=0.1",
                         facecolor='#cce5ff', edgecolor='#0056b3', linewidth=2)
    ax.add_patch(box2)
    
    # Sub-boxes for preprocessing
    sub_boxes = [
        (1.5, 15.5, 2.8, 0.9, 'A: Missing Handler', 'detect_missing(), impute_*()', '#e1f0ff'),
        (4.5, 15.5, 2.8, 0.9, 'B: Encoder', 'binary/label/one_hot', '#e1f0ff'),
        (7.5, 15.5, 2.8, 0.9, 'C: Scaler', 'min_max, z_score', '#e1f0ff'),
    ]
    
    for x, y, w, h, title, desc, color in sub_boxes:
        sub = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                            facecolor=color, edgecolor='#0056b3', linewidth=1)
        ax.add_patch(sub)
        ax.text(x + w/2, y + h*0.65, title, ha='center', va='center', fontsize=8, fontweight='bold')
        ax.text(x + w/2, y + h*0.30, desc, ha='center', va='center', fontsize=7, color='#2c3e50')
    
    ax.text(6.0, 15.1, 'Output: Clean numeric matrix', ha='center', va='center',
            fontsize=8, style='italic', color='#6c757d')
    
    # Arrow 2
    arrow2 = FancyArrowPatch((6, 15.0), (6, 14.0), arrowstyle='->,head_width=0.5,head_length=0.4',
                            color='#0056b3', linewidth=2)
    ax.add_patch(arrow2)
    
    # Layer 3: Feature Engineering
    ax.text(1.0, 13.5, 'LAYER 3: FEATURE ENGINEERING', fontweight='bold', fontsize=10, color='#1a1a2e')
    box3 = FancyBboxPatch((1.0, 11.2), 10.0, 1.8, boxstyle="round,pad=0.08,rounding_size=0.1",
                         facecolor='#fff3cd', edgecolor='#856404', linewidth=2)
    ax.add_patch(box3)
    ax.text(6.0, 12.6, 'Matrix Builder: Feature Matrix X, Output Vector y', ha='center', va='center', fontsize=8)
    ax.text(6.0, 12.2, 'Dimensionality: Rank computation, Vector space study', ha='center', va='center', fontsize=8)
    ax.text(6.0, 11.8, 'Pseudo-Inverse: numpy.linalg.pinv(), Cost vector c', ha='center', va='center', fontsize=8)
    ax.text(6.0, 11.4, 'Output: Feature matrix, Rank, Cost vector', ha='center', va='center',
            fontsize=8, style='italic', color='#6c757d')
    
    # Arrow 3
    arrow3 = FancyArrowPatch((6, 11.2), (6, 10.2), arrowstyle='->,head_width=0.5,head_length=0.4',
                            color='#856404', linewidth=2)
    ax.add_patch(arrow3)
    
    # Layer 4: Similarity Engine
    ax.text(1.0, 9.7, 'LAYER 4: SIMILARITY ENGINE', fontweight='bold', fontsize=10, color='#1a1a2e')
    box4 = FancyBboxPatch((1.0, 7.5), 10.0, 1.7, boxstyle="round,pad=0.08,rounding_size=0.1",
                         facecolor='#f8d7da', edgecolor='#721c24', linewidth=2)
    ax.add_patch(box4)
    ax.text(6.0, 8.9, 'Binary Extractor | Similarity: Jaccard, SMC, Cosine (A5/A6)', 
            ha='center', va='center', fontsize=8)
    ax.text(6.0, 8.5, 'Matrix Builder: n x n similarity grid', ha='center', va='center', fontsize=8)
    ax.text(6.0, 8.1, 'Visualizer: seaborn heatmap (A7)', ha='center', va='center', fontsize=8)
    ax.text(6.0, 7.7, 'Output: Similarity matrices, Heatmap', ha='center', va='center',
            fontsize=8, style='italic', color='#6c757d')
    
    # Arrow 4
    arrow4 = FancyArrowPatch((6, 7.5), (6, 6.5), arrowstyle='->,head_width=0.5,head_length=0.4',
                            color='#721c24', linewidth=2)
    ax.add_patch(arrow4)
    
    # Layer 5: Classification
    ax.text(1.0, 6.0, 'LAYER 5: CLASSIFICATION ENGINE', fontweight='bold', fontsize=10, color='#1a1a2e')
    box5 = FancyBboxPatch((1.0, 4.0), 10.0, 1.7, boxstyle="round,pad=0.08,rounding_size=0.1",
                         facecolor='#d1ecf1', edgecolor='#0c5460', linewidth=2)
    ax.add_patch(box5)
    ax.text(6.0, 5.4, 'Label: RICH/POOR threshold (A2)', ha='center', va='center', fontsize=8)
    ax.text(6.0, 5.0, 'Model: LogisticRegression(), train_test_split()', ha='center', va='center', fontsize=8)
    ax.text(6.0, 4.6, 'Evaluator: accuracy, confusion_matrix, classification_report', ha='center', va='center', fontsize=8)
    ax.text(6.0, 4.2, 'Output: Class predictions, Performance metrics', ha='center', va='center',
            fontsize=8, style='italic', color='#6c757d')
    
    # Arrow 5
    arrow5 = FancyArrowPatch((6, 4.0), (6, 3.0), arrowstyle='->,head_width=0.5,head_length=0.4',
                            color='#0c5460', linewidth=2)
    ax.add_patch(arrow5)
    
    # Layer 6: Output
    ax.text(1.0, 2.5, 'LAYER 6: OUTPUT / REPORTING LAYER', fontweight='bold', fontsize=10, color='#1a1a2e')
    box6 = FancyBboxPatch((1.0, 1.0), 10.0, 1.4, boxstyle="round,pad=0.08,rounding_size=0.1",
                         facecolor='#e8d5b7', edgecolor='#6c4a1e', linewidth=2)
    ax.add_patch(box6)
    ax.text(6.0, 1.9, 'Outputs: Segment labels, Heatmap, Scatter plots', ha='center', va='center', fontsize=8)
    ax.text(6.0, 1.5, 'Classification report, Statistical summary', ha='center', va='center', fontsize=8)
    ax.text(6.0, 1.2, 'Saved to: outputs/ directory', ha='center', va='center',
            fontsize=8, style='italic', color='#6c757d')
    
    # Module map on right side
    ax.text(11.5, 21.0, 'MODULE MAP', fontweight='bold', fontsize=9, color='#1a1a2e', rotation=90, ha='center')
    
    modules = [
        ('main.py', '#f8f9fa'),
        ('purchase.py (A1,A2)', '#d4edda'),
        ('stock.py (A3)', '#cce5ff'),
        ('thyroid.py (A4)', '#fff3cd'),
        ('similarity.py (A5-A7)', '#f8d7da'),
        ('preprocessing.py (A8,A9)', '#d1ecf1'),
        ('optional.py (O1-O3)', '#e8d5b7'),
    ]
    
    for i, (mod, color) in enumerate(modules):
        y_pos = 20.0 - i * 1.9
        mod_box = FancyBboxPatch((11.0, y_pos), 1.2, 0.5, 
                                boxstyle="round,pad=0.03,rounding_size=0.05",
                                facecolor=color, edgecolor='#6c757d', linewidth=0.8)
        ax.add_patch(mod_box)
        ax.text(11.6, y_pos + 0.25, mod, ha='center', va='center', fontsize=6, fontweight='bold' if i==0 else 'normal')
    
    # Notes about code quality
    note_x, note_y = 1.0, -0.5
    ax.text(note_x, note_y + 0.5, 'CODE QUALITY NOTES:', fontweight='bold', fontsize=8, color='#1a1a2e')
    ax.text(note_x, note_y + 0.2, '✓ Zero print statements (all output in main.py)', fontsize=7, color='#2c3e50')
    ax.text(note_x + 4.5, note_y + 0.2, '✓ Fully documented with docstrings', fontsize=7, color='#2c3e50')
    ax.text(note_x, note_y - 0.1, '✓ No global state / Returns values cleanly', fontsize=7, color='#2c3e50')
    
    plt.tight_layout()
    plt.savefig('architecture_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("✅ Architecture diagram saved as 'architecture_diagram.png'")

if __name__ == "__main__":
    create_flow_diagram()
    create_architecture_diagram()
    print("\n✅ Both diagrams created successfully!")
    print("   - flow_diagram.png")
    print("   - architecture_diagram.png")