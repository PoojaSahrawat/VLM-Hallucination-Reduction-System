import matplotlib.pyplot as plt
import numpy as np
import json
import os

from config import OUTPUT_DIR, CMCS_THRESHOLD, CONFIDENCE_THRESHOLD

def generate_dashboard():
    print("Creating Summary Dashboard...")
    try:
        with open(os.path.join(OUTPUT_DIR, "evaluation_results.json")) as f: eval_res = json.load(f)
    except: eval_res = []
    try:
        with open(os.path.join(OUTPUT_DIR, "chair_results.json")) as f: chair_res = json.load(f)
    except: chair_res = {"CHAIR_s": 0, "CHAIR_i": 0}
    try:
        with open(os.path.join(OUTPUT_DIR, "pope_results.json")) as f: pope_res = json.load(f)
    except: pope_res = {"random": {"F1":0}, "popular": {"F1":0}, "adversarial": {"F1":0}}

    fig = plt.figure(figsize=(16, 12))
    plt.style.use('ggplot')
    fig.suptitle('Multi-Agent VLM Hallucination Reduction System - Performance Dashboard', fontsize=20, y=0.95, fontweight='bold')

    # 1. CHAIR Metrics Bar Chart
    ax1 = plt.subplot(2, 2, 1)
    labels = ['CHAIR_s (Sentence)', 'CHAIR_i (Instance)']
    values = [chair_res.get('CHAIR_s', 0)*100, chair_res.get('CHAIR_i', 0)*100]
    bars = ax1.bar(labels, values, color=['#e74c3c', '#e67e22'], width=0.5)
    ax1.set_ylim(0, max(max(values)*1.2, 20))
    ax1.set_ylabel('Hallucination Rate (%)', fontweight='bold')
    ax1.set_title('CHAIR Metrics (Lower is Better)', fontsize=14, fontweight='bold')
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

    # 2. POPE F1 Score across Strategies
    ax2 = plt.subplot(2, 2, 2)
    strategies = ['random', 'popular', 'adversarial']
    f1_scores = [pope_res.get(s, {}).get('F1', 0)*100 for s in strategies]
    bars = ax2.bar([s.capitalize() for s in strategies], f1_scores, color='#3498db', width=0.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel('F1 Score (%)', fontweight='bold')
    ax2.set_title('POPE F1 Scores by Strategy (Higher is Better)', fontsize=14, fontweight='bold')
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

    # 3. Confidence vs CMCS Score Scatter
    ax3 = plt.subplot(2, 2, 3)
    if eval_res:
        confs = [r.get('confidence', 0) for r in eval_res]
        cmcs = [r.get('cmcs', 0) for r in eval_res]
        hal_flags = [len(r.get('hallucinated', [])) > 0 for r in eval_res]
        
        colors = ['red' if h else 'green' for h in hal_flags]
        sizes = [100 for _ in eval_res]
        
        scatter = ax3.scatter(confs, cmcs, c=colors, s=sizes, alpha=0.7, edgecolors='k')
        ax3.set_xlabel('Confidence Score', fontweight='bold')
        ax3.set_ylabel('CMCS Core', fontweight='bold')
        ax3.set_title('Confidence vs CMCS (Red = Has Hallucination)', fontsize=14, fontweight='bold')
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.grid(True, linestyle='--', alpha=0.6)
        ax3.axhline(y=CMCS_THRESHOLD, color='b', linestyle=':', label='CMCS Threshold')
        ax3.axvline(x=CONFIDENCE_THRESHOLD, color='navy', linestyle=':', label='Conf Threshold')
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, "No evaluation data available", ha='center', va='center')

    # 4. Grounding Accuracy Distribution
    ax4 = plt.subplot(2, 2, 4)
    if eval_res:
        accuracies = []
        for r in eval_res:
            v = len(r.get('verified', []))
            h = len(r.get('hallucinated', []))
            if (v+h) > 0:
                accuracies.append(v / (v+h) * 100)
                
        if accuracies:
            ax4.hist(accuracies, bins=10, range=(0, 100), color='#2ecc71', edgecolor='black', alpha=0.7)
            ax4.set_xlabel('Grounding Accuracy (%)', fontweight='bold')
            ax4.set_ylabel('Image Count', fontweight='bold')
            ax4.set_title('Grounding Accuracy Distribution', fontsize=14, fontweight='bold')
            ax4.axvline(np.mean(accuracies), color='darkgreen', linestyle='dashed', linewidth=2, label=f'Mean: {np.mean(accuracies):.1f}%')
            ax4.legend()
    else:
        ax4.text(0.5, 0.5, "No accuracy data available", ha='center', va='center')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = os.path.join(OUTPUT_DIR, "final_dashboard.png")
    plt.savefig(out_path, dpi=150)
    print(f"Dashboard saved to {out_path}")

if __name__ == "__main__":
    generate_dashboard()
