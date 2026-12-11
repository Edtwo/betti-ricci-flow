import os
import json
import matplotlib.pyplot as plt
import numpy as np

# Publication-grade styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'figure.dpi': 300,
    'lines.linewidth': 1.8,
    'lines.markersize': 5,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--'
})

def generate_all_plots(results_path: str = "results/benchmark_results.json", out_dir: str = "figures"):
    os.makedirs(out_dir, exist_ok=True)
    with open(results_path, "r") as f:
        data = json.load(f)

    # -------------------------------------------------------------
    # 2-PANEL PUBLICATION SUMMARY FIGURE (fig_results.pdf)
    # -------------------------------------------------------------
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.3))
    
    # --- PANEL (a): Effective Resistance Across Ablation Modes ---
    complexes = ['Barbell_Complex', 'Ring_of_Cliques', 'Tree_Cycle']
    comp_labels = ['Barbell', 'Ring-of-Cliques', 'Tree-Cycle']
    modes = ['init', 'random_surgery', 'weight_only', 'surgery_only', 'full']
    mode_labels = ['Initial', 'Random Surg.', 'Weights-Only', 'Surgery-Only', 'BP-CFRF (Full)']
    mode_colors = ['#7f8c8d', '#e67e22', '#f39c12', '#2980b9', '#27ae60']
    
    x = np.arange(len(complexes))
    bar_width = 0.15
    for idx, (m, lbl, col) in enumerate(zip(modes, mode_labels, mode_colors)):
        vals = []
        for c in complexes:
            if m == 'init':
                vals.append(data[c]['init']['r_eff_total'])
            else:
                vals.append(data[c]['ablations'][m]['r_eff_total'])
        ax_a.bar(x + (idx - 2) * bar_width, vals, bar_width, label=lbl, color=col, alpha=0.9, edgecolor='black', linewidth=0.5)
        
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(comp_labels, fontsize=8.5)
    ax_a.set_ylabel(r'Total Effective Resistance $R_{\mathrm{tot}}$', fontsize=9)
    ax_a.set_title(r'(a) Effective Resistance Dissipation', fontsize=9.5, fontweight='bold')
    ax_a.legend(loc='upper right', frameon=True, fontsize=6.8, ncol=1)
    ax_a.tick_params(axis='both', which='major', labelsize=8)

    # --- PANEL (b): Hodge Spectral Gap Expansion ---
    gap_init = [data[c]['init']['hodge_gap'] for c in complexes]
    gap_rand = [data[c]['ablations']['random_surgery']['hodge_gap'] for c in complexes]
    gap_wt = [data[c]['ablations']['weight_only']['hodge_gap'] for c in complexes]
    gap_surg = [data[c]['ablations']['surgery_only']['hodge_gap'] for c in complexes]
    gap_full = [data[c]['ablations']['full']['hodge_gap'] for c in complexes]
    
    for idx, (vals, lbl, col) in enumerate(zip(
        [gap_init, gap_rand, gap_wt, gap_surg, gap_full],
        mode_labels,
        mode_colors
    )):
        ax_b.bar(x + (idx - 2) * bar_width, vals, bar_width, label=lbl, color=col, alpha=0.9, edgecolor='black', linewidth=0.5)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(comp_labels, fontsize=8.5)
    ax_b.set_ylabel(r'Hodge Spectral Gap $\lambda_1(\Delta_1)$', fontsize=9)
    ax_b.set_title(r'(b) Hodge 1-Laplacian Spectral Gap', fontsize=9.5, fontweight='bold')
    ax_b.legend(loc='upper left', frameon=True, fontsize=6.8, ncol=1)
    ax_b.tick_params(axis='both', which='major', labelsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_results.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, "fig_results.png"), bbox_inches='tight')
    plt.close()
    print("[SUCCESS] Publication figure generated successfully in figures/")

if __name__ == '__main__':
    generate_all_plots()

