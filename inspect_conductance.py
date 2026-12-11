import numpy as np
from src.cell_complex import create_barbell_complex, create_ring_of_cliques_complex, create_tree_cycle_complex
from src.ricci_flow import betti_preserving_ricci_flow
from src.curvature import compute_forman_ricci_curvature
from src.metrics import compute_effective_resistance, compute_hodge_spectral_gap

def inspect_weights():
    benchmarks = {
        'Barbell': create_barbell_complex(clique_size=6, bridge_length=4),
        'Ring-of-Cliques': create_ring_of_cliques_complex(num_cliques=5, clique_size=5),
        'Tree-Cycle': create_tree_cycle_complex(depth=3, branching=2)
    }

    print("=== TOTAL CONDUCTANCE (SUM W_E) ANALYSIS ===")
    for name, comp in benchmarks.items():
        sum_init = np.sum(comp.edge_weights)
        print(f"\n--- {name} ---")
        print(f"Initial: edges={comp.num_edges}, sum_w={sum_init:.2f}, mean_w={np.mean(comp.edge_weights):.2f}")
        
        for mode in ['surgery_only', 'weight_only', 'random_surgery', 'full']:
            rewired, _ = betti_preserving_ricci_flow(comp, iterations=4, curvature_threshold=-1.0, mode=mode, seed=42)
            sum_fin = np.sum(rewired.edge_weights)
            mean_fin = np.mean(rewired.edge_weights)
            min_w = np.min(rewired.edge_weights)
            max_w = np.max(rewired.edge_weights)
            print(f"[{mode:14s}] sum_w={sum_fin:.2f} (change: {sum_fin - sum_init:+.2f}), mean_w={mean_fin:.2f}, range=[{min_w:.2f}, {max_w:.2f}]")

if __name__ == '__main__':
    inspect_weights()
