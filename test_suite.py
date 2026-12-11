import os
import json
import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List, Tuple

from src.cell_complex import (
    CellComplex, 
    create_barbell_complex, 
    create_ring_of_cliques_complex, 
    create_tree_cycle_complex
)
from src.curvature import compute_forman_ricci_curvature, compute_cell_curvatures
from src.ricci_flow import ContinuousRicciFlow, betti_preserving_ricci_flow
from src.models import GCN, GAT, GIN, CellularNeuralNetwork
from src.metrics import (
    compute_effective_resistance, 
    compute_hodge_spectral_gap, 
    compute_jacobian_sensitivity
)

def test_mathematical_invariants():
    """Verify boundary nilpotency, exact ground-truth Forman curvature, and surgery Betti invariance."""
    # 1. Boundary Operator Nilpotency: ∂_1 ∘ ∂_2 = 0
    bb = create_barbell_complex(clique_size=6, bridge_length=4)
    diff = np.max(np.abs(bb.B1 @ bb.B2))
    assert diff < 1e-12, f"Boundary operator nilpotency failed: {diff}"
    
    # 2. Betti Number Exactness
    b0_init, b1_init = bb.compute_betti_numbers()
    assert b0_init == 1, f"Expected 1 connected component, got {b0_init}"
    assert b1_init == 0, f"Expected 0 1-cycles, got {b1_init}"
    
    # 3. Ground-Truth Curvature Validation
    # On Barbell with unit weights, bridge edge joins deg 6 to deg 2 with 0 triangles: 4 - 6 - 2 = -4.00
    curvs_bb = compute_forman_ricci_curvature(bb)
    min_curv_bb = float(np.min(curvs_bb))
    assert abs(min_curv_bb - (-4.00)) < 1e-6, f"Expected Barbell min curvature -4.00, got {min_curv_bb}"
    
    # On Tree-Cycle, internal-internal edge joins deg 3 to deg 3 with 0 triangles: 4 - 3 - 3 = -2.00
    tc = create_tree_cycle_complex(depth=3, branching=2)
    curvs_tc = compute_forman_ricci_curvature(tc)
    min_curv_tc = float(np.min(curvs_tc))
    assert abs(min_curv_tc - (-2.00)) < 1e-6, f"Expected Tree-Cycle min curvature -2.00, got {min_curv_tc}"
    
    # 4. Homology Invariance across all modes
    for mode in ['full', 'surgery_only', 'random_surgery']:
        rewired_bb, history = betti_preserving_ricci_flow(bb, iterations=4, curvature_threshold=-1.0, mode=mode)
        b0_final, b1_final = rewired_bb.compute_betti_numbers()
        assert b0_final == b0_init, f"[{mode}] β_0 mutated: {b0_init} -> {b0_final}"
        assert b1_final == b1_init, f"[{mode}] β_1 mutated: {b1_init} -> {b1_final}"

def test_effective_resistance_and_spectral_gap():
    """Verify Rayleigh monotonicity under surgery and Hodge spectral gap expansion."""
    bb = create_barbell_complex(clique_size=6, bridge_length=4)
    _, r_init = compute_effective_resistance(bb)
    gap_init = compute_hodge_spectral_gap(bb)
    
    # Surgery-only must strictly decrease effective resistance by Rayleigh monotonicity
    rewired_surg, _ = betti_preserving_ricci_flow(bb, iterations=4, curvature_threshold=-1.0, mode='surgery_only')
    _, r_surg = compute_effective_resistance(rewired_surg)
    gap_surg = compute_hodge_spectral_gap(rewired_surg)
    
    assert r_surg < r_init, f"Surgery effective resistance did not decrease: {r_init} -> {r_surg}"
    assert gap_surg > gap_init, f"Surgery Hodge gap did not expand: {gap_init} -> {gap_surg}"
    
    # Full BP-CFRF
    rewired_full, _ = betti_preserving_ricci_flow(bb, iterations=4, curvature_threshold=-1.0, mode='full')
    _, r_full = compute_effective_resistance(rewired_full)
    assert r_full < r_init, f"Full BP-CFRF effective resistance did not decrease: {r_init} -> {r_full}"

def run_mathematical_unit_tests():
    print("==================================================")
    print("RUNNING MATHEMATICAL & TOPOLOGICAL UNIT TESTS")
    print("==================================================")
    test_mathematical_invariants()
    print("[PASS] Boundary Operator Nilpotency, Forman Ground Truth, & Betti Invariance")
    test_effective_resistance_and_spectral_gap()
    print("[PASS] Rayleigh Monotonicity & Hodge Spectral Expansion")
    print("ALL MATHEMATICAL UNIT TESTS PASSED SUCCESSFULLY!\n")


def evaluate_long_range_transfer(
    bridge_lengths: List[int] = [2, 4, 6, 8],
    clique_size: int = 5,
    num_trials: int = 5
) -> Dict[str, Any]:
    """
    Evaluates information transmission across bottleneck bridges of varying lengths L in {2,4,6,8}.
    Task: 5-way node classification where source node in left clique transmits class label to target node in right clique.
    Model depth is set to L + 3 to guarantee receptive field reaches target.
    Ablations evaluated across num_trials random seeds.
    """
    results = {
        'bridge_lengths': bridge_lengths,
        'GCN': {'mean': [], 'std': []},
        'GIN': {'mean': [], 'std': []},
        'CWN_unrewired': {'mean': [], 'std': []},
        'CWN_random_surgery': {'mean': [], 'std': []},
        'CWN_BP_CFRF': {'mean': [], 'std': []}
    }

    num_classes = 5
    feature_dim = 16
    hidden_dim = 32

    for L in bridge_lengths:
        comp_init = create_barbell_complex(clique_size=clique_size, bridge_length=L)
        comp_surg, _ = betti_preserving_ricci_flow(comp_init, iterations=4, curvature_threshold=-1.0, mode='surgery_only')
        comp_wt, _ = betti_preserving_ricci_flow(comp_init, iterations=4, curvature_threshold=-1.0, mode='weight_only')
        comp_rand, _ = betti_preserving_ricci_flow(comp_init, iterations=4, curvature_threshold=-1.0, mode='random_surgery', seed=42)
        comp_full, _ = betti_preserving_ricci_flow(comp_init, iterations=4, curvature_threshold=-1.0, mode='full')
        
        N_init = comp_init.num_nodes
        source_node = 0
        target_node = N_init - 1
        
        scores = {m: [] for m in results if m != 'bridge_lengths'}

        def get_complex_tensors(c: CellComplex):
            G = c.to_networkx()
            A0_np = nx.to_numpy_array(G, nodelist=c.nodes)
            deg = np.sum(A0_np, axis=1)
            deg_inv_sqrt = np.power(np.maximum(deg, 1.0), -0.5)
            D_inv_sqrt = np.diag(deg_inv_sqrt)
            A_norm = torch.tensor(D_inv_sqrt @ A0_np @ D_inv_sqrt, dtype=torch.float32)
            A0 = torch.tensor(A0_np, dtype=torch.float32)
            
            def norm_mat(M):
                if M.shape[0] == 0 or M.shape[1] == 0:
                    return torch.tensor(M, dtype=torch.float32)
                norm = np.linalg.norm(M, ord=2)
                if norm > 1e-6:
                    M = M / norm
                return torch.tensor(M, dtype=torch.float32)

            Delta_0_np, Delta_1_np, _ = c.compute_hodge_laplacians()
            W1 = np.diag(c.edge_weights)
            W1_inv = np.diag(1.0 / c.edge_weights)
            Delta_1_down_np = W1 @ c.B1.T @ c.B1
            Delta_1_up_np = c.B2 @ c.B2.T @ W1_inv if c.num_faces > 0 else np.zeros((c.num_edges, c.num_edges))

            c_data = {
                'B1': norm_mat(c.B1),
                'B2': norm_mat(c.B2),
                'Delta_1_down': norm_mat(Delta_1_down_np),
                'Delta_1_up': norm_mat(Delta_1_up_np),
                'A0': norm_mat(A0_np)
            }
            return A_norm, A0, c_data

        A_norm_init, A0_init, c_data_init = get_complex_tensors(comp_init)
        _, _, c_data_surg = get_complex_tensors(comp_surg)
        _, _, c_data_wt = get_complex_tensors(comp_wt)
        _, _, c_data_rand = get_complex_tensors(comp_rand)
        _, _, c_data_full = get_complex_tensors(comp_full)

        num_layers = L + 3 # Receptive field covers the entire diameter

        # Create held-out evaluation dataset per seed
        num_train = 30
        num_test = 30
        num_epochs = 20

        for seed in range(num_trials):
            torch.manual_seed(seed * 100 + L)
            np.random.seed(seed * 100 + L)
            
            # Generate training instances
            train_labels = np.random.randint(0, num_classes, size=num_train)
            train_X = []
            for y in train_labels:
                x = torch.randn(N_init, feature_dim) * 0.2
                x[source_node, y] += 2.5
                train_X.append(x)
                
            # Generate held-out test instances
            test_labels = np.random.randint(0, num_classes, size=num_test)
            test_X = []
            for y in test_labels:
                x = torch.randn(N_init, feature_dim) * 0.2
                x[source_node, y] += 2.5
                test_X.append(x)

            models = {
                'GCN': (GCN(feature_dim, hidden_dim, num_classes, num_layers=num_layers), 'GCN', A_norm_init),
                'GIN': (GIN(feature_dim, hidden_dim, num_classes, num_layers=num_layers), 'GIN', A0_init),
                'CWN_unrewired': (CellularNeuralNetwork(feature_dim, hidden_dim, num_classes, num_layers=num_layers), 'CWN', c_data_init),
                'CWN_random_surgery': (CellularNeuralNetwork(feature_dim, hidden_dim, num_classes, num_layers=num_layers), 'CWN', c_data_rand),
                'CWN_BP_CFRF': (CellularNeuralNetwork(feature_dim, hidden_dim, num_classes, num_layers=num_layers), 'CWN', c_data_full)
            }

            for m_name, (m, m_type, m_input) in models.items():
                opt = optim.Adam(m.parameters(), lr=0.015, weight_decay=1e-4)
                crit = nn.CrossEntropyLoss()
                
                m.train()
                for ep in range(num_epochs):
                    perm = np.random.permutation(num_train)
                    for idx in perm:
                        x_in = train_X[idx]
                        y_t = torch.tensor([train_labels[idx]], dtype=torch.long)
                        opt.zero_grad()
                        if m_type == 'GCN' or m_type == 'GIN':
                            out = m(x_in, m_input)
                        else:
                            out = m(m_input, x_in)
                        loss = crit(out[target_node:target_node+1], y_t)
                        loss.backward()
                        opt.step()

                m.eval()
                correct = 0
                with torch.no_grad():
                    for idx in range(num_test):
                        x_in = test_X[idx]
                        y_t = test_labels[idx]
                        if m_type == 'GCN' or m_type == 'GIN':
                            out = m(x_in, m_input)
                        else:
                            out = m(m_input, x_in)
                        pred = out[target_node].argmax().item()
                        if pred == y_t:
                            correct += 1
                acc = (correct / float(num_test))
                scores[m_name].append(acc)

        for m_name in scores:
            mean_acc = float(np.mean(scores[m_name])) * 100.0
            std_acc = float(np.std(scores[m_name])) * 100.0
            results[m_name]['mean'].append(mean_acc)
            results[m_name]['std'].append(std_acc)
            print(f"  [Bridge Length L={L}] Model {m_name:20s} Acc: {mean_acc:5.1f}% ± {std_acc:4.1f}%")

    return results


def run_comprehensive_benchmarks() -> Dict[str, Any]:
    print("==================================================")
    print("EXECUTING EMPIRICAL BENCHMARKS & ABLATION SUITE")
    print("==================================================")
    
    benchmarks = {
        'Barbell_Complex': create_barbell_complex(clique_size=6, bridge_length=4),
        'Ring_of_Cliques': create_ring_of_cliques_complex(num_cliques=5, clique_size=5),
        'Tree_Cycle': create_tree_cycle_complex(depth=3, branching=2)
    }

    results = {}

    for bench_name, comp in benchmarks.items():
        print(f"\n---> Dataset: {bench_name} (Nodes: {comp.num_nodes}, Edges: {comp.num_edges}, Faces: {comp.num_faces})")
        
        curvs_init = compute_forman_ricci_curvature(comp)
        _, r_init = compute_effective_resistance(comp)
        gap_init = compute_hodge_spectral_gap(comp)
        b0_init, b1_init = comp.compute_betti_numbers()

        bench_results = {
            'init': {
                'num_nodes': comp.num_nodes,
                'num_edges': comp.num_edges,
                'num_faces': comp.num_faces,
                'betti_0': b0_init,
                'betti_1': b1_init,
                'min_curvature': float(np.min(curvs_init)),
                'mean_curvature': float(np.mean(curvs_init)),
                'r_eff_total': float(r_init),
                'hodge_gap': float(gap_init)
            },
            'ablations': {}
        }

        for mode in ['surgery_only', 'weight_only', 'random_surgery', 'full']:
            comp_rewired, history = betti_preserving_ricci_flow(comp, iterations=4, curvature_threshold=-1.0, mode=mode, seed=42)
            curvs_fin = compute_forman_ricci_curvature(comp_rewired)
            _, r_fin = compute_effective_resistance(comp_rewired)
            gap_fin = compute_hodge_spectral_gap(comp_rewired)
            b0_fin, b1_fin = comp_rewired.compute_betti_numbers()
            r_red = (r_init - r_fin) / r_init * 100
            gap_gain = gap_fin / max(gap_init, 1e-6)

            bench_results['ablations'][mode] = {
                'num_edges': comp_rewired.num_edges,
                'num_faces': comp_rewired.num_faces,
                'betti_0': b0_fin,
                'betti_1': b1_fin,
                'min_curvature': float(np.min(curvs_fin)),
                'mean_curvature': float(np.mean(curvs_fin)),
                'r_eff_total': float(r_fin),
                'r_eff_reduction_pct': float(r_red),
                'hodge_gap': float(gap_fin),
                'hodge_gap_gain': float(gap_gain)
            }
            print(f"  [{mode:14s}] Edges: {comp_rewired.num_edges}, Faces: {comp_rewired.num_faces}, β: ({b0_fin},{b1_fin}), κ_min: {np.min(curvs_fin):.2f}, R_tot: {r_fin:.2f} (-{r_red:.1f}%), Gap: {gap_fin:.4f} ({gap_gain:.1f}x)")

        results[bench_name] = bench_results

    # Run Long-Range Transfer Experiment across varying Bridge Lengths
    print("\n---> Running Multi-Hop Over-Squashing Bottleneck Experiments...")
    transfer_results = evaluate_long_range_transfer(bridge_lengths=[2, 4, 6, 8], clique_size=5, num_trials=5)
    results['long_range_transfer'] = transfer_results

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("\n[SUCCESS] Comprehensive benchmark results saved to results/benchmark_results.json")
    return results

if __name__ == '__main__':
    run_mathematical_unit_tests()
    run_comprehensive_benchmarks()
