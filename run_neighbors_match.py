import os
import json
import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, Any, List, Tuple

from src.cell_complex import CellComplex, create_barbell_complex
from src.ricci_flow import betti_preserving_ricci_flow
from src.models import GCN, GIN, CellularNeuralNetwork

def create_surgery_without_faces_complex(comp: CellComplex, iterations: int = 4) -> CellComplex:
    """
    C3 Ablation: Performs the exact same shortcut edge additions as BP-CFRF surgery,
    but does NOT fill the triangles with 2-cells. 
    This mutates beta_1 (increasing it by the number of added edges).
    """
    comp_full, history = betti_preserving_ricci_flow(comp, iterations=iterations, mode='surgery_only')
    # Keep the new edges from comp_full, but keep the original faces from comp
    new_edges = comp_full.edges
    orig_faces = comp.faces
    edge_weights = comp_full.edge_weights
    face_weights = np.ones(len(orig_faces), dtype=np.float64)
    
    return CellComplex(
        nodes=comp.nodes,
        edges=new_edges,
        faces=orig_faces,
        edge_weights=edge_weights,
        face_weights=face_weights
    )

def get_complex_tensors(c: CellComplex, use_weights: bool = True):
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

    W1 = np.diag(c.edge_weights) if use_weights else np.eye(c.num_edges)
    W1_inv = np.diag(1.0 / c.edge_weights) if use_weights else np.eye(c.num_edges)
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

def generate_neighbors_match_dataset(
    N: int, 
    left_clique_nodes: List[int], 
    target_node: int, 
    num_samples: int, 
    num_keys: int = 6, 
    num_values: int = 5,
    seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    feature_dim = num_keys + num_values
    X = torch.zeros((num_samples, N, feature_dim), dtype=torch.float32)
    Y = torch.zeros(num_samples, dtype=torch.long)
    
    for i in range(num_samples):
        # Permutation of keys for the 6 left-clique nodes
        keys = np.random.permutation(num_keys)
        values = np.random.randint(0, num_values, size=num_keys)
        
        for idx, node in enumerate(left_clique_nodes):
            k = keys[idx]
            v = values[idx]
            X[i, node, k] = 1.0
            X[i, node, num_keys + v] = 1.0
            
        # Select query key
        q_idx = np.random.randint(0, num_keys)
        q_key = keys[q_idx]
        target_val = values[q_idx]
        
        # Target node gets query key
        X[i, target_node, q_key] = 1.0
        Y[i] = target_val
        
    return X, Y

def train_and_eval_model(
    model: nn.Module,
    model_type: str,
    graph_input: Any,
    train_X: torch.Tensor,
    train_Y: torch.Tensor,
    val_X: torch.Tensor,
    val_Y: torch.Tensor,
    test_X: torch.Tensor,
    test_Y: torch.Tensor,
    target_node: int,
    epochs: int = 150,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 25
) -> float:
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    best_val_loss = float('inf')
    best_model_state = None
    no_improve = 0
    
    num_train = train_X.size(0)
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(num_train)
        
        for start_idx in range(0, num_train, batch_size):
            batch_indices = perm[start_idx:start_idx + batch_size]
            bx = train_X[batch_indices] # (B, N, F)
            by = train_Y[batch_indices] # (B,)
            
            optimizer.zero_grad()
            if model_type in ['GCN', 'GIN']:
                out = model(bx, graph_input) # (B, N, num_classes)
            else:
                out = model(graph_input, bx) # (B, N, num_classes)
            
            batch_target_out = out[:, target_node, :] # (B, num_classes)
            loss = criterion(batch_target_out, by)
            loss.backward()
            optimizer.step()
            
        # Validation
        model.eval()
        with torch.no_grad():
            if model_type in ['GCN', 'GIN']:
                val_out = model(val_X, graph_input)
            else:
                val_out = model(graph_input, val_X)
            val_target_out = val_out[:, target_node, :]
            val_loss = criterion(val_target_out, val_Y).item()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
                    
    # Load best model for testing
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        if model_type in ['GCN', 'GIN']:
            test_out = model(test_X, graph_input)
        else:
            test_out = model(graph_input, test_X)
        test_target_out = test_out[:, target_node, :]
        preds = test_target_out.argmax(dim=-1)
        acc = (preds == test_Y).float().mean().item() * 100.0
        
    return acc

def run_all_experiments():
    bridge_lengths = [2, 4, 6, 8]
    seeds = [42, 43, 44, 45, 46]
    clique_size = 6
    num_keys = 6
    num_values = 5
    feature_dim = num_keys + num_values
    hidden_dim = 64
    
    results = {
        'GCN': {L: [] for L in bridge_lengths},
        'GIN': {L: [] for L in bridge_lengths},
        'GIN_shortcuts': {L: [] for L in bridge_lengths},
        'CWN_unrewired': {L: [] for L in bridge_lengths},
        'CWN_random_surgery': {L: [] for L in bridge_lengths},
        'CWN_no_faces': {L: [] for L in bridge_lengths},
        'CWN_BP_CFRF': {L: [] for L in bridge_lengths},
    }
    
    print("================================================================================")
    print("RUNNING NEIGHBORSMATCH BENCHMARK ACROSS 7 MODELS & 4 BRIDGE LENGTHS (5 SEEDS)")
    print("================================================================================")
    
    for L in bridge_lengths:
        print(f"\n---> Bridge Length L = {L}")
        comp_init = create_barbell_complex(clique_size=clique_size, bridge_length=L)
        comp_surg, _ = betti_preserving_ricci_flow(comp_init, iterations=4, mode='surgery_only')
        comp_rand, _ = betti_preserving_ricci_flow(comp_init, iterations=4, mode='random_surgery', seed=42)
        comp_no_faces = create_surgery_without_faces_complex(comp_init, iterations=4)
        comp_full, _ = betti_preserving_ricci_flow(comp_init, iterations=4, mode='full')
        
        N = comp_init.num_nodes
        left_clique_nodes = list(range(clique_size))
        target_node = N - 1
        num_layers = L + 3
        
        # Prepare graph representations
        A_norm_init, A0_init, c_init = get_complex_tensors(comp_init, use_weights=False)
        _, A0_surg, _ = get_complex_tensors(comp_surg, use_weights=False)
        _, _, c_rand = get_complex_tensors(comp_rand, use_weights=False)
        _, _, c_no_faces = get_complex_tensors(comp_no_faces, use_weights=False)
        _, _, c_full = get_complex_tensors(comp_full, use_weights=True)
        
        for seed_idx, seed in enumerate(seeds):
            train_X, train_Y = generate_neighbors_match_dataset(N, left_clique_nodes, target_node, 1000, num_keys, num_values, seed=seed)
            val_X, val_Y = generate_neighbors_match_dataset(N, left_clique_nodes, target_node, 250, num_keys, num_values, seed=seed+1000)
            test_X, test_Y = generate_neighbors_match_dataset(N, left_clique_nodes, target_node, 500, num_keys, num_values, seed=seed+2000)
            
            # Model 1: GCN
            torch.manual_seed(seed)
            gcn = GCN(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_gcn = train_and_eval_model(gcn, 'GCN', A_norm_init, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['GCN'][L].append(acc_gcn)
            
            # Model 2: GIN
            torch.manual_seed(seed)
            gin = GIN(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_gin = train_and_eval_model(gin, 'GIN', A0_init, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['GIN'][L].append(acc_gin)
            
            # Model 3: GIN + Shortcuts
            torch.manual_seed(seed)
            gin_sc = GIN(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_gin_sc = train_and_eval_model(gin_sc, 'GIN', A0_surg, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['GIN_shortcuts'][L].append(acc_gin_sc)
            
            # Model 4: CWN (Unrewired)
            torch.manual_seed(seed)
            cwn_init = CellularNeuralNetwork(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_cwn_init = train_and_eval_model(cwn_init, 'CWN', c_init, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['CWN_unrewired'][L].append(acc_cwn_init)
            
            # Model 5: CWN + Random Surgery
            torch.manual_seed(seed)
            cwn_rand = CellularNeuralNetwork(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_cwn_rand = train_and_eval_model(cwn_rand, 'CWN', c_rand, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['CWN_random_surgery'][L].append(acc_cwn_rand)
            
            # Model 6: CWN + Surgery Without Faces (C3 Ablation)
            torch.manual_seed(seed)
            cwn_no_faces = CellularNeuralNetwork(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_cwn_no_faces = train_and_eval_model(cwn_no_faces, 'CWN', c_no_faces, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['CWN_no_faces'][L].append(acc_cwn_no_faces)
            
            # Model 7: CWN + BP-CFRF
            torch.manual_seed(seed)
            cwn_bp = CellularNeuralNetwork(feature_dim, hidden_dim, num_values, num_layers=num_layers)
            acc_cwn_bp = train_and_eval_model(cwn_bp, 'CWN', c_full, train_X, train_Y, val_X, val_Y, test_X, test_Y, target_node)
            results['CWN_BP_CFRF'][L].append(acc_cwn_bp)
            
            print(f"  [Seed {seed_idx+1}/5] L={L} | GCN: {acc_gcn:4.1f}% | GIN: {acc_gin:4.1f}% | GIN+SC: {acc_gin_sc:4.1f}% | CWN: {acc_cwn_init:4.1f}% | CWN-Rand: {acc_cwn_rand:4.1f}% | CWN-NoFace: {acc_cwn_no_faces:4.1f}% | CWN-BP: {acc_cwn_bp:4.1f}%")

    print("\n================================================================================")
    print("FINAL SUMMARY TABLE (Mean ± Std over 5 Seeds)")
    print("================================================================================")
    summary = {}
    for m in results:
        summary[m] = {}
        for L in bridge_lengths:
            mean = float(np.mean(results[m][L]))
            std = float(np.std(results[m][L]))
            summary[m][L] = {'mean': mean, 'std': std}
            print(f"Model {m:20s} | L={L}: {mean:5.1f}% ± {std:4.1f}%")

    os.makedirs("results", exist_ok=True)
    with open("results/neighbors_match_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nResults saved to results/neighbors_match_results.json")
    return summary

if __name__ == '__main__':
    run_all_experiments()
