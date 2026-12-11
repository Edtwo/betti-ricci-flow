import numpy as np
import scipy.linalg as la
import torch
import networkx as nx
from typing import Dict, List, Tuple
from .cell_complex import CellComplex

def compute_effective_resistance(complex: CellComplex) -> Tuple[np.ndarray, float]:
    r"""
    Computes pairwise effective resistance matrix R_eff and total effective resistance:
      R_eff(u, v) = (e_u - e_v)^T (Delta_0)^\dagger (e_u - e_v)
                  = L_pinv[u,u] + L_pinv[v,v] - 2 * L_pinv[u,v]
    """
    Delta_0, _, _ = complex.compute_hodge_laplacians()
    N = Delta_0.shape[0]
    
    # Moore-Penrose pseudo-inverse of graph Laplacian
    L_pinv = np.linalg.pinv(Delta_0)
    
    diag = np.diag(L_pinv)
    R_eff = diag[:, None] + diag[None, :] - 2.0 * L_pinv
    R_eff = np.maximum(R_eff, 0.0)
    np.fill_diagonal(R_eff, 0.0)
    
    total_R_eff = float(np.sum(R_eff) / 2.0)
    return R_eff, total_R_eff


def compute_hodge_spectral_gap(complex: CellComplex) -> float:
    """
    Computes the spectral gap (smallest strictly positive eigenvalue)
    of the Hodge 1-Laplacian Δ_1 using the symmetrized formulation:
      W_1^{1/2} B_1^T B_1 W_1^{1/2} + W_1^{-1/2} B_2 W_2 B_2^T W_1^{-1/2}
    """
    if complex.num_edges == 0:
        return 0.0
        
    W1_sqrt = np.diag(np.sqrt(complex.edge_weights))
    W1_inv_sqrt = np.diag(1.0 / np.sqrt(complex.edge_weights))
    
    Delta_1_down_sym = W1_sqrt @ complex.B1.T @ complex.B1 @ W1_sqrt
    if complex.num_faces > 0:
        W2 = np.diag(complex.face_weights)
        Delta_1_up_sym = W1_inv_sqrt @ complex.B2 @ W2 @ complex.B2.T @ W1_inv_sqrt
        Delta_1_sym = Delta_1_down_sym + Delta_1_up_sym
    else:
        Delta_1_sym = Delta_1_down_sym
    
    evals = np.linalg.eigvalsh(Delta_1_sym)
    evals = np.sort(evals)
    
    # Filter out zero eigenvalues (harmonic 1-forms / Betti-1 dimension)
    pos_evals = evals[evals > 1e-6]
    if len(pos_evals) > 0:
        return float(pos_evals[0])
    return 0.0


def compute_jacobian_sensitivity(
    model: torch.nn.Module, 
    complex: CellComplex, 
    model_type: str = 'CWN',
    feature_dim: int = 16,
    num_runs: int = 5
) -> Tuple[np.ndarray, Dict[int, float]]:
    r"""
    Computes exact empirical Jacobian sensitivity matrix J(u, v) = || \partial h_v^{(L)} / \partial x_u^{(0)} ||_F
    and aggregates sensitivity by shortest-path geodesic distance d(u, v).
    """
    G = complex.to_networkx()
    dist_dict = dict(nx.all_pairs_shortest_path_length(G))
    N = complex.num_nodes
    
    # Pre-build model inputs
    A0_np = nx.to_numpy_array(G, nodelist=complex.nodes)
    deg = np.sum(A0_np, axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1.0), -0.5)
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    A_norm_np = D_inv_sqrt @ A0_np @ D_inv_sqrt
    
    A_norm_torch = torch.tensor(A_norm_np, dtype=torch.float32)
    A0_torch = torch.tensor(A0_np, dtype=torch.float32)
    
    Delta_0_np, Delta_1_np, _ = complex.compute_hodge_laplacians()
    
    # Normalize Laplacians for numerical stability in deep networks
    W1 = np.diag(complex.edge_weights)
    W1_inv = np.diag(1.0 / complex.edge_weights)
    Delta_1_down_np = W1 @ complex.B1.T @ complex.B1
    Delta_1_up_np = complex.B2 @ complex.B2.T @ W1_inv if complex.num_faces > 0 else np.zeros((complex.num_edges, complex.num_edges))
    
    # Spectral normalization of message matrices
    def norm_mat(M):
        if M.shape[0] == 0 or M.shape[1] == 0:
            return torch.tensor(M, dtype=torch.float32)
        norm = np.linalg.norm(M, ord=2)
        if norm > 1e-6:
            M = M / norm
        return torch.tensor(M, dtype=torch.float32)

    complex_data = {
        'B1': norm_mat(complex.B1),
        'B2': norm_mat(complex.B2),
        'Delta_1_down': norm_mat(Delta_1_down_np),
        'Delta_1_up': norm_mat(Delta_1_up_np),
        'A0': norm_mat(A0_np)
    }

    avg_jacobian = np.zeros((N, N), dtype=np.float64)
    model.eval()

    for _ in range(num_runs):
        # Random input features
        x = torch.randn(N, feature_dim, requires_grad=True)
        
        if model_type == 'CWN':
            out = model(complex_data, x)
        elif model_type == 'GCN':
            out = model(x, A_norm_torch)
        elif model_type in ['GAT', 'GIN']:
            out = model(x, A0_torch)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Compute Frobenius norm of ∂out_v / ∂x_u for all pairs (u, v)
        for v in range(N):
            for d in range(out.size(1)):
                if x.grad is not None:
                    x.grad.zero_()
                out[v, d].backward(retain_graph=True)
                # x.grad is (N, feature_dim)
                grad_norm = torch.norm(x.grad, p=2, dim=1).detach().cpu().numpy() # (N,)
                avg_jacobian[v, :] += (grad_norm ** 2)

    avg_jacobian = np.sqrt(avg_jacobian / (num_runs * feature_dim))
    
    # Aggregate sensitivity by geodesic distance
    dist_sensitivity = {}
    dist_counts = {}
    for u in range(N):
        for v in range(N):
            if u in dist_dict and v in dist_dict[u]:
                d = dist_dict[u][v]
                dist_sensitivity[d] = dist_sensitivity.get(d, 0.0) + avg_jacobian[u, v]
                dist_counts[d] = dist_counts.get(d, 0) + 1
                
    avg_by_dist = {d: float(dist_sensitivity[d] / dist_counts[d]) for d in sorted(dist_sensitivity.keys())}
    return avg_jacobian, avg_by_dist
