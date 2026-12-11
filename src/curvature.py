import numpy as np
import networkx as nx
from typing import Dict, List, Tuple
from .cell_complex import CellComplex

def compute_forman_ricci_curvature(complex: CellComplex) -> np.ndarray:
    """
    Computes combinatorial Forman-Ricci curvature for all 1-cells (edges) in the 2-cell complex.
    
    Formula for weighted 2-complex edge e = (u, v):
      Ric_F(e) = (w_u + w_v) / w_e - sum_{u' ~ u, u' != v} (w_u / sqrt(w_e * w_uu')) 
                                    - sum_{v' ~ v, v' != u} (w_v / sqrt(w_e * w_vv')) 
                                    + 3 * sum_{f > e} (w_e / w_f)
    """
    G = complex.to_networkx()
    num_edges = complex.num_edges
    curvatures = np.zeros(num_edges, dtype=np.float64)
    
    incidence = complex.get_cell_incidence_dict()
    edge_faces = incidence['edge_faces']
    node_edges = incidence['node_edges']
    
    # Compute node weights as sum of incident edge weights
    node_weights = {n: sum(complex.edge_weights[e_idx] for e_idx in node_edges[n]) for n in complex.nodes}
    
    # Compute face weights as mean of boundary edge weights
    face_weights = np.ones(complex.num_faces, dtype=np.float64)
    for f_idx, face in enumerate(complex.faces):
        m = len(face)
        e_weights_in_face = []
        for i in range(m):
            u, v = face[i], face[(i + 1) % m]
            e = (min(u, v), max(u, v))
            e_idx = complex.edge_to_idx[e]
            e_weights_in_face.append(complex.edge_weights[e_idx])
        face_weights[f_idx] = np.mean(e_weights_in_face) if len(e_weights_in_face) > 0 else 1.0

    for idx, (u, v) in enumerate(complex.edges):
        w_e = complex.edge_weights[idx]
        
        # Parallel edge dispersion at endpoints u and v
        sum_u = 0.0
        for e_idx in node_edges[u]:
            if e_idx != idx:
                w_other = complex.edge_weights[e_idx]
                sum_u += 1.0 / np.sqrt(w_e * w_other)
                
        sum_v = 0.0
        for e_idx in node_edges[v]:
            if e_idx != idx:
                w_other = complex.edge_weights[e_idx]
                sum_v += 1.0 / np.sqrt(w_e * w_other)
                
        # Higher-order 2-cell reinforcement: (6 - k) for k-gon faces (e.g. +3 for triangles)
        shared_faces = edge_faces[idx]
        face_term = 0.0
        for f_idx in shared_faces:
            face = complex.faces[f_idx]
            k = len(face)
            face_coeff = max(0.0, float(6 - k))
            face_term += face_coeff * (w_e / face_weights[f_idx])
        
        # Exact Augmented Forman-Ricci curvature:
        # For unit weights: 2 - (deg(u)-1) - (deg(v)-1) + sum (6-k) = 4 - deg(u) - deg(v) + sum (6-k)
        curv = 2.0 - sum_u - sum_v + face_term
        curvatures[idx] = curv

    return curvatures


def compute_cell_curvatures(complex: CellComplex) -> Dict[str, np.ndarray]:
    """
    Computes Forman-Ricci curvature for both 1-cells (edges) and 2-cells (faces),
    along with Bochner-Weitzenböck curvature operator eigenvalues.
    """
    ric_edges = compute_forman_ricci_curvature(complex)
    num_faces = complex.num_faces
    ric_faces = np.zeros(num_faces, dtype=np.float64)
    
    incidence = complex.get_cell_incidence_dict()
    edge_faces = incidence['edge_faces']
    
    for f_idx, face in enumerate(complex.faces):
        m = len(face)
        shared_cofaces = 0
        for i in range(m):
            u, v = face[i], face[(i + 1) % m]
            e = (min(u, v), max(u, v))
            e_idx = complex.edge_to_idx[e]
            shared_cofaces += (len(edge_faces[e_idx]) - 1)
        ric_faces[f_idx] = float(m - 0.5 * shared_cofaces)
        
    Delta_0, Delta_1, _ = complex.compute_hodge_laplacians()
    evals_Delta_1 = np.linalg.eigvalsh(Delta_1) if Delta_1.shape[0] > 0 else np.array([])
    
    return {
        'edge_curvatures': ric_edges,
        'face_curvatures': ric_faces,
        'min_edge_curvature': float(np.min(ric_edges)) if len(ric_edges) > 0 else 0.0,
        'mean_edge_curvature': float(np.mean(ric_edges)) if len(ric_edges) > 0 else 0.0,
        'negative_edge_count': int(np.sum(ric_edges < 0)),
        'hodge_1_eigenvalues': evals_Delta_1
    }
