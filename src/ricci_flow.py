import numpy as np
import copy
from typing import Tuple, List, Dict, Optional
from .cell_complex import CellComplex
from .curvature import compute_forman_ricci_curvature

class ContinuousRicciFlow:
    """
    Continuous Discrete Forman-Ricci Flow on Cell Complexes:
      dw_e / dt = - (Ric_F(e) - <Ric_F>) * w_e
    where <Ric_F> is the mean curvature, preserving total metric scale.
    """
    def __init__(self, step_size: float = 0.05, max_steps: int = 50, bounds: Tuple[float, float] = (0.2, 5.0)):
        self.step_size = step_size
        self.max_steps = max_steps
        self.bounds = bounds

    def evolve(self, complex: CellComplex) -> Tuple[CellComplex, List[Dict]]:
        c = copy.deepcopy(complex)
        history = []

        for step in range(self.max_steps):
            curvs = compute_forman_ricci_curvature(c)
            mean_curv = float(np.mean(curvs))
            min_curv = float(np.min(curvs))
            
            history.append({
                'step': step,
                'min_curvature': min_curv,
                'mean_curvature': mean_curv,
                'negative_edges': int(np.sum(curvs < 0)),
                'curvatures': curvs.copy()
            })

            # Update weights: negatively curved edges expand (dw > 0), positively curved shrink
            dw = -self.step_size * (curvs - mean_curv) * c.edge_weights
            c.edge_weights = np.clip(c.edge_weights + dw, self.bounds[0], self.bounds[1])

        return c, history


def betti_preserving_ricci_flow(
    complex: CellComplex, 
    iterations: int = 6, 
    curvature_threshold: float = -1.0,
    top_k_bottlenecks: int = 3,
    mode: str = 'full',
    gamma: float = 0.15,
    bounds: Tuple[float, float] = (0.2, 5.0),
    seed: Optional[int] = None
) -> Tuple[CellComplex, List[Dict]]:
    """
    Betti-Preserving Cellular Forman-Ricci Flow (BP-CFRF):
    
    Modes:
      - 'full': Topological surgery on negatively curved bottlenecks + continuous Ricci weight flow.
      - 'surgery_only': Topological surgery only (no weight modification).
      - 'weight_only': Continuous Ricci weight flow only (no edges/faces added).
      - 'random_surgery': Random 2-hop shortcut triangulation (same edge budget, random selection).
      
    Topological Nullity Invariance (Theorem 1):
      Adding 1 shortcut edge (+1 to |X_1|) across existing vertices and 1 triangle face (+1 to rank(∂_2)) ensures:
        Δβ_0 = Δ|X_0| - Δrank(∂_1) = 0 - 0 = 0
        Δβ_1 = Δ|X_1| - Δrank(∂_1) - Δrank(∂_2) = +1 - 0 - 1 = 0
        Δβ_2 = Δ|X_2| - Δrank(∂_2) = +1 - 1 = 0
    """
    if seed is not None:
        np.random.seed(seed)

    c = copy.deepcopy(complex)
    init_b0, init_b1 = c.compute_betti_numbers()
    history = []

    for it in range(iterations):
        curvs = compute_forman_ricci_curvature(c)
        min_curv = float(np.min(curvs))
        mean_curv = float(np.mean(curvs))
        b0, b1 = c.compute_betti_numbers()
        
        history.append({
            'iteration': it,
            'min_curvature': min_curv,
            'mean_curvature': mean_curv,
            'betti_0': b0,
            'betti_1': b1,
            'num_edges': c.num_edges,
            'num_faces': c.num_faces,
            'curvatures': curvs.copy()
        })

        G = c.to_networkx()

        # 1. Topological Surgery Step
        if mode in ['full', 'surgery_only']:
            neg_indices = np.where(curvs < curvature_threshold)[0]
            if len(neg_indices) > 0:
                # Target the most negatively curved bottleneck edge
                b_idx = neg_indices[np.argmin(curvs[neg_indices])]
                u, v = c.edges[b_idx]
                u_nbrs = set(G.neighbors(u)) - {v}
                v_nbrs = set(G.neighbors(v)) - {u}

                candidates_to_eval = []
                # w connected to u but not v
                for w in u_nbrs:
                    if not G.has_edge(v, w):
                        candidates_to_eval.append(((min(v, w), max(v, w)), [u, v, w]))
                # w connected to v but not u
                for w in v_nbrs:
                    if not G.has_edge(u, w):
                        candidates_to_eval.append(((min(u, w), max(u, w)), [u, v, w]))

                best_candidate = None
                from .metrics import compute_effective_resistance
                _, current_r = compute_effective_resistance(c)
                best_r = current_r

                for new_edge, new_face in candidates_to_eval:
                    candidate_edges = list(c.edges) + [new_edge]
                    candidate_faces = [list(f) for f in c.faces] + [new_face]
                    new_edge_weights = np.append(c.edge_weights, 1.0)
                    new_face_weights = np.append(c.face_weights, 1.0)

                    try:
                        cand_comp = CellComplex(
                            nodes=c.nodes, 
                            edges=candidate_edges, 
                            faces=candidate_faces,
                            edge_weights=new_edge_weights,
                            face_weights=new_face_weights
                        )
                        cand_b0, cand_b1 = cand_comp.compute_betti_numbers()
                        if cand_b0 == init_b0 and cand_b1 == init_b1:
                            _, cand_r = compute_effective_resistance(cand_comp)
                            if cand_r < best_r:
                                best_r = cand_r
                                best_candidate = cand_comp
                    except Exception:
                        continue

                if best_candidate is not None:
                    c = best_candidate
                    G = c.to_networkx()

        elif mode == 'random_surgery':
            # Select random 2-hop pair to add shortcut edge and triangle
            all_2hop = []
            for u in c.nodes:
                for v in G.neighbors(u):
                    for w in G.neighbors(v):
                        if w != u and not G.has_edge(u, w):
                            all_2hop.append((min(u, w), max(u, w), v))
            
            if len(all_2hop) > 0:
                rand_idx = np.random.randint(len(all_2hop))
                nu, nw, nv = all_2hop[rand_idx]
                new_edge = (nu, nw)
                new_face = [nu, nv, nw]
                candidate_edges = list(c.edges) + [new_edge]
                candidate_faces = [list(f) for f in c.faces] + [new_face]
                new_edge_weights = np.append(c.edge_weights, 1.0)
                new_face_weights = np.append(c.face_weights, 1.0)
                try:
                    cand_comp = CellComplex(
                        nodes=c.nodes, 
                        edges=candidate_edges, 
                        faces=candidate_faces,
                        edge_weights=new_edge_weights,
                        face_weights=new_face_weights
                    )
                    cand_b0, cand_b1 = cand_comp.compute_betti_numbers()
                    if cand_b0 == init_b0 and cand_b1 == init_b1:
                        c = cand_comp
                except Exception:
                    pass

        # 2. Continuous Metric Ricci Flow Step
        if mode in ['full', 'weight_only']:
            curvs = compute_forman_ricci_curvature(c)
            dw = -gamma * (curvs - np.mean(curvs)) * c.edge_weights
            c.edge_weights = np.clip(c.edge_weights + dw, bounds[0], bounds[1])

    final_b0, final_b1 = c.compute_betti_numbers()
    final_curvs = compute_forman_ricci_curvature(c)
    history.append({
        'iteration': iterations,
        'min_curvature': float(np.min(final_curvs)),
        'mean_curvature': float(np.mean(final_curvs)),
        'betti_0': final_b0,
        'betti_1': final_b1,
        'num_edges': c.num_edges,
        'num_faces': c.num_faces,
        'curvatures': final_curvs.copy()
    })

    return c, history
