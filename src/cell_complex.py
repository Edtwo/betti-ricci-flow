import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import networkx as nx
from typing import List, Tuple, Dict, Set, Optional

class CellComplex:
    """
    2-Dimensional Regular Cell Complex X = (X_0, X_1, X_2)
    where:
      - X_0: Vertices (0-cells)
      - X_1: Edges (1-cells)
      - X_2: 2D polygonal faces (2-cells)
    Endowed with oriented boundary operators ∂_1 and ∂_2 satisfying ∂_1 ∘ ∂_2 = 0.
    """
    def __init__(
        self, 
        nodes: List[int], 
        edges: List[Tuple[int, int]], 
        faces: Optional[List[List[int]]] = None,
        edge_weights: Optional[np.ndarray] = None,
        face_weights: Optional[np.ndarray] = None
    ):
        self.nodes = sorted(list(set(nodes)))
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        
        # Canonical edge orientation (u < v)
        self.edges = []
        self.edge_to_idx = {}
        for u, v in edges:
            e = (min(u, v), max(u, v))
            if e not in self.edge_to_idx:
                idx = len(self.edges)
                self.edges.append(e)
                self.edge_to_idx[e] = idx
                
        # 2-cells (faces) given as cycles of node IDs: [v0, v1, ..., vk-1]
        self.faces = []
        self.face_to_idx = {}
        if faces is not None:
            for face in faces:
                canonical_face = self._canonical_face(face)
                if canonical_face not in self.face_to_idx:
                    idx = len(self.faces)
                    self.faces.append(canonical_face)
                    self.face_to_idx[canonical_face] = idx

        # Edge weights and Face weights (default 1.0)
        if edge_weights is not None and len(edge_weights) == len(self.edges):
            self.edge_weights = np.array(edge_weights, dtype=np.float64)
        else:
            self.edge_weights = np.ones(len(self.edges), dtype=np.float64)
            
        if face_weights is not None and len(face_weights) == len(self.faces):
            self.face_weights = np.array(face_weights, dtype=np.float64)
        else:
            self.face_weights = np.ones(len(self.faces), dtype=np.float64)
        
        # Build boundary operators and Laplacians
        self._build_boundary_operators()

    def _canonical_face(self, face: List[int]) -> Tuple[int, ...]:
        """Returns rotation-invariant canonical representation of face cycle."""
        k = len(face)
        rotations = [tuple(face[i:] + face[:i]) for i in range(k)]
        rev_face = face[::-1]
        rotations += [tuple(rev_face[i:] + rev_face[:i]) for i in range(k)]
        return min(rotations)

    def _build_boundary_operators(self):
        n0 = len(self.nodes)
        n1 = len(self.edges)
        n2 = len(self.faces)

        # Boundary matrix ∂_1: C_1 -> C_0 (shape: n0 x n1)
        # ∂_1 (u, v) = v - u
        self.B1 = np.zeros((n0, n1), dtype=np.float64)
        for j, (u, v) in enumerate(self.edges):
            u_idx = self.node_to_idx[u]
            v_idx = self.node_to_idx[v]
            self.B1[u_idx, j] = -1.0
            self.B1[v_idx, j] = 1.0

        # Boundary matrix ∂_2: C_2 -> C_1 (shape: n1 x n2)
        self.B2 = np.zeros((n1, n2), dtype=np.float64)
        for k, face in enumerate(self.faces):
            m = len(face)
            for i in range(m):
                u, v = face[i], face[(i + 1) % m]
                canonical_e = (min(u, v), max(u, v))
                if canonical_e in self.edge_to_idx:
                    e_idx = self.edge_to_idx[canonical_e]
                    # Sign matches canonical orientation
                    sign = 1.0 if u < v else -1.0
                    self.B2[e_idx, k] += sign

        # Assert topological boundary-of-boundary identity: ∂_1 ∘ ∂_2 = 0
        if n2 > 0 and n1 > 0:
            diff = np.max(np.abs(self.B1 @ self.B2))
            assert diff < 1e-10, f"Topological boundary condition violated: max|B1 @ B2| = {diff}"

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    def compute_betti_numbers(self) -> Tuple[int, int]:
        """
        Computes Betti numbers β_0 and β_1 using SVD rank decomposition:
        β_0 = dim(ker ∂_1) / dim(im ∂_1^*) = |X_0| - rank(∂_1)
        β_1 = dim(ker ∂_1) - rank(∂_2) = |X_1| - rank(∂_1) - rank(∂_2)
        """
        rank_B1 = np.linalg.matrix_rank(self.B1)
        rank_B2 = np.linalg.matrix_rank(self.B2) if len(self.faces) > 0 else 0
        
        beta_0 = self.num_nodes - rank_B1
        beta_1 = self.num_edges - rank_B1 - rank_B2
        return int(beta_0), int(beta_1)

    def compute_hodge_laplacians(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes Hodge 0, 1, and 2-Laplacians:
          Δ_0 = B1 @ B1.T
          Δ_1 = B1.T @ B1 + B2 @ B2.T   (down-Laplacian + up-Laplacian)
          Δ_2 = B2.T @ B2
        """
        W1 = np.diag(self.edge_weights)
        W1_inv = np.diag(1.0 / self.edge_weights)
        
        # Weighted Hodge Laplacians
        Delta_0 = self.B1 @ W1 @ self.B1.T
        
        if len(self.faces) > 0:
            W2 = np.diag(self.face_weights)
            Delta_1_down = W1 @ self.B1.T @ self.B1
            Delta_1_up = self.B2 @ W2 @ self.B2.T @ W1_inv
            Delta_1 = Delta_1_down + Delta_1_up
            Delta_2 = self.B2.T @ W1_inv @ self.B2 @ W2
        else:
            Delta_1 = W1 @ self.B1.T @ self.B1
            Delta_2 = np.zeros((0, 0))

        return Delta_0, Delta_1, Delta_2

    def to_networkx(self) -> nx.Graph:
        G = nx.Graph()
        for n in self.nodes:
            G.add_node(n)
        for (u, v), w in zip(self.edges, self.edge_weights):
            G.add_edge(u, v, weight=w)
        return G

    def get_cell_incidence_dict(self) -> Dict[str, Dict]:
        """Returns adjacency and incidence structures for Cellular Message Passing."""
        # node-to-edge incidence
        node_edges = {n: [] for n in self.nodes}
        for e_idx, (u, v) in enumerate(self.edges):
            node_edges[u].append(e_idx)
            node_edges[v].append(e_idx)

        # edge-to-face incidence
        edge_faces = {e_idx: [] for e_idx in range(len(self.edges))}
        for f_idx, face in enumerate(self.faces):
            m = len(face)
            for i in range(m):
                u, v = face[i], face[(i + 1) % m]
                canonical_e = (min(u, v), max(u, v))
                e_idx = self.edge_to_idx[canonical_e]
                edge_faces[e_idx].append(f_idx)

        return {
            'node_edges': node_edges,
            'edge_faces': edge_faces
        }


def create_barbell_complex(clique_size: int = 6, bridge_length: int = 4) -> CellComplex:
    """
    Creates a Barbell Complex: Two dense cliques (filled with 2-cells / triangles)
    connected by a 1D bridge path of specified length. 
    This is a classic metric over-squashing bottleneck graph.
    """
    G = nx.barbell_graph(clique_size, bridge_length)
    nodes = list(G.nodes())
    edges = list(G.edges())
    
    # Fill cliques with 2-cells (all 3-cliques / triangles in the cliques)
    faces = []
    # Left clique: 0 to clique_size-1
    for u in range(clique_size):
        for v in range(u + 1, clique_size):
            for w in range(v + 1, clique_size):
                faces.append([u, v, w])
                
    # Right clique: nodes from (clique_size + bridge_length) to (2 * clique_size + bridge_length - 1)
    right_start = clique_size + bridge_length
    right_nodes = list(range(right_start, right_start + clique_size))
    for i in range(len(right_nodes)):
        for j in range(i + 1, len(right_nodes)):
            for k in range(j + 1, len(right_nodes)):
                faces.append([right_nodes[i], right_nodes[j], right_nodes[k]])
                
    return CellComplex(nodes=nodes, edges=edges, faces=faces)


def create_ring_of_cliques_complex(num_cliques: int = 5, clique_size: int = 5) -> CellComplex:
    """
    Creates a Ring of Cliques complex: A ring of dense 2-complex cliques connected by single bottleneck edges.
    """
    G = nx.ring_of_cliques(num_cliques, clique_size)
    nodes = list(G.nodes())
    edges = list(G.edges())
    
    # Add triangles within each clique
    faces = []
    for c in range(num_cliques):
        c_nodes = list(range(c * clique_size, (c + 1) * clique_size))
        for i in range(len(c_nodes)):
            for j in range(i + 1, len(c_nodes)):
                for k in range(j + 1, len(c_nodes)):
                    faces.append([c_nodes[i], c_nodes[j], c_nodes[k]])
                    
    return CellComplex(nodes=nodes, edges=edges, faces=faces)


def create_tree_cycle_complex(depth: int = 3, branching: int = 2) -> CellComplex:
    """
    Creates a balanced tree where leaf nodes form closed cycles (2-cells),
    simulating hierarchical bottlenecking with higher-order loops.
    """
    G = nx.balanced_tree(branching, depth)
    nodes = list(G.nodes())
    edges = list(G.edges())
    
    # Identify leaves and add triangle faces to pairs of sibling leaves
    leaves = [n for n in G.nodes() if G.degree(n) == 1 and n != 0]
    faces = []
    for i in range(0, len(leaves) - 1, 2):
        u, v = leaves[i], leaves[i+1]
        # find common parent
        parent = list(G.neighbors(u))[0]
        edges.append((u, v))
        faces.append([parent, u, v])
        
    return CellComplex(nodes=nodes, edges=edges, faces=faces)
