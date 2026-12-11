import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
from .cell_complex import CellComplex

class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim) or (B, N, in_dim)
        if x.dim() == 3:
            return F.relu(self.linear(torch.matmul(adj_norm.unsqueeze(0), x)))
        return F.relu(self.linear(torch.matmul(adj_norm, x)))


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        self.layers.append(GCNLayer(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(GCNLayer(hidden_dim, hidden_dim))
        self.layers.append(GCNLayer(hidden_dim, out_dim))

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, adj_norm)
        return h


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 2):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.linear = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.Tensor(1, heads, out_dim))
        self.attn_dst = nn.Parameter(torch.Tensor(1, heads, out_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        h = self.linear(x).view(N, self.heads, self.out_dim) # (N, heads, out_dim)
        
        # Self-attention scores
        alpha_src = (h * self.attn_src).sum(dim=-1).permute(1, 0).unsqueeze(-1) # (heads, N, 1)
        alpha_dst = (h * self.attn_dst).sum(dim=-1).permute(1, 0).unsqueeze(1)  # (heads, 1, N)
        
        scores = alpha_src + alpha_dst # (heads, N, N)
        scores = scores.permute(1, 2, 0) # (N, N, heads)
        
        # Mask non-edges
        mask = (adj == 0).unsqueeze(-1)
        scores = scores.masked_fill(mask, -1e9)
        attn = F.softmax(F.leaky_relu(scores, 0.2), dim=1) # (N, N, heads)
        
        # Aggregation
        out = torch.einsum('ijh,jhd->ihd', attn, h).reshape(N, self.heads * self.out_dim)
        return F.elu(out)


class GAT(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        heads = 2
        self.layers.append(GATLayer(in_dim, hidden_dim // heads, heads=heads))
        for _ in range(num_layers - 2):
            self.layers.append(GATLayer(hidden_dim, hidden_dim // heads, heads=heads))
        self.final_linear = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, adj)
        return self.final_linear(h)


class GIN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 4, eps: float = 0.0):
        super().__init__()
        self.eps = nn.Parameter(torch.tensor(eps))
        self.layers = nn.ModuleList()
        self.layers.append(nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ))
        self.layers.append(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        ))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        is_batched = (h.dim() == 3)
        adj_mat = adj.unsqueeze(0) if is_batched else adj
        for mlp in self.layers:
            neighbor_sum = torch.matmul(adj_mat, h)
            h = mlp((1.0 + self.eps) * h + neighbor_sum)
            h = F.relu(h)
        return h


class CellularMessagePassingLayer(nn.Module):
    """
    Cellular Weisfeiler-Lehman (CWN) Message Passing Layer:
    Passes messages simultaneously across 0-cells, 1-cells, and 2-cells using
    boundary operators B1, B2 and Hodge Laplacians.
    """
    def __init__(self, node_dim: int, edge_dim: int, face_dim: int):
        super().__init__()
        # Node update
        self.w_node_self = nn.Linear(node_dim, node_dim)
        self.w_node_adj = nn.Linear(node_dim, node_dim)
        self.w_node_from_edge = nn.Linear(edge_dim, node_dim)
        
        # Edge update
        self.w_edge_self = nn.Linear(edge_dim, edge_dim)
        self.w_edge_from_node = nn.Linear(node_dim, edge_dim)
        self.w_edge_down = nn.Linear(edge_dim, edge_dim)
        self.w_edge_up = nn.Linear(edge_dim, edge_dim)
        self.w_edge_from_face = nn.Linear(face_dim, edge_dim)
        
        # Face update
        self.w_face_self = nn.Linear(face_dim, face_dim)
        self.w_face_from_edge = nn.Linear(edge_dim, face_dim)

    def forward(
        self, 
        h0: torch.Tensor, 
        h1: torch.Tensor, 
        h2: torch.Tensor,
        B1: torch.Tensor, 
        B2: torch.Tensor, 
        Delta_1_down: torch.Tensor, 
        Delta_1_up: torch.Tensor,
        A0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        is_batched = (h0.dim() == 3)
        
        # Expand matrices for batched matmul if needed
        A0_mat = A0.unsqueeze(0) if is_batched else A0
        B1_abs = torch.abs(B1).unsqueeze(0) if is_batched else torch.abs(B1)
        B1_abs_t = torch.abs(B1).t().unsqueeze(0) if is_batched else torch.abs(B1).t()
        D_down = Delta_1_down.unsqueeze(0) if is_batched else Delta_1_down
        D_up = Delta_1_up.unsqueeze(0) if is_batched else Delta_1_up
        B2_abs = torch.abs(B2).unsqueeze(0) if is_batched else torch.abs(B2)
        B2_abs_t = torch.abs(B2).t().unsqueeze(0) if is_batched else torch.abs(B2).t()
        
        # 1. Update 0-cells (nodes)
        msg_node_adj = torch.matmul(A0_mat, self.w_node_adj(h0))
        msg_node_edge = torch.matmul(B1_abs, self.w_node_from_edge(h1))
        h0_next = F.relu(self.w_node_self(h0) + msg_node_adj + msg_node_edge)

        # 2. Update 1-cells (edges)
        msg_edge_node = torch.matmul(B1_abs_t, self.w_edge_from_node(h0))
        msg_edge_down = torch.matmul(D_down, self.w_edge_down(h1))
        
        has_faces = (h2.size(-2) > 0 if is_batched else h2.size(0) > 0) and B2.size(1) > 0
        if has_faces:
            msg_edge_up = torch.matmul(D_up, self.w_edge_up(h1))
            msg_edge_face = torch.matmul(B2_abs, self.w_edge_from_face(h2))
        else:
            msg_edge_up = torch.zeros_like(h1)
            msg_edge_face = torch.zeros_like(h1)
            
        h1_next = F.relu(self.w_edge_self(h1) + msg_edge_node + msg_edge_down + msg_edge_up + msg_edge_face)

        # 3. Update 2-cells (faces)
        if has_faces:
            msg_face_edge = torch.matmul(B2_abs_t, self.w_face_from_edge(h1))
            h2_next = F.relu(self.w_face_self(h2) + msg_face_edge)
        else:
            h2_next = h2

        return h0_next, h1_next, h2_next


class CellularNeuralNetwork(nn.Module):
    """
    Multi-layer Cellular Neural Network (CWN) operating on 2-cell complexes.
    """
    def __init__(self, node_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(hidden_dim, hidden_dim)
        self.face_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.layers = nn.ModuleList([
            CellularMessagePassingLayer(hidden_dim, hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])
        
        self.out_head = nn.Linear(hidden_dim, out_dim)

    def forward(self, complex_data: dict, x_node: torch.Tensor) -> torch.Tensor:
        B1 = complex_data['B1']
        B2 = complex_data['B2']
        Delta_1_down = complex_data['Delta_1_down']
        Delta_1_up = complex_data['Delta_1_up']
        A0 = complex_data['A0']
        
        is_batched = (x_node.dim() == 3)
        B_size = x_node.size(0) if is_batched else 1
        N = x_node.size(1) if is_batched else x_node.size(0)
        E = B1.size(1)
        F_num = B2.size(1)

        h0 = self.node_proj(x_node) # (B, N, H) or (N, H)
        
        if is_batched:
            B1_abs_t = torch.abs(B1).t().unsqueeze(0)
            h1_init = torch.matmul(B1_abs_t, h0) / 2.0
            h1 = self.edge_proj(h1_init)
            
            if F_num > 0:
                B2_abs_t = torch.abs(B2).t().unsqueeze(0)
                h2_init = torch.matmul(B2_abs_t, h1) / 3.0
                h2 = self.face_proj(h2_init)
            else:
                h2 = torch.zeros((B_size, 0, h0.size(-1)), device=x_node.device)
        else:
            h1_init = torch.matmul(torch.abs(B1).t(), h0) / 2.0
            h1 = self.edge_proj(h1_init)
            
            if F_num > 0:
                h2_init = torch.matmul(torch.abs(B2).t(), h1) / 3.0
                h2 = self.face_proj(h2_init)
            else:
                h2 = torch.zeros((0, h0.size(1)), device=x_node.device)

        for layer in self.layers:
            h0, h1, h2 = layer(h0, h1, h2, B1, B2, Delta_1_down, Delta_1_up, A0)

        return self.out_head(h0)

