# -*- coding: utf-8 -*-
"""
Custom graph backbone network (AMGN) + adaptive highway-gated fusion (HGF).
Model definition module.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
try:
    from torch_scatter import scatter
except ImportError:
    from torch_geometric.utils import scatter


# ==========================================
# 1. Custom graph attention convolution backbone with adaptive alignment (AMGN + DFA)
# ==========================================
class MolecularAttentionConv(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_channels):
        super().__init__(aggr='add', node_dim=0)
        self.lin_src = nn.Linear(in_channels, out_channels)
        self.lin_dst = nn.Linear(in_channels, out_channels)
        self.lin_edge = nn.Linear(edge_channels, out_channels)

        self.att = nn.Parameter(torch.Tensor(1, out_channels))
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        h_j = self.lin_src(x_j)
        h_i = self.lin_dst(x_i)
        h_e = self.lin_edge(edge_attr)
        alpha = torch.tanh(h_i + h_j + h_e)
        alpha = (alpha * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, num_nodes=size_i)
        return alpha.unsqueeze(-1) * h_j


class CustomAttentiveGNNBackbone(nn.Module):
    def __init__(self, in_channels, hidden_channels, edge_channels, num_layers=4, num_timesteps=3, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps

        self.node_init = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.SiLU()
        )

        self.convs = nn.ModuleList()
        self.grus = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(MolecularAttentionConv(hidden_channels, hidden_channels, edge_channels))
            self.grus.append(nn.GRUCell(hidden_channels, hidden_channels))

        self.pool_gru = nn.GRUCell(hidden_channels, hidden_channels)
        self.pool_attn = nn.Sequential(
            nn.Linear(hidden_channels * 2, 1),
            nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.dropout(self.node_init(x))
        for i in range(self.num_layers):
            msg = self.convs[i](h, edge_index, edge_attr)
            msg = self.dropout(msg)
            h = self.grus[i](msg, h)

        g_emb = scatter(h, batch, dim=0, reduce='sum')
        for _ in range(self.num_timesteps):
            g_broadcast = g_emb[batch]
            combined = torch.cat([h, g_broadcast], dim=-1)
            attn_weights = self.pool_attn(combined)
            attn_weights = softmax(attn_weights, batch, num_nodes=g_emb.size(0))
            aggregated_msg = scatter(h * attn_weights, batch, dim=0, reduce='sum')
            g_emb = self.pool_gru(aggregated_msg, g_emb)

        return g_emb


class HighwayGatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.tradeoff = nn.Parameter(torch.zeros(1))
        self.gate_g = nn.Linear(dim, dim)
        self.gate_f = nn.Linear(dim, dim)
        self.interact_proj = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Dropout(0.1)
        )

    def forward(self, g_emb, f_emb):
        raw_concat = torch.cat([g_emb, f_emb], dim=-1)
        g_gate = torch.sigmoid(self.gate_f(f_emb))
        f_gate = torch.sigmoid(self.gate_g(g_emb))
        g_gated = g_emb * g_gate
        f_gated = f_emb * f_gate
        gated_concat = torch.cat([g_gated, f_gated], dim=-1)
        gated_proj = self.interact_proj(gated_concat)
        return raw_concat + torch.tanh(self.tradeoff) * gated_proj


class UltimateHybridModel(nn.Module):
    def __init__(self, node_in, edge_in, global_in):
        super().__init__()
        self.global_in_dim = global_in
        self.gnn = CustomAttentiveGNNBackbone(node_in, 320, edge_in, num_layers=4, num_timesteps=3, dropout=0.1)
        self.global_proj = nn.Sequential(
            nn.Linear(self.global_in_dim, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(1024, 320), nn.SiLU()
        )
        self.fusion = HighwayGatedFusion(dim=320)
        self.head = nn.Sequential(nn.Linear(640, 512), nn.SiLU(), nn.Dropout(0.2), nn.Linear(512, 1))

    def forward(self, x, edge_index, edge_attr, batch, g_feat):
        if g_feat.shape[1] > self.global_in_dim:
            g_feat = g_feat[:, :self.global_in_dim]
        elif g_feat.shape[1] < self.global_in_dim:
            padding = torch.zeros(g_feat.shape[0], self.global_in_dim - g_feat.shape[1], dtype=g_feat.dtype, device=g_feat.device)
            g_feat = torch.cat([g_feat, padding], dim=1)

        g_emb = self.gnn(x, edge_index, edge_attr, batch)
        f_emb = self.global_proj(g_feat)
        combined = self.fusion(g_emb, f_emb)
        return self.head(combined), combined
