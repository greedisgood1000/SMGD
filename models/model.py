"""SMGD: Structured Multi-modal Graph Disentanglement for Psychiatric Diagnosis"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch


class ResidualGatedGraphConv(nn.Module):
    """Residual Gated Graph Convolution (Appendix C, Eq. 45)."""
    
    def __init__(self, hidden_dim, edge_dim=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W_h = nn.Linear(hidden_dim, hidden_dim)
        self.W_e = nn.Linear(edge_dim, hidden_dim)
        self.gate_nn = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index, edge_attr=None):
        row, col = edge_index
        h_transformed = self.W_h(x)
        
        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            e_transformed = self.W_e(edge_attr)
        else:
            e_transformed = torch.zeros(edge_index.size(1), self.hidden_dim, device=x.device)
        
        h_i, h_j = x[row], x[col]
        if edge_attr is not None:
            gate_input = torch.cat([h_i, h_j, edge_attr], dim=-1)
        else:
            gate_input = torch.cat([h_i, h_j, torch.zeros(edge_index.size(1), 1, device=x.device)], dim=-1)
        
        eta = self.gate_nn(gate_input)
        message = eta * (h_transformed[row] + e_transformed)
        
        aggr = torch.zeros_like(x)
        aggr = aggr.scatter_add(0, col.unsqueeze(-1).expand_as(message), message)
        
        out = F.relu(x + self.bn(aggr))
        return self.dropout(out)


class GlobalTransformer(nn.Module):
    """Global Transformer Layer (Appendix C, Eq. 47)."""
    
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch):
        x_dense, mask = to_dense_batch(x, batch)
        key_padding_mask = ~mask
        residual = x_dense
        attn_out, _ = self.attn(x_dense, x_dense, x_dense, key_padding_mask=key_padding_mask)
        x_dense = self.norm(residual + self.dropout(attn_out))
        return x_dense[mask]


class GPSLayer(nn.Module):
    """GPS Layer: Hybrid Local-Global Message Passing (Appendix C, Eq. 48)."""
    
    def __init__(self, hidden_dim, edge_dim=1, num_heads=4, dropout=0.1):
        super().__init__()
        self.local_mpnn = ResidualGatedGraphConv(hidden_dim, edge_dim, dropout)
        self.global_attn = GlobalTransformer(hidden_dim, num_heads, dropout)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        x_local = self.local_mpnn(x, edge_index, edge_attr)
        x_global = self.global_attn(x, batch)
        alpha = torch.sigmoid(self.alpha)
        return self.norm(alpha * x_local + (1 - alpha) * x_global)


class ProjectionHead(nn.Module):
    """Projection head for subspace mapping (Appendix C, Eq. 52)."""
    
    def __init__(self, input_dim, output_dim, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_dim)
        )

    def forward(self, x):
        return self.proj(x)


class GraphEncoder(nn.Module):
    """
    Graph Encoder with Hierarchical Disentanglement (Section 3.2, Appendix C).
    
    Factorizes representations into four subspaces (Eq. 2):
        Z^(v) = [Z_S^(v), Z_C^(v), Z_I^(v), Z_N^(v)]
    """

    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers, dropout, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.gps_layers = nn.ModuleList([
            GPSLayer(hidden_dim, edge_dim=1, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Stage 1: Diagnosis axis (Eq. 49)
        self.diag_splitter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )

        # Stage 2: Modality axis for core (Eq. 50)
        self.modal_splitter_core = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )

        # Stage 2: Modality axis for shortcut (Eq. 51)
        self.modal_splitter_short = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )

        # Projection heads for four subspaces
        self.proj_s = ProjectionHead(hidden_dim, latent_dim, dropout)
        self.proj_c = ProjectionHead(hidden_dim, latent_dim, dropout)
        self.proj_i = ProjectionHead(hidden_dim, latent_dim, dropout)
        self.proj_n = ProjectionHead(hidden_dim, latent_dim, dropout)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = self.input_proj(x)
        
        for gps_layer in self.gps_layers:
            x = gps_layer(x, edge_index, edge_attr, batch)

        # Stage 1: Diagnosis axis
        diag_split = self.diag_splitter(x)
        h_core, h_short = diag_split.chunk(2, dim=-1)

        # Stage 2: Modality axis
        h_s, h_c = self.modal_splitter_core(h_core).chunk(2, dim=-1)
        h_i, h_n = self.modal_splitter_short(h_short).chunk(2, dim=-1)

        # Project and pool
        return {
            'z_s': global_mean_pool(self.proj_s(h_s), batch),
            'z_c': global_mean_pool(self.proj_c(h_c), batch),
            'z_i': global_mean_pool(self.proj_i(h_i), batch),
            'z_n': global_mean_pool(self.proj_n(h_n), batch),
        }


class Classifier(nn.Module):
    """MLP Classifier (Appendix C, Eq. 53)."""
    
    def __init__(self, input_dim, hidden_dim, num_classes, dropout):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.fc(x)


class SMGD(nn.Module):
    """
    SMGD: Structured Multi-modal Graph Disentanglement (Figure 2).
    
    Total loss (Eq. 16):
        L_total = L_nondeg + λ_M * L_modal + λ_D * L_diag
    """
    
    def __init__(self, input_dim, hidden_dim, latent_dim, num_classes, num_layers, dropout, num_heads=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_v1 = GraphEncoder(input_dim, hidden_dim, latent_dim, num_layers, dropout, num_heads)
        self.encoder_v2 = GraphEncoder(input_dim, hidden_dim, latent_dim, num_layers, dropout, num_heads)
        self.classifier = Classifier(latent_dim * 4, hidden_dim, num_classes, dropout)

    def forward(self, graph_v1, graph_v2):
        out_v1 = self.encoder_v1(graph_v1)
        out_v2 = self.encoder_v2(graph_v2)

        # Diagnostic core: Z_core = [Z_S^(v1), Z_S^(v2), Z_C^(v1), Z_C^(v2)]
        z_core = torch.cat([out_v1['z_s'], out_v2['z_s'], out_v1['z_c'], out_v2['z_c']], dim=-1)
        logits = self.classifier(z_core)

        # Shortcut components: Z_short
        z_short = torch.cat([out_v1['z_i'], out_v2['z_i'], out_v1['z_n'], out_v2['z_n']], dim=-1)

        return {
            'logits': logits,
            'z_s': [out_v1['z_s'], out_v2['z_s']],
            'z_c': [out_v1['z_c'], out_v2['z_c']],
            'z_i': [out_v1['z_i'], out_v2['z_i']],
            'z_n': [out_v1['z_n'], out_v2['z_n']],
            'z_core': z_core,
            'z_short': z_short,
        }
