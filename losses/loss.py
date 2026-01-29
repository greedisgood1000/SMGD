"""
SMGD Loss Functions (Section 4)

Total loss (Eq. 16):
    L_total = L_nondeg + λ_M * L_modal + λ_D * L_diag

where:
    L_nondeg: Non-degeneracy constraint (Eq. 9)
    L_modal = L_align + ε_2 * L_decoup (Eqs. 12, 13)
    L_diag = L_core + ε_3 * L_short (Eq. 14)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple


class LossConfig:
    """Configuration for SMGD loss weights."""
    
    def __init__(self, args):
        # Primary weights (λ_M, λ_D in paper)
        self.lambda_M = args.lambda_M
        self.lambda_D = args.lambda_D
        # Internal weights (ε_1, ε_2, ε_3 in paper)
        self.eps_1 = args.eps_1  # variance vs decorrelation
        self.eps_2 = args.eps_2  # alignment vs decoupling
        self.eps_3 = args.eps_3  # core vs short


class NonDegeneracyLoss(nn.Module):
    """Non-degeneracy Loss (Section 4.1, Eq. 9)."""
    
    def __init__(self, eps_1=1e-3, eps=1e-4):
        super().__init__()
        self.eps_1 = eps_1
        self.eps = eps
    
    def forward(self, representations: list) -> Tuple[torch.Tensor, Dict]:
        # Variance term: -Σ_j log(Cov(Z_A)_jj + ε)
        L_var = sum(-torch.log(z.var(dim=0) + self.eps).mean() for z in representations)
        
        # Decorrelation term: Σ_{i≠j} Cov(Z_A)²_ij
        L_decor = 0
        for z in representations:
            z_c = z - z.mean(dim=0, keepdim=True)
            cov = (z_c.T @ z_c) / (z.shape[0] - 1)
            off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
            L_decor += off_diag / z.shape[1]
        
        total = L_var + self.eps_1 * L_decor
        return total, {'L_var': L_var.item(), 'L_decor': L_decor.item()}


class ModalityLoss(nn.Module):
    """Modality-Axis Loss (Section 4.2, Eqs. 12-13)."""
    
    def __init__(self, eps_2=100.0, eps=1e-8):
        super().__init__()
        self.eps_2 = eps_2
        self.eps = eps
    
    def gw_alignment(self, z_v1: torch.Tensor, z_v2: torch.Tensor) -> torch.Tensor:
        """Normalized Gromov-Wasserstein alignment (Eq. 12)."""
        N = z_v1.shape[0]
        D_v1 = torch.cdist(z_v1, z_v1, p=2)
        D_v2 = torch.cdist(z_v2, z_v2, p=2)
        D_v1 = D_v1 / (D_v1.norm(p='fro') + self.eps)
        D_v2 = D_v2 / (D_v2.norm(p='fro') + self.eps)
        return ((D_v1 - D_v2) ** 2).sum() / (N ** 2)
    
    def decoupling(self, z_v1: torch.Tensor, z_v2: torch.Tensor) -> torch.Tensor:
        """Cross-modal independence (Eq. 13)."""
        z_v1_c = z_v1 - z_v1.mean(dim=0, keepdim=True)
        z_v2_c = z_v2 - z_v2.mean(dim=0, keepdim=True)
        cross_cov = (z_v1_c.T @ z_v2_c) / (z_v1.shape[0] - 1)
        return cross_cov.pow(2).sum()
    
    def forward(self, v1: Dict, v2: Dict) -> Tuple[torch.Tensor, Dict]:
        # L_align for shared subspaces (Z_S, Z_I)
        L_align = self.gw_alignment(v1['z_s'], v2['z_s']) + self.gw_alignment(v1['z_i'], v2['z_i'])
        
        # L_decoup for specific subspaces (Z_C, Z_N)
        L_decoup = self.decoupling(v1['z_c'], v2['z_c']) + self.decoupling(v1['z_n'], v2['z_n'])
        
        total = L_align + self.eps_2 * L_decoup
        return total, {'L_align': L_align.item(), 'L_decoup': L_decoup.item()}


class DiagnosisLoss(nn.Module):
    """Diagnosis Loss (Section 4.3, Eq. 14-15)."""
    
    def __init__(self, num_classes=2, eps_3=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.eps_3 = eps_3
        self.ce = nn.CrossEntropyLoss()
    
    def forward(self, logits: torch.Tensor, z_short: torch.Tensor, 
                labels: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        # L_core: Cross-entropy for diagnostic core
        L_core = self.ce(logits, labels)
        
        # L_short: Covariance with labels (Eq. 15)
        y = torch.zeros(labels.size(0), self.num_classes, device=labels.device)
        y.scatter_(1, labels.unsqueeze(1), 1)
        z_c = z_short - z_short.mean(dim=0, keepdim=True)
        y_c = y - y.mean(dim=0, keepdim=True)
        cross_cov = (z_c.T @ y_c) / (labels.size(0) - 1)
        L_short = cross_cov.pow(2).sum()
        
        total = L_core + self.eps_3 * L_short
        return total, {'L_core': L_core.item(), 'L_short': L_short.item()}


class SMGDLoss(nn.Module):
    """Complete SMGD Loss (Eq. 16)."""
    
    def __init__(self, config: LossConfig, num_classes=2):
        super().__init__()
        self.lambda_M = config.lambda_M
        self.lambda_D = config.lambda_D
        
        self.nondeg = NonDegeneracyLoss(eps_1=config.eps_1)
        self.modal = ModalityLoss(eps_2=config.eps_2)
        self.diag = DiagnosisLoss(num_classes=num_classes, eps_3=config.eps_3)
    
    def forward(self, output: Dict, labels: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        v1 = {k: output[k][0] for k in ['z_s', 'z_c', 'z_i', 'z_n']}
        v2 = {k: output[k][1] for k in ['z_s', 'z_c', 'z_i', 'z_n']}
        all_z = [output[k][i] for k in ['z_s', 'z_c', 'z_i', 'z_n'] for i in [0, 1]]
        
        L_nondeg, d1 = self.nondeg(all_z)
        L_modal, d2 = self.modal(v1, v2)
        L_diag, d3 = self.diag(output['logits'], output['z_short'], labels)
        
        total = L_nondeg + self.lambda_M * L_modal + self.lambda_D * L_diag
        
        loss_dict = {
            'L_nondeg': L_nondeg.item(),
            'L_modal': (self.lambda_M * L_modal).item(),
            'L_diag': (self.lambda_D * L_diag).item(),
            'total': total.item(),
            **{f'nondeg/{k}': v for k, v in d1.items()},
            **{f'modal/{k}': v for k, v in d2.items()},
            **{f'diag/{k}': v for k, v in d3.items()},
        }
        return total, loss_dict


def create_loss(args):
    """Factory function to create SMGD loss."""
    config = LossConfig(args)
    return config, SMGDLoss(config, num_classes=args.num_classes)
