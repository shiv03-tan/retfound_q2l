"""Pooled linear heads for the P0/P1 baselines (copied to src/pooled_head.py).

P0 (head_type="pooled_shared"):   RETFound tokens -> mean pool -> LayerNorm
                                   -> dropout -> one Linear(1024, 7)
P1 (head_type="pooled_modality"): same, but one Linear(1024, 7) per modality;
                                   the known modality id selects the head.

Drop-in replacement for Q2LDecoder: same call signature
    forward(features, modality_ids=None, return_queries=False) -> (B, 7) logits
where features is the backbone's (B, 1024, Hf, Wf) grid.
"""
from typing import Optional

import torch
import torch.nn as nn


class PooledLinearHead(nn.Module):
    def __init__(self, d_model: int = 1024, num_labels: int = 7,
                 num_modalities: int = 2, per_modality: bool = False,
                 dropout: float = 0.1):
        super().__init__()
        self.per_modality = per_modality
        self.num_labels = num_labels
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        n_heads = num_modalities if per_modality else 1
        self.heads = nn.ModuleList([nn.Linear(d_model, num_labels) for _ in range(n_heads)])

    def forward(self, features: torch.Tensor,
                modality_ids: Optional[torch.Tensor] = None,
                return_queries: bool = False):
        if return_queries:
            raise ValueError("PooledLinearHead has no queries; set query_diversity_weight=0.")
        pooled = self.dropout(self.norm(features.flatten(2).mean(dim=2)))   # (B, d)
        if not self.per_modality:
            return self.heads[0](pooled)
        if modality_ids is None:
            raise ValueError("pooled_modality head needs modality_ids")
        mod = torch.as_tensor(modality_ids, device=pooled.device).long().flatten()
        if mod.numel() == 1:
            mod = mod.expand(pooled.size(0))
        all_logits = torch.stack([h(pooled) for h in self.heads], dim=1)    # (B, M, 7)
        return all_logits[torch.arange(pooled.size(0), device=pooled.device), mod]
