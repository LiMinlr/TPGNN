# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 23:28:46 2025

@author: 李明明
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HierarchicalTimeEncoder(nn.Module):
    """
    Hierarchical Time Encoder with multiple frequency bands
    Encodes temporal information using sinusoidal functions at different time scales
    """
    
    def __init__(self, time_dim, config):
        """
        Initialize hierarchical time encoder
        
        Args:
            time_dim (int): Output time embedding dimension
            config (TPGNNConfig): Configuration object
        """
        super().__init__()
        self.config = config
        # Frequency bands for different time scales (minutes, hours, days, weeks)
        self.freq_bands = torch.tensor([1.0/60, 1.0/3600, 1.0/86400, 1.0/604800])
        self.mlp = nn.Sequential(
            nn.Linear(8, time_dim),  # 8 = 4 bands * (sin + cos)
            nn.LayerNorm(time_dim, eps=config.layer_norm_eps),
            nn.GELU(),
            nn.Linear(time_dim, time_dim))
        
    def forward(self, delta_t):
        """
        Encode time differences into embeddings
        
        Args:
            delta_t (torch.Tensor): Time differences in seconds
            
        Returns:
            torch.Tensor: Time embeddings
        """
        # Skip time encoding if ablation study
        if self.config.ablation_no_time:
            return torch.zeros(delta_t.size(0), delta_t.size(1), self.config.embedding_dim, 
                             device=delta_t.device)
        
        # Ensure proper dimensions
        if delta_t.dim() == 1:
            delta_t = delta_t.unsqueeze(0).unsqueeze(-1)
        elif delta_t.dim() == 2:
            delta_t = delta_t.unsqueeze(-1)
        
        # Clamp to avoid numerical issues
        delta_t = delta_t.clamp(min=1e-6)
        
        # Compute cyclical features
        cycles = delta_t * self.freq_bands.to(delta_t.device)
        sin_enc = torch.sin(2 * np.pi * cycles)
        cos_enc = torch.cos(2 * np.pi * cycles)
        
        # Combine sinusoidal features
        combined = torch.cat([sin_enc, cos_enc], dim=-1)
        
        # Transform through MLP
        output = self.mlp(combined)
        return output

class TimePositionEncoder(nn.Module):
    """
    Unified Time-Position Encoder
    Combines temporal and positional information with hierarchical fusion
    """
    
    def __init__(self, in_dim, config):
        """
        Initialize time-position encoder
        
        Args:
            in_dim (int): Input dimension
            config (TPGNNConfig): Configuration object
        """
        super().__init__()
        self.config = config
        self.time_encoder = HierarchicalTimeEncoder(in_dim, config)
        
        # Relative position encoding
        self.position_mlp = nn.Sequential(
            nn.Linear(1, in_dim // 4),
            nn.GELU(),
            nn.Linear(in_dim // 4, in_dim)
        )
        
        # Hierarchical fusion blocks
        self.fusion_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim * 2, in_dim),
                nn.LayerNorm(in_dim, eps=config.layer_norm_eps),
                nn.GELU()
            ) for _ in range(2)
        ])
        
        # Position importance learning
        if config.position_importance:
            self.importance_net = nn.Sequential(
                nn.Linear(in_dim * 2, in_dim),
                nn.GELU(),
                nn.Linear(in_dim, 1),
                nn.Sigmoid()
            )        
        
        self.norm = nn.LayerNorm(in_dim, eps=config.layer_norm_eps)
        
    def forward(self, neighbor_embs, delta_t, position_indices, src_time_emb=None):
        """
        Encode temporal and positional information
        
        Args:
            neighbor_embs (torch.Tensor): Neighbor embeddings
            delta_t (torch.Tensor): Time differences
            position_indices (torch.Tensor): Position indices
            src_time_emb (torch.Tensor, optional): Source node time embeddings
            
        Returns:
            torch.Tensor: Enhanced embeddings with temporal and positional information
        """
        # Time encoding [batch_size, num_neighbors, embed_dim]
        if self.config.ablation_no_time:
            time_feats = torch.zeros_like(neighbor_embs)
        else:
            time_feats = self.time_encoder(delta_t)
        
        # Relative position encoding [batch_size, num_neighbors, embed_dim]
        if self.config.position_encode:
            # Use relative position offset instead of absolute position
            rel_pos = position_indices.float().unsqueeze(-1) / self.config.max_position
            pos_enc = self.position_mlp(rel_pos)
        else:
            pos_enc = torch.zeros_like(time_feats)
            
        # Skip time encoding if ablation study
        if self.config.ablation_no_time:
            fused_emb = pos_enc
        else:
            # Hierarchical fusion mechanism
            fused_emb = time_feats
            for block in self.fusion_blocks:
                # Alternate fusion of time and position information
                combined = torch.cat([fused_emb, pos_enc], dim=-1)
                fused_emb = block(combined) + fused_emb
                
        # Position importance weighting
        if self.config.position_importance and src_time_emb is not None:
            # Expand source node time embeddings to match neighbor count
            src_time_expanded = src_time_emb.unsqueeze(1).expand(-1, neighbor_embs.size(1), -1)
            
            # Compute position importance weights
            importance_input = torch.cat([fused_emb, src_time_expanded], dim=-1)
            importance_weights = self.importance_net(importance_input)
            
            # Apply importance weights
            fused_emb = fused_emb * importance_weights
        
        return neighbor_embs + fused_emb