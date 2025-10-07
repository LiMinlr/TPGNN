# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 23:29:11 2025

@author: 李明明
"""

import torch
import torch.nn as nn

class LayerSmoothing(nn.Module):
    """
    Layer Smoothing Module
    Smooths representations between layers to improve training stability
    and gradient flow in deep networks
    """
    
    def __init__(self, alpha, embed_dim, config):
        """
        Initialize layer smoothing
        
        Args:
            alpha (float): Smoothing factor (0-1)
            embed_dim (int): Embedding dimension
            config (TPGNNConfig): Configuration object
        """
        super().__init__()
        self.alpha = alpha
        self.norm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        
    def forward(self, current_emb, previous_emb):
        """
        Apply layer smoothing
        
        Args:
            current_emb (torch.Tensor): Current layer embeddings
            previous_emb (torch.Tensor): Previous layer embeddings
            
        Returns:
            torch.Tensor: Smoothed embeddings
        """
        # Smooth current embeddings with previous ones
        smoothed = current_emb + self.alpha * (previous_emb - current_emb)
        return self.norm(smoothed)