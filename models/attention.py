# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 23:28:33 2025

@author: 李明明
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .encoders import TimePositionEncoder

class Attention(nn.Module):
    """
    Multi-head Attention Mechanism with Temporal and Positional Encoding
    Enhanced with time-aware attention and positional decay
    """
    
    def __init__(self, in_dim, num_heads, layer_idx, config):
        """
        Initialize attention layer
        
        Args:
            in_dim (int): Input dimension
            num_heads (int): Number of attention heads
            layer_idx (int): Layer index for parameter sharing
            config (TPGNNConfig): Configuration object
        """
        super().__init__()
        self.num_heads = num_heads
        self.layer_idx = layer_idx
        self.head_dim = in_dim // num_heads
        self.config = config
        
        # Linear transformations for query, key, value
        self.query = nn.Linear(in_dim, in_dim)
        self.key = nn.Linear(in_dim, in_dim)
        self.value = nn.Linear(in_dim, in_dim)
        
        # Time and position encoding
        self.time_position_encoder = TimePositionEncoder(in_dim, config)
        self.norm = nn.LayerNorm(in_dim, eps=config.layer_norm_eps)
        
        # Position decay parameters
        if config.position_decay:
            self.log_decay_factor = nn.Parameter(torch.tensor(0.1))
        
        # Time-aware attention parameters
        if config.time_aware_attention:
            self.time_mlp = nn.Sequential(
                nn.Linear(1, in_dim // 4),
                nn.GELU(),
                nn.Linear(in_dim // 4, num_heads)
            )
            # Initialize time MLP weights
            nn.init.xavier_uniform_(self.time_mlp[0].weight)
            nn.init.zeros_(self.time_mlp[0].bias)
            nn.init.xavier_uniform_(self.time_mlp[2].weight)
            nn.init.zeros_(self.time_mlp[2].bias)
        
    def forward(self, node_emb, neighbor_embs, delta_t, position_indices, src_time_emb):
        """
        Forward pass for attention mechanism
        
        Args:
            node_emb (torch.Tensor): Source node embeddings [batch_size, embed_dim]
            neighbor_embs (torch.Tensor): Neighbor embeddings [batch_size, num_neighbors, embed_dim]
            delta_t (torch.Tensor): Time differences [batch_size, num_neighbors]
            position_indices (torch.Tensor): Position indices [batch_size, num_neighbors]
            src_time_emb (torch.Tensor): Source node time embeddings [batch_size, embed_dim]
            
        Returns:
            torch.Tensor: Aggregated embeddings [batch_size, embed_dim]
        """
        batch_size, num_neighbors, _ = neighbor_embs.shape
        
        # Add temporal and positional features to neighbor embeddings
        neighbor_embs = self.time_position_encoder(
            neighbor_embs, delta_t, position_indices, src_time_emb
        )
        neighbor_embs = self.norm(neighbor_embs)
        
        # Reshape for multi-head attention
        # Query: [batch_size, 1, num_heads, head_dim]
        q = self.query(node_emb).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Key: [batch_size, num_neighbors, num_heads, head_dim]
        k = self.key(neighbor_embs).view(batch_size, num_neighbors, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Value: [batch_size, num_neighbors, num_heads, head_dim]
        v = self.value(neighbor_embs).view(batch_size, num_neighbors, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention logits
        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        
        # Position decay mechanism - logarithmic decay
        if self.config.position_decay and self.config.position_encode and num_neighbors > 0:
            # decay = 1/(1 + decay_factor * log(1+position))
            decay = 1.0 / (1.0 + self.log_decay_factor * torch.log(1 + position_indices.float().unsqueeze(1)))
            decay = decay.unsqueeze(1)  # Add head dimension
            attn_logits = attn_logits * decay
        
        # Time-aware attention bias
        if self.config.time_aware_attention and not self.config.ablation_no_time:
            # Convert time differences to attention bias
            time_deltas = delta_t.unsqueeze(1)  # [batch, 1, num_neighbors]
            time_bias = self.time_mlp(time_deltas.unsqueeze(-1))  # [batch, num_heads, num_neighbors]
            time_bias = time_bias.transpose(1, 2)  # [batch, num_neighbors, num_heads]
            time_bias = time_bias.unsqueeze(1)  # [batch, 1, num_neighbors, num_heads]
            time_bias = time_bias.permute(0, 3, 1, 2)  # [batch, num_heads, 1, num_neighbors]
            
            # Apply time bias to attention logits
            attn_logits = attn_logits + time_bias
        
        # Compute attention weights
        attn_weights = F.softmax(attn_logits, dim=-1)
        
        # Neighbor dropout for regularization
        if self.config.neighbor_dropout > 0 and self.training:
            dropout_mask = torch.ones_like(attn_weights).bernoulli_(1 - self.config.neighbor_dropout)
            attn_weights = attn_weights * dropout_mask
            # Renormalize after dropout
            attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Apply attention to values
        aggregated = torch.matmul(attn_weights, v).transpose(1, 2)
        
        # Combine multi-head outputs
        aggregated = aggregated.reshape(batch_size, aggregated.size(1), -1)
        aggregated = aggregated.squeeze(1)  # Remove middle dimension
        
        return aggregated