import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .encoders import HierarchicalTimeEncoder, TimePositionEncoder
from .attention import Attention
from .layers import LayerSmoothing

class TPGNN(nn.Module):
    """
    Temporal Positional Graph Neural Network (TPGNN)
    Main model class that integrates temporal and positional encoding with graph neural networks
    """
    
    def __init__(self, num_nodes, config):
        """
        Initialize TPGNN model
        
        Args:
            num_nodes (int): Number of nodes in the graph
            config (TPGNNConfig): Configuration object
        """
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(num_nodes, config.embedding_dim)
        self.time_encoder = HierarchicalTimeEncoder(config.embedding_dim, config)
        
        # Node memory for temporal state
        self.register_buffer('node_memory', torch.zeros(num_nodes, config.embedding_dim))
        self.register_buffer('node_last_time', torch.zeros(num_nodes))
        
        # Layer smoothing for stable training
        self.layer_smoothing_layers = nn.ModuleList([
            LayerSmoothing(config.layer_smoothing_alpha, config.embedding_dim, config)
            for _ in range(config.num_layers)
        ])
        
        # Multi-head attention layers
        self.attn_layers = nn.ModuleList([
            Attention(config.embedding_dim, config.num_heads, i, config)
            for i in range(config.num_layers)
        ])
        
        # Merge layers for combining node and neighbor embeddings
        self.merge_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * config.embedding_dim, config.embedding_dim),
                nn.LayerNorm(config.embedding_dim, eps=config.layer_norm_eps),
                nn.LeakyReLU(0.1),
                nn.Dropout(config.dropout)
            )
            for _ in range(config.num_layers)
        ])
        
        # Residual connections for deep networks
        if config.use_residual:
            self.residual_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(config.embedding_dim, config.embedding_dim),
                    nn.LayerNorm(config.embedding_dim, eps=config.layer_norm_eps),
                    nn.GELU()
                ) for _ in range(config.num_layers)
            ])
        
        # Initialize embeddings
        nn.init.xavier_normal_(self.embedding.weight)
    
    def reset_memory(self, nodes=None):
        """
        Reset node memory states
        
        Args:
            nodes (torch.Tensor, optional): Specific nodes to reset. If None, reset all nodes.
        """
        if nodes is None:
            self.node_memory.zero_()
        else:
            self.node_memory[nodes] = 0
    
    def forward(self, nodes, neighbors_list, delta_t_list, position_indices_list, timestamps):
        """
        Forward pass of TPGNN
        
        Args:
            nodes (torch.Tensor): Source node indices
            neighbors_list (list): List of neighbor tensors for each layer
            delta_t_list (list): List of time difference tensors for each layer
            position_indices_list (list): List of position index tensors for each layer
            timestamps (torch.Tensor): Timestamps for the interactions
            
        Returns:
            torch.Tensor: Updated node embeddings
        """
        timestamps = timestamps.float()
        
        # Initial embeddings from lookup table
        h = self.embedding(nodes)
        memory = self.node_memory[nodes]
        
        # Compute source node time embeddings
        src_time_emb = self.time_encoder(timestamps.unsqueeze(1)).squeeze(1)
        
        previous_representations = [memory]
        
        # Process through each layer
        for i in range(self.config.num_layers):
            # Save input for residual connection
            if self.config.use_residual:
                residual_input = h
            
            # Get current layer inputs
            current_neighbors = neighbors_list[i]
            neighbor_emb = self.embedding(current_neighbors)
            delta_t = delta_t_list[i].float().clamp(min=1e-6)
            position_indices = position_indices_list[i]
            
            # Apply attention mechanism
            agg = self.attn_layers[i](h, neighbor_emb, delta_t, position_indices, src_time_emb)
            
            # Ensure agg is 2D tensor
            if agg.dim() == 3:
                agg = agg.squeeze(1)
                
            # Merge node and aggregated neighbor embeddings
            merged = self.merge_layers[i](torch.cat([h, agg], dim=1)) 
            
            # Add residual connection
            if self.config.use_residual:
                merged = merged + self.residual_mlps[i](residual_input)
            else:
                merged = merged + h
            
            # Get previous representation for smoothing
            if len(previous_representations) > 0:
                previous_emb = previous_representations[-1]
            else:
                previous_emb = h
                
            # Apply layer smoothing
            if not self.config.ablation_no_layer_smoothing:
                h = self.layer_smoothing_layers[i](merged, previous_emb)
            else:
                h = merged
                
            previous_representations.append(h)
            
            # Apply activation between layers (except last layer)
            if i < self.config.num_layers - 1:
                h = F.leaky_relu(h, 0.1)
        
        # Update node memory and timestamps
        self.node_memory[nodes] = h.detach()
        self.node_last_time[nodes] = timestamps.detach()
        
        return h.clamp(-50, 50)  # Prevent numerical instability