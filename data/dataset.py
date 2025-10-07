import numpy as np
from collections import defaultdict

class TemporalDataset:
    """
    Temporal Dataset Handler
    Loads and preprocesses temporal graph data with neighbor tracking
    """
    
    def __init__(self, file_path, config):
        """
        Initialize dataset from file
        
        Args:
            file_path (str): Path to dataset file
            config (TPGNNConfig): Configuration object
        """
        self.config = config
        raw_data = np.loadtxt(file_path, dtype=np.int64)
        self._preprocess(raw_data)
        
    def _preprocess(self, raw_data):
        """
        Preprocess raw data into graph structure
        
        Args:
            raw_data (np.array): Raw edge data with timestamps
        """
        # Map nodes to consecutive indices
        all_nodes = np.unique(np.concatenate([raw_data[:,0], raw_data[:,1]]))
        self.node2id = {n:i for i,n in enumerate(all_nodes)}
        self.num_nodes = len(all_nodes)
        
        # Initialize data structures
        self.edges = []
        self.time_dict = {}
        self.node_neighbors = defaultdict(list)
        self.node_degrees = np.zeros(self.num_nodes)  
        self.node_last_time = np.zeros(self.num_nodes)
        
        # Process each edge
        for src, dst, ts in raw_data:
            src_id = self.node2id[src]
            dst_id = self.node2id[dst]
            self.edges.append((src_id, dst_id, ts))
            self.time_dict[(src_id, dst_id)] = ts
            self.node_neighbors[src_id].append((dst_id, ts))
            self.node_degrees[src_id] += 1
            self.node_degrees[dst_id] += 1
            
            # Update last interaction time for nodes
            if ts > self.node_last_time[src_id]:
                self.node_last_time[src_id] = ts
            if ts > self.node_last_time[dst_id]:
                self.node_last_time[dst_id] = ts
        
        # Sort edges by timestamp
        self.edges.sort(key=lambda x: x[2])
        
        # Sort neighbors by timestamp for each node
        for node in self.node_neighbors:
            self.node_neighbors[node].sort(key=lambda x: x[1])
        
    def split_data(self):
        """
        Split data into train, validation, and test sets by time
        
        Returns:
            tuple: (train_edges, val_edges, test_edges)
        """
        n = len(self.edges)
        train_end = int(n * self.config.train_ratio)
        val_end = train_end + int(n * self.config.val_ratio)
        return self.edges[:train_end], self.edges[train_end:val_end], self.edges[val_end:]
    
    def get_historical_neighbors(self, node, timestamp, max_neighbors=None):
        """
        Get historical neighbors sorted by recency (most recent first)
        
        Args:
            node (int): Node index
            timestamp (int): Current timestamp
            max_neighbors (int, optional): Maximum number of neighbors to return
            
        Returns:
            list: Historical neighbor indices
        """
        if max_neighbors is None:
            max_neighbors = self.config.max_position
            
        neighbors = []
        all_neighbors = self.node_neighbors.get(node, [])
        
        # Collect neighbor information with time differences
        neighbor_info = []
        for idx in range(len(all_neighbors)-1, -1, -1):
            n, t = all_neighbors[idx]
            if t < timestamp:  # Ensure historical event
                delta_t = timestamp - t
                neighbor_info.append((n, delta_t))
                if len(neighbor_info) >= max_neighbors:
                    break
        
        # Sort by time difference (ascending: recent neighbors first)
        neighbor_info.sort(key=lambda x: x[1])
        neighbors = [item[0] for item in neighbor_info]
        return neighbors