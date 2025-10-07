import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import time
import psutil
import os
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

from models.tpgnn import TPGNN

class TPGNNTrainer:
    """
    TPGNN Trainer Class
    Handles model training, evaluation, and experimental logging
    """
    
    def __init__(self, dataset, seed, config):
        """
        Initialize trainer
        
        Args:
            dataset (TemporalDataset): Dataset object
            seed (int): Random seed
            config (TPGNNConfig): Configuration object
        """
        self.dataset = dataset
        self.config = config
        self.model = TPGNN(dataset.num_nodes, config).to(config.device)
        self.seed = seed
        
        # Get the split data
        self.train_edges, self.val_edges, self.test_edges = dataset.split_data()
        
        # Adaptive learning rate optimizer
        if config.adaptive_learning_rate:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), 
                lr=config.lr, 
                weight_decay=config.weight_decay,
                betas=(0.9, 0.98),
                eps=1e-8
            )
        else:
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), 
                lr=config.lr, 
                weight_decay=config.weight_decay
            )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            'min', 
            factor=0.5, 
            patience=3
        )
        
        # Training state
        self.reset_interval = 1000
        self.global_step = 0
        self.best_mrr = 0
        
        # Memory tracking
        self.initial_memory = self.get_memory_usage()
    
    def get_memory_usage(self):
        """
        Get current memory usage
        
        Returns:
            float: Memory usage in GB
        """
        if self.config.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() / 1024**3  # GB
        else:
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024**3  # GB
    
    def get_peak_memory_usage(self):
        """
        Get peak memory usage during training
        
        Returns:
            float: Peak memory usage in GB
        """
        if self.config.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() / 1024**3  # GB
        else:
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024**3  # GB
    
    def _get_time_delta(self, src_nodes, neighbor_nodes, batch_timestamps):
        """
        Calculate time differences between source nodes and neighbors
        
        Args:
            src_nodes (list): Source node indices
            neighbor_nodes (list): Neighbor node indices
            batch_timestamps (list): Batch timestamps
            
        Returns:
            torch.Tensor: Time difference tensor
        """
        time_deltas = []
        for src, neighbors, ts in zip(src_nodes, neighbor_nodes, batch_timestamps):
            deltas = [ts - self.dataset.time_dict.get((int(src), int(n)), 0) for n in neighbors]
            time_deltas.append(deltas)
        return torch.FloatTensor(time_deltas).clamp(min=1e-6).to(self.config.device)
    
    def _get_position_indices(self, neighbor_nodes):
        """
        Generate position indices: 0 (most recent), 1, 2, ... (oldest)
        
        Args:
            neighbor_nodes (list): Neighbor node indices
            
        Returns:
            torch.Tensor: Position indices tensor
        """
        position_indices = []
        for neighbors in neighbor_nodes:
            indices = torch.arange(len(neighbors), dtype=torch.long)
            position_indices.append(indices)
        return torch.stack(position_indices).to(self.config.device)

    def _simple_negative_sampling(self, src_nodes):
        """
        Perform negative sampling for training
        
        Args:
            src_nodes (torch.Tensor): Source nodes
            
        Returns:
            torch.Tensor: Negative samples
        """
        # Use nodes from training set as negative candidates
        train_nodes = set()
        for e in self.train_edges:
            train_nodes.add(e[0])
            train_nodes.add(e[1])
        train_nodes = list(train_nodes)
        
        train_edges_set = set((e[0], e[1]) for e in self.train_edges)
        
        negative_samples = []
        for src in src_nodes:
            # Ensure negative samples don't include source node itself
            valid_dst = [n for n in train_nodes if n != src and (src, n) not in train_edges_set]
            if not valid_dst:
                valid_dst = train_nodes
            negative_samples.append(np.random.choice(valid_dst, self.config.num_negatives, replace=True))
        
        return torch.LongTensor(negative_samples).to(self.config.device)
    
    def _prepare_batch(self, batch_edges):
        """
        Prepare batch data for training
        
        Args:
            batch_edges (list): Batch of edges
            
        Returns:
            tuple: Prepared batch data
        """
        src = torch.LongTensor([e[0] for e in batch_edges]).to(self.config.device)
        pos_dst = torch.LongTensor([e[1] for e in batch_edges]).to(self.config.device)
        timestamps = torch.LongTensor([e[2] for e in batch_edges]).to(self.config.device)
        neg_dst = self._simple_negative_sampling(src.cpu().numpy())
        
        neighbor_lists, delta_t_lists, position_indices_lists = [], [], []
        
        for _ in range(self.config.num_layers):
            # Create combined neighbor list with positive and negative samples
            combined = torch.cat([pos_dst.unsqueeze(1), neg_dst], dim=1)
            
            # Calculate time differences
            delta_t = self._get_time_delta(src.cpu().numpy(), combined.cpu().numpy(), timestamps.cpu().numpy())
            
            # Sort by time difference (ascending: recent neighbors first)
            sorted_indices = torch.argsort(delta_t, dim=1)
            
            # Sort neighbors and time differences
            sorted_combined = torch.gather(combined, 1, sorted_indices)
            sorted_delta_t = torch.gather(delta_t, 1, sorted_indices)
            
            # Generate position indices
            position_indices = self._get_position_indices(sorted_combined.cpu().numpy())
            
            neighbor_lists.append(sorted_combined)
            delta_t_lists.append(sorted_delta_t)
            position_indices_lists.append(position_indices)
            
        return src, pos_dst, neg_dst, neighbor_lists, delta_t_lists, position_indices_lists, timestamps

    def train_epoch(self, epoch):
        """
        Train for one epoch
        
        Args:
            epoch (int): Current epoch number
            
        Returns:
            tuple: Average loss and model filename
        """
        self.model.train()
        total_loss = 0
        import random
        random.shuffle(self.train_edges)
        
        batch_iter = tqdm(range(0, len(self.train_edges), self.config.batch_size), desc=f"Epoch {epoch+1}")
        for i, start_idx in enumerate(batch_iter):
            end_idx = start_idx + self.config.batch_size
            batch = self.train_edges[start_idx:end_idx]
            
            # Reset memory periodically
            if i > 0 and i % self.reset_interval == 0:
                reset_nodes = torch.LongTensor([e[0] for e in self.train_edges[start_idx-self.reset_interval:start_idx]]).unique()
                self.model.reset_memory(reset_nodes)
            
            # Prepare batch data
            src, pos_dst, neg_dst, neighbors, delta_ts, position_indices, timestamps = self._prepare_batch(batch)
            
            # Forward pass
            src_emb = self.model(
                src, 
                neighbors, 
                delta_ts, 
                position_indices,
                timestamps
            )
            
            # Main task loss - link prediction
            pos_scores = (src_emb * self.model.embedding(pos_dst)).sum(dim=1)
            neg_scores = (src_emb.unsqueeze(1) * self.model.embedding(neg_dst)).sum(dim=2)
            pos_loss = F.logsigmoid(pos_scores).mean()
            neg_loss = F.logsigmoid(-neg_scores).mean()
            
            # Base loss function
            loss = - (pos_loss + neg_loss)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            total_loss += loss.item()
            self.global_step += 1
            
            # Logging
            if i % 10 == 0:
                postfix = {
                    'Loss': f'{loss.item():.4f}',
                    'PosLoss': f'{-pos_loss.item():.4f}',
                    'NegLoss': f'{-neg_loss.item():.4f}',
                }
                batch_iter.set_postfix(postfix)
                
                # Log to file
                from main import log_message
                log_message(f"Epoch {epoch+1}, Batch {i} - Loss: {loss.item():.4f}, "
                          f"PosLoss: {-pos_loss.item():.4f}, NegLoss: {-neg_loss.item():.4f}", 
                          print_to_console=False)
    
        self.scheduler.step(total_loss)
        
        model_filename = f"best_model_seed_{self.seed}.pth"
        return total_loss / (len(self.train_edges)/self.config.batch_size), model_filename

    def calculate_precision_recall_at_k(self, ranks, k_values):
        """
        Calculate precision and recall at different K values
        
        Args:
            ranks (np.array): Rank positions of true positives
            k_values (list): List of K values to evaluate
            
        Returns:
            tuple: Precision and recall dictionaries
        """
        precision_at_k = {}
        recall_at_k = {}
        
        for k in k_values:
            # Precision@K: Proportion of correct predictions in top K
            precision_at_k[k] = np.mean(ranks <= k)
            
            # Recall@K: Proportion of true positives found in top K
            # For each query, there's only one positive sample, so Recall@K equals Precision@K
            recall_at_k[k] = np.mean(ranks <= k)
        
        return precision_at_k, recall_at_k

    def evaluate(self, edges, mode="val"):
        """
        Evaluate model performance
        
        Args:
            edges (list): Edges to evaluate on
            mode (str): Evaluation mode ("val" or "test")
            
        Returns:
            dict: Evaluation metrics
        """
        self.model.eval()
        ranks = []
        # Use all nodes as candidates
        all_nodes = torch.arange(self.dataset.num_nodes).to(self.config.device)
        
        # Store predictions and labels for PR curve
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            # Reset memory only at start of evaluation to simulate real scenario
            if mode == "val":
                self.model.reset_memory()
            
            for src, dst, ts in tqdm(edges, desc=f"Evaluating {mode}"):
                # Get historical neighbors (sorted by recency)
                hist_neighbors = self.dataset.get_historical_neighbors(src, ts)
                if not hist_neighbors:
                    hist_neighbors = [src]
                
                # Prepare neighbor lists and time differences
                neighbors = []
                delta_t_list = []
                position_indices_list = []
                
                for _ in range(self.config.num_layers):
                    # Convert neighbor list to tensor [1, num_neighbors]
                    neighbor_tensor = torch.LongTensor(hist_neighbors).to(self.config.device).unsqueeze(0)
                    
                    # Calculate actual time differences [1, num_neighbors]
                    deltas = [ts - self.dataset.time_dict.get((src, n), 0) for n in hist_neighbors]
                    delta_t = torch.FloatTensor(deltas).unsqueeze(0).to(self.config.device)
                    
                    # Generate position indices [1, num_neighbors]
                    position_indices = torch.arange(len(hist_neighbors), dtype=torch.long).unsqueeze(0).to(self.config.device)
                    
                    neighbors.append(neighbor_tensor)
                    delta_t_list.append(delta_t)
                    position_indices_list.append(position_indices)
                
                timestamps_tensor = torch.LongTensor([ts]).to(self.config.device)
                
                # Compute source node embeddings
                src_emb = self.model(
                    torch.LongTensor([src]).to(self.config.device), 
                    neighbors, 
                    delta_t_list, 
                    position_indices_list,
                    timestamps_tensor
                )
                
                # Compute scores for all nodes
                candidate_embs = self.model.embedding(all_nodes)
                scores = torch.mm(src_emb, candidate_embs.t()).squeeze(0)
                
                # Get target node rank
                _, sorted_indices = torch.sort(scores, descending=True)
                rank = (sorted_indices == dst).nonzero(as_tuple=True)[0].item() + 1
                ranks.append(rank)
                
                # Store scores and labels for PR curve
                all_scores.extend(scores.cpu().numpy())
                all_labels.extend([1 if i == dst else 0 for i in range(len(all_nodes))])
        
        ranks = np.array(ranks)
        metrics = {
            "MRR": np.mean(1 / ranks),
            "HITS@10": np.mean(ranks <= 10),
            "HITS@20": np.mean(ranks <= 20),
            "HITS@50": np.mean(ranks <= 50)
        }
        
        # Calculate Top-K precision and recall
        precision_at_k, recall_at_k = self.calculate_precision_recall_at_k(ranks, self.config.top_k_values)
        metrics["precision_at_k"] = precision_at_k
        metrics["recall_at_k"] = recall_at_k
        
        # Calculate PR curve
        precision_curve, recall_curve, _ = precision_recall_curve(all_labels, all_scores)
        metrics["pr_auc"] = auc(recall_curve, precision_curve)
        metrics["precision_curve"] = precision_curve
        metrics["recall_curve"] = recall_curve
        
        return metrics

    def plot_precision_recall_curves(self, all_metrics, output_dir="results"):
        """
        Plot Precision-Recall curves for visualization
        
        Args:
            all_metrics (dict): Metrics from all seeds
            output_dir (str): Output directory for plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Plot Top-K Precision curve
        plt.figure(figsize=(10, 6))
        for seed, metrics in all_metrics.items():
            k_values = list(metrics["precision_at_k"].keys())
            precision_values = list(metrics["precision_at_k"].values())
            plt.plot(k_values, precision_values, marker='o', label=f"Seed {seed}")
        
        plt.xlabel('K')
        plt.ylabel('Precision@K')
        plt.title('Precision@K for Different Seeds')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"precision_at_k_seeds.png"))
        plt.close()
        
        # Plot Top-K Recall curve
        plt.figure(figsize=(10, 6))
        for seed, metrics in all_metrics.items():
            k_values = list(metrics["recall_at_k"].keys())
            recall_values = list(metrics["recall_at_k"].values())
            plt.plot(k_values, recall_values, marker='o', label=f"Seed {seed}")
        
        plt.xlabel('K')
        plt.ylabel('Recall@K')
        plt.title('Recall@K for Different Seeds')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"recall_at_k_seeds.png"))
        plt.close()
        
        # Plot Precision-Recall curve
        plt.figure(figsize=(10, 6))
        for seed, metrics in all_metrics.items():
            plt.plot(metrics["recall_curve"], metrics["precision_curve"], label=f"Seed {seed} (AUC = {metrics['pr_auc']:.4f})")
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"pr_curve_seeds.png"))
        plt.close()
        
        # Plot average Precision-Recall curve
        plt.figure(figsize=(10, 6))
        all_recall_curves = [metrics["recall_curve"] for metrics in all_metrics.values()]
        all_precision_curves = [metrics["precision_curve"] for metrics in all_metrics.values()]
        
        # Find longest recall curve length
        max_length = max(len(recall_curve) for recall_curve in all_recall_curves)
        
        # Interpolate all curves to same length
        interp_recall = np.linspace(0, 1, max_length)
        interp_precision = []
        
        for recall_curve, precision_curve in zip(all_recall_curves, all_precision_curves):
            # Reverse curves since precision_recall_curve returns decreasing precision
            recall_curve = np.flip(recall_curve)
            precision_curve = np.flip(precision_curve)
            
            # Interpolate
            interp_prec = np.interp(interp_recall, recall_curve, precision_curve)
            interp_precision.append(interp_prec)
        
        # Calculate mean and standard deviation
        mean_precision = np.mean(interp_precision, axis=0)
        std_precision = np.std(interp_precision, axis=0)
        
        plt.plot(interp_recall, mean_precision, color='b', label='Mean PR curve')
        plt.fill_between(interp_recall, 
                         mean_precision - std_precision, 
                         mean_precision + std_precision, 
                         color='b', alpha=0.2, label='±1 std dev')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Mean Precision-Recall Curve with Standard Deviation')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"mean_pr_curve.png"))
        plt.close()

    def train(self):
        """
        Main training loop with early stopping
        
        Returns:
            tuple: Test metrics, runtime, and peak memory usage
        """
        from main import log_message
        
        patience = 3
        early_stop_counter = 0

        log_message(f"=== OPTIMIZATION CONFIGURATION (Seed: {self.seed}) ===")
        log_message(f"Device: {self.config.device}")
        log_message(f"Total Nodes: {self.dataset.num_nodes}")
        log_message(f"Training Edges: {len(self.train_edges)}, Validation Edges: {len(self.val_edges)}, Test Edges: {len(self.test_edges)}")
        log_message(f"Position Encoding: {'Enabled' if self.config.position_encode else 'Disabled'}")
        log_message(f"Position Decay Type: Logarithmic Decay")
        log_message(f"Time-Aware Attention: {'Enabled' if self.config.time_aware_attention else 'Disabled'}")
        log_message(f"Neighbor Dropout: {self.config.neighbor_dropout}")
        log_message(f"Residual Connections: {'Enabled' if self.config.use_residual else 'Disabled'}")
        log_message(f"Adaptive Learning Rate: {'Enabled' if self.config.adaptive_learning_rate else 'Disabled'}")
        log_message(f"Batch Size: {self.config.batch_size}")
        log_message(f"Negative Samples: {self.config.num_negatives}")

        # Record start time and memory
        start_time = time.time()
        initial_memory = self.get_memory_usage()

        best_mrr = 0
        for epoch in range(self.config.epochs):
            self.model.reset_memory()
            
            loss, model_filename = self.train_epoch(epoch)
            val_metrics = self.evaluate(self.val_edges, mode="val")
            
            log_message(f"Epoch {epoch+1} | Loss: {loss:.4f} | Val MRR: {val_metrics['MRR']:.4f} | "
                  f"HITS@10: {val_metrics['HITS@10']:.4f} | HITS@50: {val_metrics['HITS@50']:.4f}")

            if val_metrics['MRR'] > best_mrr:
                best_mrr = val_metrics['MRR']
                torch.save(self.model.state_dict(), model_filename)
                log_message(f"Model improved, current best validation MRR: {best_mrr:.4f}, model saved to: {model_filename}")
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    log_message(f"Validation MRR not improved for {patience} consecutive epochs, stopping training.")
                    break

        # Record end time and memory
        end_time = time.time()
        peak_memory = self.get_peak_memory_usage()
        
        # Load best model for testing
        self.model.load_state_dict(torch.load(model_filename))
        test_metrics = self.evaluate(self.test_edges, mode="test")
        
        # Calculate total runtime
        total_time = end_time - start_time
        
        log_message(f"\n=== FINAL TEST RESULTS (Seed: {self.seed}) ===")
        log_message(f"Test MRR: {test_metrics['MRR']:.4f}")
        log_message(f"Test HITS@10: {test_metrics['HITS@10']:.4f}")
        log_message(f"Test HITS@20: {test_metrics['HITS@20']:.4f}")
        log_message(f"Test HITS@50: {test_metrics['HITS@50']:.4f}")
        log_message(f"PR-AUC: {test_metrics['pr_auc']:.4f}")
        log_message(f"Total Runtime: {total_time:.2f} seconds")
        log_message(f"Peak Memory Usage: {peak_memory:.2f} GB")
        
        # Print Top-K precision and recall
        log_message("\nTop-K Precision:")
        for k, precision in test_metrics["precision_at_k"].items():
            log_message(f"P@{k}: {precision:.4f}")
        
        log_message("\nTop-K Recall:")
        for k, recall in test_metrics["recall_at_k"].items():
            log_message(f"R@{k}: {recall:.4f}")
        
        return test_metrics, total_time, peak_memory