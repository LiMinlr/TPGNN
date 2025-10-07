import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import random
from collections import defaultdict
import math
import os
import json
import time
import psutil
import GPUtil
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

# ==================== CONFIGURATION CLASS ====================
class TPGNNConfig:
    """
    Configuration class for TPGNN (Temporal Positional Graph Neural Network)
    Contains all hyperparameters and experimental settings
    """
    
    # Data configuration
    data_path = "Dataset/UCI.txt"
    train_ratio = 0.8
    val_ratio = 0.1
    
    # Model architecture
    embedding_dim = 128
    memory_dim = 128
    num_layers = 2
    num_heads = 4
    time_dim = 128
    max_position = 5000
    
    # Training parameters
    batch_size = 256
    num_negatives = 30
    lr = 0.001
    epochs = 30
    dropout = 0.4
    weight_decay = 1e-3
    grad_clip = 5.0
    
    # Advanced features
    layer_smoothing_alpha = 0.9
    layer_smoothing_depth = 2
    position_encode = True
    time_position_fusion = "hierarchical"
    position_decay = True
    relative_position = True
    position_importance = True
    adaptive_learning_rate = True
    layer_norm_eps = 1e-5
    use_residual = True
    time_aware_attention = False
    neighbor_dropout = 0.2
    
    # Ablation studies
    ablation_no_layer_smoothing = False
    ablation_no_time = False
    
    # Evaluation parameters
    top_k_values = [1, 5, 10, 20, 50, 100]
    
    @property
    def device(self):
        """Automatically determine device (CUDA GPU or CPU)"""
        return "cuda" if torch.cuda.is_available() else "cpu"

# ==================== GLOBAL CONFIGURATION ====================
config = TPGNNConfig()
dataset_name = os.path.basename(config.data_path).split('.')[0]
log_file = f"{dataset_name}_log.txt"

def log_message(message, print_to_console=True):
    """
    Log message to file and optionally print to console
    
    Args:
        message (str): Message to log
        print_to_console (bool): Whether to print to console
    """
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")
    
    if print_to_console:
        print(message)

def set_random_seed(seed=42):
    """
    Set random seeds for reproducibility
    
    Args:
        seed (int): Random seed value
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ==================== IMPORT MODEL COMPONENTS ====================
# Import these after defining config to avoid circular imports
from models.tpgnn import TPGNN
from training.trainer import TPGNNTrainer

# We'll import TemporalDataset later to avoid circular imports

# ==================== MAIN PROGRAM FUNCTIONS ====================
def get_hardware_info():
    """
    Get hardware information (CPU, GPU, RAM)
    
    Returns:
        dict: Hardware information dictionary
    """
    info = {}
    
    # CPU information
    info["CPU"] = {
        "cores": psutil.cpu_count(logical=False),
        "threads": psutil.cpu_count(logical=True)
    }
    
    # GPU information
    info["GPU"] = []
    try:
        gpus = GPUtil.getGPUs()
        for gpu in gpus:
            info["GPU"].append({
                "name": gpu.name,
                "memory_total": f"{gpu.memoryTotal} MB"
            })
    except:
        info["GPU"] = "No GPU detected"
    
    # Memory information
    virtual_memory = psutil.virtual_memory()
    info["RAM"] = {
        "total": f"{virtual_memory.total / (1024**3):.2f} GB"
    }
    
    return info

def save_results_to_txt(result_data, filename):
    """
    Save experimental results to TXT file
    
    Args:
        result_data (dict): Results dictionary
        filename (str): Output filename
    """
    with open(filename, "w", encoding="utf-8") as f:
        f.write("=== TPGNN EXPERIMENT RESULTS SUMMARY ===\n")
        f.write(f"Experiment Time: {result_data['timestamp']}\n")
        f.write(f"Seeds Used: {result_data['seeds']}\n\n")
        
        f.write("=== HARDWARE INFORMATION ===\n")
        f.write(f"CPU: {result_data['hardware']['CPU']['cores']} cores, {result_data['hardware']['CPU']['threads']} threads\n")
        if isinstance(result_data['hardware']['GPU'], list) and result_data['hardware']['GPU']:
            for i, gpu in enumerate(result_data['hardware']['GPU']):
                f.write(f"GPU {i}: {gpu['name']}, Memory: {gpu['memory_total']}\n")
        else:
            f.write("GPU: None\n")
        f.write(f"RAM: {result_data['hardware']['RAM']['total']}\n\n")
        
        f.write("=== PERFORMANCE METRICS ===\n")
        for metric, result in result_data['summary'].items():
            f.write(f"{metric}: {result}\n")
        
        f.write("\n=== Top-K Recall ===\n")
        for k, result in result_data['recall_summary'].items():
            f.write(f"R@{k}: {result}\n")
        
        f.write(f"\n=== RESOURCE USAGE ===\n")
        f.write(f"Batch Size: {result_data['batch_size']}\n")
        f.write(f"Negative Samples: {result_data['num_negatives']}\n")
        
        f.write("\n=== DETAILED RESULTS ===\n")
        for i, seed in enumerate(result_data['seeds']):
            f.write(f"\nSeed {seed} Results:\n")
            result = result_data['results'][i]
            f.write(f"  MRR: {result['MRR']:.4f}\n")
            f.write(f"  HITS@10: {result['HITS@10']:.4f}\n")
            f.write(f"  HITS@20: {result['HITS@20']:.4f}\n")
            f.write(f"  HITS@50: {result['HITS@50']:.4f}\n")
            f.write(f"  PR-AUC: {result['pr_auc']:.4f}\n")
            f.write(f"  Runtime: {result_data['times'][i]:.2f} seconds\n")
            f.write(f"  Peak Memory: {result_data['memory_usage'][i]:.2f} GB\n")

if __name__ == "__main__":
    # Set deterministic computation for reproducibility
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    # Import dataset here to avoid circular imports
    from data.dataset import TemporalDataset
    
    # Hardware information
    hardware_info = get_hardware_info()
    log_message("=== TPGNN EXPERIMENT STARTED ===")
    log_message("=== HARDWARE INFORMATION ===")
    log_message(f"CPU: {hardware_info['CPU']['cores']} cores, {hardware_info['CPU']['threads']} threads")
    if isinstance(hardware_info['GPU'], list) and hardware_info['GPU']:
        for i, gpu in enumerate(hardware_info['GPU']):
            log_message(f"GPU {i}: {gpu['name']}, Memory: {gpu['memory_total']}")
    else:
        log_message("GPU: None")
    log_message(f"RAM: {hardware_info['RAM']['total']}")
    
    # Log configuration information
    log_message("=== MODEL CONFIGURATION ===")
    config_dict = {k: v for k, v in vars(TPGNNConfig).items() 
                  if not k.startswith('__') and not callable(v) and k != 'device'}
    for key, value in config_dict.items():
        log_message(f"  {key}: {getattr(config, key)}")
    
    # Load dataset - pass config explicitly
    dataset = TemporalDataset(config.data_path, config)
    train_edges, val_edges, test_edges = dataset.split_data()
    
    # Run experiments with multiple seeds
    seeds = [42]
    all_results = []
    all_times = []
    all_memory = []
    all_metrics = {}
    
    for seed in seeds:
        log_message(f"\n=== TRAINING WITH SEED {seed} ===")
        set_random_seed(seed)
        
        trainer = TPGNNTrainer(dataset, seed, config)
        results, run_time, peak_memory = trainer.train()
        
        all_results.append(results)
        all_times.append(run_time)
        all_memory.append(peak_memory)
        all_metrics[seed] = results
    
    # Calculate average results and standard deviation
    metrics = ["MRR", "HITS@10", "HITS@20", "HITS@50", "pr_auc"]
    results_summary = {}
    
    for metric in metrics:
        values = [result[metric] for result in all_results]
        mean_val = np.mean(values)
        std_val = np.std(values)
        results_summary[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
    
    # Calculate Top-K precision and recall averages
    precision_summary = {}
    recall_summary = {}
    
    for k in config.top_k_values:
        precision_values = [result["precision_at_k"][k] for result in all_results]
        recall_values = [result["recall_at_k"][k] for result in all_results]
        
        precision_summary[k] = f"{np.mean(precision_values):.4f} ± {np.std(precision_values):.4f}"
        recall_summary[k] = f"{np.mean(recall_values):.4f} ± {np.std(recall_values):.4f}"
    
    # Calculate average time and memory usage
    avg_time = np.mean(all_times)
    avg_memory = np.mean(all_memory)
    
    log_message("\n=== TPGNN FINAL SUMMARY RESULTS ===")
    log_message(f"Seeds Used: {seeds}")
    for metric, result in results_summary.items():
        log_message(f"{metric}: {result}")
    
    log_message("\nTop-K Precision:")
    for k, result in precision_summary.items():
        log_message(f"P@{k}: {result}")
    
    log_message("\nTop-K Recall:")
    for k, result in recall_summary.items():
        log_message(f"R@{k}: {result}")
    
    log_message(f"\nAverage Runtime: {avg_time:.2f} seconds")
    log_message(f"Average Peak Memory Usage: {avg_memory:.2f} GB")
    
    # Plot Precision-Recall curves
    trainer.plot_precision_recall_curves(all_metrics)
    
    # Save results to file
    result_data = {
        "hardware": hardware_info,
        "seeds": seeds,
        "results": all_results,
        "summary": results_summary,
        "recall_summary": recall_summary,
        "times": all_times,
        "memory_usage": all_memory,
        "batch_size": config.batch_size,
        "num_negatives": config.num_negatives,
        "timestamp": datetime.now().isoformat()
    }
    
    # Save as TXT file
    txt_filename = f"{dataset_name}_TPGNN_results_summary.txt"
    save_results_to_txt(result_data, txt_filename)
    
    log_message(f"\nDetailed results saved to {txt_filename}")
    log_message("=== TPGNN EXPERIMENT COMPLETED ===")