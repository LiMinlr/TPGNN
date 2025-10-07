TPGNN: Temporal Positional Graph Neural Network
https://img.shields.io/badge/python-3.8+-blue.svg
https://img.shields.io/badge/PyTorch-1.9+-red.svg
https://img.shields.io/badge/License-MIT-yellow.svg

A novel Temporal Positional Graph Neural Network for dynamic graph representation learning, integrating temporal dynamics and positional information.

🚀 Features
🕒 Hierarchical Time Encoding - Multi-scale temporal representation

📍 Relative Position Encoding - Position-aware graph convolutions

🎯 Time-Aware Attention - Temporal-sensitive attention mechanism

📊 Comprehensive Evaluation - MRR, Hits@K metrics

🔬 Ablation Study Support - Modular design for component analysis

📈 Visualization Tools - Automatic performance curves and analysis charts

📦 Installation
Prerequisites
Python 3.8+

PyTorch 1.9+

Install Dependencies
bash
pip install -r requirements.txt
From Source
bash
git clone https://github.com/LiMinlr/TPGNN.git
cd TPGNN
pip install -e .
🏃 Quick Start
Basic Usage
python
from main import TPGNNConfig, TPGNNTrainer
from data.dataset import TemporalDataset

# Initialize configuration
config = TPGNNConfig()
config.data_path = "your_dataset.txt"

# Load dataset
dataset = TemporalDataset(config.data_path, config)

# Train model
trainer = TPGNNTrainer(dataset, seed=42, config=config)
results = trainer.train()
Command Line
bash
python main.py
🗂️ Project Structure
text
TPGNN/
├── models/                 # Neural network components
│   ├── tpgnn.py           # Main TPGNN model
│   ├── attention.py       # Multi-head attention
│   ├── encoders.py        # Time and position encoders
│   └── layers.py          # Custom layers
├── training/              # Training utilities
│   └── trainer.py         # Model trainer
├── data/                  # Data handling
│   └── dataset.py         # Temporal dataset class
├── main.py               # Main entry point
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
⚙️ Configuration
Key parameters in TPGNNConfig:

Parameter	Description	Default
data_path	Dataset file path	"Dataset/UCI.txt"
embedding_dim	Node embedding dimension	128
num_layers	Number of GNN layers	2
num_heads	Number of attention heads	4
batch_size	Training batch size	256
lr	Learning rate	0.001
epochs	Training epochs	30
📊 Dataset Format
TPGNN supports temporal graph datasets in the format:

text
source_node target_node timestamp
0 1 123456789
0 2 123456790
1 2 123456791
Supported Datasets
UCI Message
DNC
Your custom temporal graph data

🎯 Performance Metrics
MRR (Mean Reciprocal Rank)
HITS@K (Hit rate at K)
Top-K Recall

🔬 Ablation Studies
Easily configure ablation experiments:

python
config.ablation_no_time = True           # Remove temporal encoding
config.ablation_no_layer_smoothing = True # Remove layer smoothing
config.position_encode = False           # Remove positional encoding
📈 Results Visualization
Automatically generates:
Recall curves
Top-K performance plots
Memory usage statistics

🛠️ Development
Adding New Components
New Encoder: Add to models/encoders.py

New Attention: Add to models/attention.py

New Dataset: Extend data/dataset.py

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments
Inspired by recent advances in temporal graph neural networks

Built with PyTorch and scientific Python ecosystem

Thanks to contributors and the open-source community

📞 Contact
For questions and support:

Create an Issue

Email: 173037320@qq.com

TPGNN: Making temporal graph learning more expressive and efficient. 🚀
