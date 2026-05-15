# LSTM-GNN Model Architecture

## Overview

The LSTM-GNN model combines temporal sequence modeling (LSTM) with relational learning (GNN) to predict stock prices. Each of the ~500 S&P 500 stocks is represented as a node in a graph, with edges capturing cross-stock correlations.

## Model Architecture Diagram

```
┌───────────────────────────────────────────────────────────────────────────┐
│                           LSTMGNNModel Forward Pass                        │
├───────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  Input: x (batch_size * num_stocks, seq_len, input_size)                   │
│         edge_index (2, num_edges)                                          │
│         edge_weight (num_edges,)                                          │
│                                                                            │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │ 1. LSTM Block (Temporal Feature Extraction)                          │   │
│  │                                                                    │   │
│  │   Input:  (B*N, seq_len, input_size)                                │   │
│  │   Output: lstm_out (B*N, seq_len, lstm_hidden_size)                 │   │
│  │           h_n, c_n (num_layers, B*N, lstm_hidden_size)            │   │
│  │                                                                    │   │
│  │   Per-stock time series → temporal features                         │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                                     │                                      │
│                                     ▼                                      │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │ 2. Node Feature Extraction                                         │   │
│  │                                                                    │   │
│  │   lstm_out[:, -1, :] → node_features (B*N, lstm_hidden_size)      │   │
│  │   Reshape to (B, N, lstm_hidden_size)                              │   │
│  │                                                                    │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                                     │                                      │
│                                     ▼                                      │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │ 3. GNN Block (Relational Feature Extraction)                        │   │
│  │                                                                    │   │
│  │   node_features: (B, N, lstm_hidden_size)                          │   │
│  │   For each batch element:                                          │   │
│  │     gnn_out = GAT/GCN(node_features[b], edge_index, edge_weight) │   │
│  │   Output: (B, N, gnn_hidden_size)                                  │   │
│  │                                                                    │   │
│  │   Aggregate information from correlated stocks                    │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                                     │                                      │
│                                     ▼                                      │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │ 4. Feature Fusion                                                  │   │
│  │                                                                    │   │
│  │   combined = concat([node_features, gnn_out], dim=-1)               │   │
│  │   combined: (B, N, lstm_hidden + gnn_hidden)                       │   │
│  │                                                                    │   │
│  │   attention_output = MultiHeadAttention(combined, combined, combined)│   │
│  │   Output: (B, N, lstm_hidden + gnn_hidden)                        │   │
│  │                                                                    │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                                     │                                      │
│                                     ▼                                      │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │ 5. Prediction Head                                                  │   │
│  │                                                                    │   │
│  │   flatten → Linear(combined_dim, 128) → ReLU → Dropout            │   │
│  │           → Linear(128, 64) → ReLU → Dropout                      │   │
│  │           → Linear(64, output_size)                               │   │
│  │                                                                    │   │
│  │   Output: predictions (B*N, output_size)                          │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                                                                            │
└───────────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. LSTM Block

```python
class LSTMBlock(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False  # Can upgrade to bidirectional
        )
```

**Configuration:**
- `input_size`: Number of input features (12 by default)
- `hidden_size`: 64 (tunable)
- `num_layers`: 2 (tunable)
- `dropout`: 0.2 (regularization)

**Why LSTM?**
- Captures temporal dependencies in price sequences
- Handles vanishing gradient problem (vs vanilla RNN)
- Industry standard for sequence modeling in finance

### 2. GNN Block

Supports two GNN architectures:

#### GAT (Graph Attention Network) - Default
```python
class GNNBlock(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2, gnn_type='gat'):
        if gnn_type == 'gat':
            self.layers = nn.ModuleList([
                GATConv(
                    in_channels=input_size if i == 0 else hidden_size,
                    out_channels=hidden_size,
                    heads=4,
                    concat=True if i < num_layers - 1 else False
                )
                for i in range(num_layers)
            ])
```

**GAT Advantages:**
- Learns importance weights between nodes (attention)
- Handles different relationship strengths automatically
- More expressive than GCN

#### GCN (Graph Convolutional Network)
```python
if gnn_type == 'gcn':
    self.layers = nn.ModuleList([
        GCNConv(
            in_channels=input_size if i == 0 else hidden_size,
            out_channels=hidden_size
        )
        for i in range(num_layers)
    ])
```

### 3. Attention Layer

```python
class AttentionLayer(nn.Module):
    def __init__(self, feature_dim, num_heads=4):
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, query, key, value):
        attn_output, _ = self.attention(query, key, value)
        return self.norm(query + attn_output)  # Residual connection
```

**Purpose:**
- Self-attention over combined (LSTM + GNN) features
- Learns which features are important for prediction
- Provides interpretability via attention weights

### 4. Prediction Head

```python
self.fc = nn.Sequential(
    nn.Linear(combined_size, 128),
    nn.ReLU(),
    nn.Dropout(dropout),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(dropout),
    nn.Linear(64, output_size)
)
```

**Design:**
- 2 hidden layers (128 → 64)
- ReLU activation
- Dropout for regularization
- Output: single value (next-day price or return)

## Input/Output Specifications

### Input
```python
x: (batch_size * num_stocks, seq_len, input_size)
   # Example: (16000, 30, 12)
   # 16000 = 32 (batch) * 500 (stocks)
   # 30 time steps
   # 12 features

edge_index: (2, num_edges)
   # Example: (2, 5000)
   # Sparse graph edges

edge_weight: (num_edges,)
   # Example: (5000,)
   # Correlation strengths
```

### Output
```python
predictions: (batch_size * num_stocks, output_size)
   # Example: (16000, 1)
   # One prediction per stock per batch
```

## Dimensionality Flow

```
Input                    Shape
─────────────────────────────────────────────────
x                       (B*N, seq_len, in_features)
    │
    ▼ LSTM
lstm_out                (B*N, seq_len, lstm_hidden)
    │
    ▼ Select last timestep
node_features           (B*N, lstm_hidden)
    │
    ▼ Reshape
node_features           (B, N, lstm_hidden)
    │
    ▼ GNN
gnn_out                 (B, N, gnn_hidden)
    │
    ▼ Concatenate
combined                (B, N, lstm_hidden + gnn_hidden)
    │
    ▼ Attention
attn_out                (B, N, lstm_hidden + gnn_hidden)
    │
    ▼ Flatten
flat                    (B*N, lstm_hidden + gnn_hidden)
    │
    ▼ FC layers
predictions             (B*N, output_size)
```

## Model Configuration

```python
# Default configuration
config = {
    'num_stocks': 500,
    'input_size': 12,
    'lstm_hidden_size': 64,
    'gnn_hidden_size': 64,
    'num_lstm_layers': 2,
    'num_gnn_layers': 2,
    'output_size': 1,
    'dropout': 0.2,
    'gnn_type': 'gat'  # or 'gcn'
}
```

## Parameter Count

For default configuration (~500 stocks):

| Component | Parameters |
|-----------|------------|
| LSTM | ~50K |
| GNN (GAT) | ~250K |
| Attention | ~35K |
| Prediction Head | ~40K |
| **Total** | ~375K |

With 500 stocks × 30 timesteps × 12 features input, this is a relatively lightweight model.

## Training Details

### Loss Function
```python
loss_fn = nn.MSELoss()
```

### Optimizer
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

### Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
Prevents exploding gradients (common in RNNs).

### Early Stopping
```python
patience = 15  # epochs without improvement before stopping
```

## Alternative Architectures

### 1. Bidirectional LSTM
```python
self.lstm = nn.LSTM(bidirectional=True, ...)  # Output doubled size
```
**Pros**: Captures both past and future context
**Cons**: Can't use for real-time prediction

### 2. 1D-CNN for Temporal
```python
self.cnn = nn.Conv1d(in_channels, out_channels, kernel_size=3)
```
**Pros**: Faster than LSTM
**Cons**: Fixed receptive field

### 3. Transformer for Temporal
```python
self.transformer = nn.TransformerEncoder(...)
```
**Pros**: Long-range dependencies
**Cons**: Needs more data

## Future Enhancements

- [ ] Bidirectional LSTM for non-realtime scenarios
- [ ] Temporal Graph Network (TGN) for dynamic graphs
- [ ] Multi-task learning (price + volume + volatility)
- [ ] Variational architecture for uncertainty estimation
- [ ] Graph attention visualization for interpretability