# S&P 500 Stock Prediction using LSTM-GNN

## Project Overview

This project implements an LSTM-GNN (Long Short-Term Memory - Graph Neural Network) model to predict S&P 500 index stock prices. The key innovation is treating each of the ~500 S&P 500 companies as individual nodes in a graph, capturing both temporal dependencies (via LSTM) and relational/inter-stock dependencies (via GNN).

## Core Concept

### Why LSTM-GNN for Stock Prediction?

1. **LSTM (Long Short-Term Memory)**: Captures temporal patterns in individual stock price movements (trends, seasonality, momentum)

2. **GNN (Graph Neural Network)**: Captures relational patterns between stocks (correlations, sector relationships, market contagion effects)

3. **Combined Approach**: Stock prices are influenced by both:
   - Historical price patterns of the individual stock
   - Price movements of correlated/related stocks (sector peers, supply chain connections, market-wide trends)

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LSTM-GNN Architecture                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Input: Historical price data for N stocks                          │
│  Shape: (batch_size, num_stocks=N, seq_len, features)               │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ Step 1: Temporal Feature Extraction (LSTM)                  │    │
│  │                                                             │    │
│  │  For each stock's time series:                              │    │
│  │  (seq_len, features) → LSTM → (seq_len, lstm_hidden)       │    │
│  │                                                             │    │
│  │  Output: Temporal features for each stock                  │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ Step 2: Graph Construction                                  │    │
│  │                                                             │    │
│  │  Build stock correlation graph from training data:          │    │
│  │  - Nodes: Individual stocks (N ≈ 500)                       │    │
│  │  - Edges: Stocks with correlation > threshold               │    │
│  │  - Edge weights: Correlation strength                       │    │
│  │                                                             │    │
│  │  Graph built once from training period correlations         │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ Step 3: Relational Feature Extraction (GNN)                 │    │
│  │                                                             │    │
│  │  For each stock node:                                       │    │
│  │  - Aggregate features from neighboring stocks              │    │
│  │  - GAT (Graph Attention Network) or GCN                     │    │
│  │                                                             │    │
│  │  Output: Relational features capturing cross-stock effects  │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                            │                                        │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ Step 4: Feature Fusion & Prediction                         │    │
│  │                                                             │    │
│  │  - Concatenate LSTM + GNN features                          │    │
│  │  - Apply attention mechanism                                │    │
│  │  - MLP prediction head                                      │    │
│  │                                                             │    │
│  │  Output: Next-period price prediction for each stock        │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Directory Structure

```
lstm-gnn-stock-prediction/
├── data/                    # Downloaded stock data
├── models/                  # Saved model checkpoints
├── results/                 # Training logs, plots
├── scripts/
│   └── train.py            # Main training entry point
├── src/
│   ├── data.py             # Data loading & preprocessing
│   ├── graph.py            # Graph construction utilities
│   ├── model.py            # LSTM-GNN model architecture
│   ├── train.py            # Training loop & evaluation
│   └── utils.py            # Helper utilities
├── docs/                   # Documentation
│   ├── ARCHITECTURE.md     # This file
│   ├── DATA.md             # Data acquisition & preprocessing
│   ├── GRAPH.md            # Graph construction methodology
│   ├── MODEL.md            # Model architecture details
│   └── TRAINING.md         # Training procedures
├── configs/                # Configuration files
├── requirements.txt        # Python dependencies
└── README.md
```

## Key Components

### 1. Data Pipeline (`src/data.py`)
- Downloads S&P 500 stock data using yfinance
- Computes technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands)
- Normalizes data using MinMaxScaler
- Creates sliding window sequences for training

### 2. Graph Construction (`src/graph.py`)
- Builds correlation graph from training period returns
- Supports multiple graph types:
  - **Correlation-based**: Edge if correlation > threshold
  - **Sector-based**: Edge if same sector
  - **Hybrid**: Combines correlation + sector information
- Outputs edge_index and edge_weights for PyTorch Geometric

### 3. Model Architecture (`src/model.py`)
- **LSTM Block**: Extracts temporal features per stock
- **GNN Block**: GAT or GCN for relational learning
- **Fusion**: Combines temporal + relational via attention
- **Prediction Head**: MLP for final price prediction

### 4. Training Pipeline (`src/train.py`)
- Early stopping based on validation loss
- Model checkpointing (best model + final)
- Metrics: MSE, RMSE, MAE, MAPE, Directional Accuracy

## Input/Output Shapes

```
Input:
  X: (batch_size, num_stocks, seq_len, num_features)
     Example: (32, 500, 30, 12) for 500 stocks, 30-day sequence, 12 features

Output:
  Y: (batch_size, num_stocks, predict_len)
     Example: (32, 500, 1) predicting 1 day ahead

Graph:
  edge_index: (2, num_edges) - edge connectivity
  edge_weight: (num_edges,) - correlation strengths
```

## Training Process

1. **Data Download**: Fetch S&P 500 historical data
2. **Preprocessing**: Add technical indicators, normalize
3. **Train/Val/Test Split**: Time-based split (70/15/15)
4. **Graph Construction**: Build correlation graph from training data only
5. **Training**: LSTM-GNN with early stopping
6. **Evaluation**: Compute metrics on held-out test set

## Prediction Targets

The model can predict:
- **Individual stock prices**: Next-day closing price for each S&P 500 stock
- **S&P 500 index**: Aggregated prediction using market-weighted average
- **Sector performance**: Predictions grouped by sector

## Future Enhancements

- [ ] Multi-task learning for price + volume prediction
- [ ] Hierarchical GNN (stock → sector → market)
- [ ] Temporal GNN (T-GNN) for time-evolving graphs
- [ ] Attention visualization for interpretability
- [ ] Portfolio optimization using model predictions