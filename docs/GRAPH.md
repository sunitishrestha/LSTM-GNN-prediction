# Graph Construction for Stock Correlation Network

## Overview

The graph structure in our LSTM-GNN model represents the relational relationships between S&P 500 stocks. This document describes how we construct and utilize this graph.

## Graph Representation

### Nodes
- Each node represents one stock in the S&P 500
- Node features: LSTM output from temporal sequence processing
- Total nodes: N ≈ 500 (one per S&P 500 constituent)

### Edges
- Edges represent relationships between stocks (correlations, sectors, etc.)
- Edges are weighted by relationship strength
- Graph is **undirected** (relationships are symmetric)

```
Stock Correlation Graph:

        AAPL ──── 0.85 ──── MSFT
         │ │                   │
       0.72│ │0.91             │0.78
         │ │                   │
        GOOGL ───── 0.68 ──── AMZN
         │
         │0.55
         │
        TSLA
```

## Edge Construction Methods

### 1. Correlation-Based Graph (Primary Method)

Edges are created based on Pearson correlation of daily returns:

```python
def build_correlation_graph(returns, threshold=0.3):
    """
    Build graph where edge weight = correlation strength

    Args:
        returns: (num_stocks, seq_len) - daily returns
        threshold: minimum correlation to create edge

    Returns:
        edge_index: (2, num_edges) - connectivity
        edge_weight: (num_edges,) - correlation values
    """
    # Compute correlation matrix
    corr_matrix = np.corrcoef(returns)  # (N, N)

    # Create edges where |correlation| > threshold
    edges = []
    weights = []
    for i in range(N):
        for j in range(i+1, N):
            corr = corr_matrix[i, j]
            if abs(corr) > threshold:
                edges.append([i, j])
                edges.append([j, i])  # Undirected
                weights.append(abs(corr))
                weights.append(abs(corr))

    return edge_index, edge_weight
```

### 2. Sector-Based Graph

Edges between stocks in the same industry sector:

```python
SECTORS = {
    'Technology': ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META', ...],
    'Healthcare': ['JNJ', 'UNH', 'PFE', 'ABBV', ...],
    'Financials': ['JPM', 'BAC', 'WFC', 'GS', ...],
    ...
}

def build_sector_graph(ticker_to_sector):
    """Build graph where stocks in same sector are connected"""
    edges = []
    for sector, tickers in SECTORS.items():
        for i, t1 in enumerate(tickers):
            for t2 in tickers[i+1:]:
                edges.append([ticker_idx[t1], ticker_idx[t2]])
    return edges
```

### 3. Hybrid Graph (Recommended)

Combines correlation + sector information:

```python
def build_hybrid_graph(returns, ticker_to_sector, corr_threshold=0.3, sector_weight=0.5):
    """
    Build graph with correlation + sector edges

    Args:
        returns: daily returns
        ticker_to_sector: mapping of ticker to sector
        corr_threshold: minimum correlation
        sector_weight: weight for sector edges (corr_weight = 1 - sector_weight)
    """
    # Correlation edges
    corr_edges, corr_weights = build_correlation_graph(returns, corr_threshold)

    # Sector edges
    sector_edges, sector_weights = build_sector_graph(ticker_to_sector)

    # Combine (deduplicate)
    all_edges = set(map(tuple, corr_edges)) | set(map(tuple, sector_edges))
    all_weights = {}  # Average weights if multiple connections

    return edge_index, edge_weight
```

## Graph Statistics

### Typical S&P 500 Graph Properties

| Metric | Correlation Only | With Sector |
|--------|-----------------|-------------|
| Nodes | 500 | 500 |
| Edges (threshold=0.3) | ~2,000-5,000 | ~5,000-10,000 |
| Avg Degree | 8-20 | 20-40 |
| Graph Density | 0.02-0.04 | 0.04-0.08 |
| Connected Components | Usually 1 | 1 |

### Edge Weight Distribution

Correlation values range from -1 to 1:
- **Strong positive** (0.7-1.0): Stocks that move together
- **Weak** (-0.3 to 0.3): No significant relationship
- **Strong negative** (-1.0 to -0.7): Stocks that move opposite

We use `|correlation|` as weight (strength only, not direction).

## Graph Construction Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Graph Construction Pipeline                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. Extract training period returns                                 │
│     returns = diff(train_data[:,:,0]) / train_data[:,:-1,0]        │
│                                                                     │
│  2. Compute correlation matrix                                      │
│     corr_matrix = np.corrcoef(returns)  # Shape: (N, N)           │
│                                                                     │
│  3. Threshold correlations                                          │
│     edges = [(i,j) for i,j where |corr[i,j]| > threshold]          │
│                                                                     │
│  4. Convert to PyTorch Geometric format                              │
│     edge_index = torch.tensor(edges).t().contiguous()              │
│     edge_weight = torch.tensor(weights)                            │
│                                                                     │
│  5. Add self-loops (optional, for GNN)                              │
│     edge_index, edge_weight = add_self_loops(edge_index, edge_weight)│
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## PyTorch Geometric Data Format

```python
from torch_geometric.data import Data

# Create PyG data object
graph_data = Data(
    x=node_features,           # (num_nodes, node_features)
    edge_index=edge_index,    # (2, num_edges)
    edge_attr=edge_weight     # (num_edges, )
)

# Move to device
graph_data = graph_data.to(device)
```

## Dynamic Graph Considerations

### Time-Evolving Correlations
Stock correlations change over time (especially in crisis periods). Current implementation uses **static graph** from training period.

**Future enhancement**: Time-varying graphs using sliding window correlations.

### Graph Sparsity
For 500 stocks with threshold=0.3:
- Full graph would have N*(N-1)/2 = 124,750 edges
- Typical sparse graph: 2,000-10,000 edges (2-8% density)

**Trade-off**:
- Sparse: More efficient, may miss some relationships
- Dense: Captures more relationships, more memory/compute

## Using Graphs in the Model

```python
# In model forward pass:

# 1. LSTM produces node features
lstm_out, _ = self.lstm(x)  # (batch*stocks, seq, lstm_hidden)
node_features = lstm_out[:, -1, :]  # Last timestep: (batch*stocks, lstm_hidden)

# 2. Reshape for graph: (batch, num_stocks, lstm_hidden)
node_features = node_features.view(batch_size, num_stocks, -1)

# 3. Apply GNN to each batch element
gnn_out = self.gnn(node_features, edge_index, edge_weight)
# gnn_out: (batch, num_stocks, gnn_hidden)

# 4. Continue with fusion and prediction...
```

## Correlation Threshold Selection

| Threshold | Pros | Cons |
|-----------|------|------|
| 0.1 (low) | More edges, richer graph | Noisy connections |
| 0.3 (default) | Balanced signal/noise | May miss weak but meaningful correlations |
| 0.5 (high) | Only strong correlations | Sparse graph, may lose information |
| 0.7 (very high) | Very strong only | Likely too sparse |

**Recommended**: Start with 0.3, tune via validation performance.

## Visualization

Graph structure can be visualized using NetworkX:

```python
import networkx as nx

# Create NetworkX graph
G = nx.Graph()
for i, j in zip(edge_index[0], edge_index[1]):
    G.add_edge(i.item(), j.item(), weight=edge_weight[idx].item())

# Layout
pos = nx.spring_layout(G, k=0.1)

# Color by sector
colors = [sector_colors[ticker] for ticker in tickers]

# Plot
nx.draw(G, pos, node_color=colors, alpha=0.6)
```

## Future Enhancements

- [ ] Time-evolving graphs using rolling correlation windows
- [ ] Hierarchical graphs (stock → sector → market)
- [ ] Learned graph structure (GraphGPT, etc.) instead of correlation-based
- [ ] Multiple graph types fused (correlation + sector + supply chain)
- [ ] Attention weights visualization for edge importance