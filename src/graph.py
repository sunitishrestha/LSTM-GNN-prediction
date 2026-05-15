"""
Graph construction utilities for stock correlation networks.
Builds graphs from S&P 500 stock return correlations and sector information.
"""
import numpy as np
import torch
from torch_geometric.utils import add_self_loops
import json
import os


class StockGraphBuilder:
    """Builds correlation-based graphs between stocks."""

    @staticmethod
    def compute_correlation_matrix(returns):
        """
        Compute Pearson correlation matrix from stock returns.

        Args:
            returns: (num_stocks, seq_len) array of stock returns

        Returns:
            corr_matrix: (num_stocks, num_stocks) correlation matrix
        """
        # Remove stocks with constant returns (no variance)
        valid_mask = np.std(returns, axis=1) > 1e-10
        returns_filtered = returns[valid_mask]

        if returns_filtered.shape[0] < 2:
            # Not enough stocks with variance
            return np.eye(returns.shape[0])

        corr_matrix = np.corrcoef(returns_filtered)

        # Expand back to full matrix with zeros
        full_corr = np.zeros((returns.shape[0], returns.shape[0]))
        valid_indices = np.where(valid_mask)[0]
        for i, vi in enumerate(valid_indices):
            for j, vj in enumerate(valid_indices):
                full_corr[vi, vj] = corr_matrix[i, j]

        # Handle NaN values (e.g., when std=0)
        full_corr = np.nan_to_num(full_corr, nan=0.0)

        return full_corr

    @staticmethod
    def build_correlation_graph(returns, threshold=0.3, self_loops=True):
        """
        Build graph based on stock return correlations.

        Args:
            returns: (num_stocks, seq_len) stock returns
            threshold: Minimum correlation to create an edge
            self_loops: Whether to add self-loops to nodes

        Returns:
            edge_index: (2, num_edges) tensor of edge indices
            edge_weight: (num_edges,) tensor of correlation strengths
        """
        corr_matrix = StockGraphBuilder.compute_correlation_matrix(returns)
        num_stocks = corr_matrix.shape[0]

        edge_list = []
        edge_weights = []

        for i in range(num_stocks):
            for j in range(i + 1, num_stocks):
                corr_val = corr_matrix[i, j]
                if abs(corr_val) >= threshold:
                    # Undirected graph - add both directions
                    edge_list.append([i, j])
                    edge_list.append([j, i])
                    edge_weights.append(abs(corr_val))
                    edge_weights.append(abs(corr_val))

        # Handle sparse graphs
        if len(edge_list) == 0:
            print(f"Warning: No edges above threshold {threshold}. Creating minimal graph.")
            # Use weaker threshold or create chain
            edge_list = [[i, (i + 1) % num_stocks] for i in range(num_stocks)]
            edge_weights = [0.1] * num_stocks

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)

        if self_loops:
            edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes=num_stocks)

        return edge_index, edge_weight

    @staticmethod
    def build_sector_graph(tickers, sector_mapping, self_loops=True):
        """
        Build graph where stocks in the same sector are connected.

        Args:
            tickers: List of ticker symbols in order
            sector_mapping: Dict mapping ticker -> sector name
            self_loops: Whether to add self-loops

        Returns:
            edge_index: (2, num_edges) tensor
            edge_weight: (num_edges,) tensor (uniform weight per sector connection)
        """
        num_stocks = len(tickers)
        ticker_to_idx = {t: i for i, t in enumerate(tickers)}

        # Group stocks by sector
        sector_stocks = {}
        for ticker in tickers:
            sector = sector_mapping.get(ticker, 'Unknown')
            if sector not in sector_stocks:
                sector_stocks[sector] = []
            sector_stocks[sector].append(ticker)

        edge_list = []
        for sector, stocks in sector_stocks.items():
            # Connect all pairs within sector
            for i, t1 in enumerate(stocks):
                idx1 = ticker_to_idx[t1]
                for t2 in stocks[i + 1:]:
                    idx2 = ticker_to_idx[t2]
                    edge_list.append([idx1, idx2])
                    edge_list.append([idx2, idx1])

        if len(edge_list) == 0:
            # Fallback: minimal spanning tree
            edge_list = [[i, (i + 1) % num_stocks] for i in range(num_stocks)]

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float) * 0.5

        if self_loops:
            edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes=num_stocks)

        return edge_index, edge_weight

    @staticmethod
    def build_hybrid_graph(returns, tickers, sector_mapping, corr_threshold=0.3, sector_weight=0.3):
        """
        Build hybrid graph combining correlation and sector information.

        Args:
            returns: (num_stocks, seq_len) stock returns
            tickers: List of tickers
            sector_mapping: Dict mapping ticker -> sector
            corr_threshold: Minimum correlation for edges
            sector_weight: Weight for sector edges (correlation gets 1 - sector_weight)

        Returns:
            edge_index: (2, num_edges) tensor
            edge_weight: (num_edges,) tensor
        """
        num_stocks = len(tickers)

        # Get correlation graph
        corr_edges = []
        corr_weights = []
        corr_matrix = StockGraphBuilder.compute_correlation_matrix(returns)

        for i in range(num_stocks):
            for j in range(i + 1, num_stocks):
                corr_val = corr_matrix[i, j]
                if abs(corr_val) >= corr_threshold:
                    corr_edges.append([i, j])
                    corr_edges.append([j, i])
                    corr_weights.append(abs(corr_val) * (1 - sector_weight))
                    corr_weights.append(abs(corr_val) * (1 - sector_weight))

        # Get sector graph
        sector_edges = []
        ticker_to_idx = {t: i for i, t in enumerate(tickers)}

        sector_stocks = {}
        for ticker in tickers:
            sector = sector_mapping.get(ticker, 'Unknown')
            if sector not in sector_stocks:
                sector_stocks[sector] = []
            sector_stocks[sector].append(ticker)

        for sector, stocks in sector_stocks.items():
            for i, t1 in enumerate(stocks):
                idx1 = ticker_to_idx[t1]
                for t2 in stocks[i + 1:]:
                    idx2 = ticker_to_idx[t2]
                    sector_edges.append([idx1, idx2])
                    sector_edges.append([idx2, idx1])

        # Merge edges (combining correlation and sector)
        edge_dict = {}

        for edge, weight in zip(corr_edges, corr_weights):
            key = (min(edge[0], edge[1]), max(edge[0], edge[1]))
            if key not in edge_dict:
                edge_dict[key] = []
            edge_dict[key].append(weight)

        for edge in sector_edges:
            key = (min(edge[0], edge[1]), max(edge[0], edge[1]))
            if key not in edge_dict:
                edge_dict[key] = []
            edge_dict[key].append(sector_weight)

        # Create final edges
        edge_list = []
        edge_weights = []

        for (i, j), weights in edge_dict.items():
            edge_list.append([i, j])
            edge_list.append([j, i])
            # Average weights
            avg_weight = sum(weights) / len(weights)
            edge_weights.append(avg_weight)
            edge_weights.append(avg_weight)

        if len(edge_list) == 0:
            edge_list = [[i, (i + 1) % num_stocks] for i in range(num_stocks)]
            edge_weights = [0.1] * num_stocks

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)

        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes=num_stocks)

        return edge_index, edge_weight

    @staticmethod
    def get_graph_stats(edge_index, edge_weight, num_nodes):
        """Compute graph statistics."""
        stats = {
            'num_nodes': num_nodes,
            'num_edges': edge_index.shape[1],
            'density': edge_index.shape[1] / (num_nodes * (num_nodes - 1)),
            'avg_degree': edge_index.shape[1] / num_nodes,
            'num_self_loops': torch.sum(edge_index[0] == edge_index[1]).item(),
            'weight_mean': edge_weight.mean().item(),
            'weight_std': edge_weight.std().item(),
        }
        return stats


class GraphDatabase:
    """Manages precomputed graphs for different time periods."""

    def __init__(self, cache_dir='data/graphs'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def save_graph(self, name, edge_index, edge_weight, tickers):
        """Save graph to disk."""
        torch.save(edge_index, os.path.join(self.cache_dir, f'{name}_edge_index.pt'))
        torch.save(edge_weight, os.path.join(self.cache_dir, f'{name}_edge_weight.pt'))
        with open(os.path.join(self.cache_dir, f'{name}_tickers.json'), 'w') as f:
            json.dump(tickers, f)

    def load_graph(self, name):
        """Load graph from disk."""
        edge_index = torch.load(os.path.join(self.cache_dir, f'{name}_edge_index.pt'))
        edge_weight = torch.load(os.path.join(self.cache_dir, f'{name}_edge_weight.pt'))
        with open(os.path.join(self.cache_dir, f'{name}_tickers.json'), 'r') as f:
            tickers = json.load(f)
        return edge_index, edge_weight, tickers

    def has_graph(self, name):
        """Check if graph exists in cache."""
        return os.path.exists(os.path.join(self.cache_dir, f'{name}_edge_index.pt'))