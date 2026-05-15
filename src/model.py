"""
LSTM-GNN Model for Stock Price Prediction
Combines LSTM for temporal features with GNN for relational features
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GAT, GATConv
from torch_geometric.data import Data, DataLoader
import numpy as np


class LSTMBlock(nn.Module):
    """LSTM block for temporal feature extraction"""
    
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super(LSTMBlock, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=False
        )
        self.hidden_size = hidden_size
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, input_size)
        Returns:
            lstm_out: (batch_size, seq_len, hidden_size)
            (h_n, c_n): hidden and cell states
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        return lstm_out, (h_n, c_n)


class GNNBlock(nn.Module):
    """GNN block for relational feature extraction"""
    
    def __init__(self, input_size, hidden_size, num_layers=2, gnn_type='gat'):
        super(GNNBlock, self).__init__()
        self.gnn_type = gnn_type
        self.num_layers = num_layers
        
        if gnn_type == 'gat':
            self.layers = nn.ModuleList([
                GATConv(input_size if i == 0 else hidden_size, hidden_size, heads=4)
                for i in range(num_layers)
            ])
        elif gnn_type == 'gcn':
            self.layers = nn.ModuleList([
                GCNConv(input_size if i == 0 else hidden_size, hidden_size)
                for i in range(num_layers)
            ])
        else:
            raise ValueError(f"Unknown GNN type: {gnn_type}")
    
    def forward(self, x, edge_index, edge_weight=None):
        """
        Args:
            x: Node features (num_nodes, feature_dim)
            edge_index: Edge indices (2, num_edges)
            edge_weight: Edge weights (num_edges,)
        Returns:
            Node embeddings (num_nodes, hidden_size)
        """
        for i, layer in enumerate(self.layers):
            if self.gnn_type == 'gat':
                x = layer(x, edge_index)
                x = F.relu(x)
                x = F.dropout(x, p=0.2, training=self.training)
            elif self.gnn_type == 'gcn':
                x = layer(x, edge_index, edge_weight)
                if i < self.num_layers - 1:
                    x = F.relu(x)
                    x = F.dropout(x, p=0.2, training=self.training)
        
        return x


class AttentionLayer(nn.Module):
    """Multi-head attention layer for combining temporal and relational features"""
    
    def __init__(self, feature_dim, num_heads=4):
        super(AttentionLayer, self).__init__()
        self.num_heads = num_heads
        self.feature_dim = feature_dim
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )
        self.norm = nn.LayerNorm(feature_dim)
    
    def forward(self, query, key, value):
        """
        Args:
            query: (batch_size, seq_len, feature_dim)
            key: (batch_size, seq_len, feature_dim)
            value: (batch_size, seq_len, feature_dim)
        Returns:
            output: (batch_size, seq_len, feature_dim)
        """
        attn_output, _ = self.attention(query, key, value)
        output = self.norm(query + attn_output)
        return output


class LSTMGNNModel(nn.Module):
    """Combined LSTM-GNN model for stock price prediction"""
    
    def __init__(self, 
                 num_stocks,
                 input_size,
                 lstm_hidden_size=64,
                 gnn_hidden_size=64,
                 num_lstm_layers=2,
                 num_gnn_layers=2,
                 output_size=1,
                 dropout=0.2,
                 gnn_type='gat'):
        super(LSTMGNNModel, self).__init__()
        
        self.num_stocks = num_stocks
        self.input_size = input_size
        self.lstm_hidden_size = lstm_hidden_size
        self.gnn_hidden_size = gnn_hidden_size
        self.output_size = output_size
        
        # Temporal feature extraction
        self.lstm = LSTMBlock(
            input_size=input_size,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout
        )
        
        # Relational feature extraction
        self.gnn = GNNBlock(
            input_size=lstm_hidden_size,
            hidden_size=gnn_hidden_size,
            num_layers=num_gnn_layers,
            gnn_type=gnn_type
        )
        
        # Attention mechanism
        combined_size = lstm_hidden_size + gnn_hidden_size
        self.attention = AttentionLayer(combined_size, num_heads=4)
        
        # Prediction head
        self.fc = nn.Sequential(
            nn.Linear(combined_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_size)
        )
    
    def forward(self, x, edge_index, edge_weight=None):
        """
        Args:
            x: Input tensor (batch_size * num_stocks, seq_len, input_size)
            edge_index: Graph edge indices (2, num_edges)
            edge_weight: Graph edge weights (num_edges,)
        Returns:
            predictions: (batch_size * num_stocks, output_size)
        """
        batch_size = x.size(0) // self.num_stocks if x.size(0) % self.num_stocks == 0 else 1
        seq_len = x.size(1)
        
        # LSTM temporal extraction
        lstm_out, (h_n, c_n) = self.lstm(x)  # (batch_size*num_stocks, seq_len, lstm_hidden_size)
        
        # Use last timestep as node features for GNN
        node_features = lstm_out[:, -1, :]  # (batch_size*num_stocks, lstm_hidden_size)
        
        # Reshape for GNN processing
        node_features = node_features.view(batch_size, self.num_stocks, -1)  # (batch_size, num_stocks, lstm_hidden_size)
        
        # Apply GNN for each batch element
        gnn_features_list = []
        for i in range(batch_size):
            gnn_out = self.gnn(node_features[i], edge_index, edge_weight)  # (num_stocks, gnn_hidden_size)
            gnn_features_list.append(gnn_out)
        
        gnn_features = torch.stack(gnn_features_list, dim=0)  # (batch_size, num_stocks, gnn_hidden_size)
        
        # Combine LSTM and GNN features
        combined_features = torch.cat([
            node_features,
            gnn_features
        ], dim=-1)  # (batch_size, num_stocks, lstm_hidden_size + gnn_hidden_size)
        
        # Apply attention
        # Reshape to (batch_size * num_stocks, 1, combined_dim) for attention
        combined_flat = combined_features.view(-1, self.lstm_hidden_size + self.gnn_hidden_size)
        combined_reshaped = combined_flat.unsqueeze(1)  # (batch_size * num_stocks, 1, combined_dim)
        
        attn_out = self.attention(combined_reshaped, combined_reshaped, combined_reshaped)
        attn_out = attn_out.squeeze(1)  # (batch_size * num_stocks, combined_dim)
        
        # Prediction
        predictions = self.fc(attn_out)  # (batch_size * num_stocks, output_size)
        
        return predictions


class StockGraphBuilder:
    """Builds correlation-based graphs between stocks"""
    
    @staticmethod
    def build_correlation_graph(returns, threshold=0.3):
        """
        Build graph based on stock return correlations
        
        Args:
            returns: (num_stocks, seq_len) stock returns
            threshold: Correlation threshold for edges
        
        Returns:
            edge_index: (2, num_edges)
            edge_weight: (num_edges,)
        """
        # Calculate correlation matrix
        corr_matrix = np.corrcoef(returns)
        
        # Find edges above threshold
        edge_list = []
        edge_weights = []
        
        for i in range(len(corr_matrix)):
            for j in range(i + 1, len(corr_matrix)):
                corr_val = corr_matrix[i, j]
                if abs(corr_val) > threshold:
                    edge_list.append([i, j])
                    edge_list.append([j, i])  # Undirected graph
                    edge_weights.append(abs(corr_val))
                    edge_weights.append(abs(corr_val))
        
        if len(edge_list) == 0:
            # Create at least a self-loop for each node
            edge_list = [[i, i] for i in range(len(corr_matrix))]
            edge_weights = [1.0] * len(corr_matrix)
        
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)
        
        return edge_index, edge_weight
