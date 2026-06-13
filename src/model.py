# =============================================================================
# model.py  —  The LSTM-GNN neural network
# =============================================================================
#
# WHAT THIS FILE DOES (plain English):
#
#   Builds the actual brain of our prediction system. It has 3 parts:
#
#   PART 1 — LSTM Block
#       Each company gets its own LSTM.
#       It reads 30 days of price data and squeezes it into a small
#       summary vector (called "temporal features").
#       Think of it like reading a month's diary and writing a summary.
#
#   PART 2 — GNN Block (Graph Neural Network)
#       Takes those 5 summaries (one per company) and lets them
#       "talk to each other" along the edges we built in graph.py.
#       AAPL reads MSFT's summary. JPM reads GS's summary. Etc.
#       Output: each company's summary is now updated with neighbor info.
#
#   PART 3 — Fusion + Prediction Head
#       Glues the LSTM summary and GNN summary together for each company.
#       Passes through a small MLP (a few linear layers) to produce
#       a single number: tomorrow's predicted closing price.
#
# =============================================================================

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv    # Graph Convolutional Network layer


# =============================================================================
# PART 1 — LSTM Block
# =============================================================================

class LSTMBlock(nn.Module):
    """
    Processes one company's time-series data.

    Input shape:  (batch_size, seq_len, num_features)
                  e.g. (32, 30, 14)  — 32 samples, 30 days, 14 features

    Output shape: (batch_size, lstm_hidden)
                  e.g. (32, 64)      — 32 samples, 64-dim summary vector

    What LSTM does internally:
        It reads the sequence day by day (day1 → day2 → ... → day30).
        At each day it updates a hidden "memory" vector.
        After day 30 we take that final memory — it's the summary.
    """

    def __init__(self, num_features, lstm_hidden, num_layers, dropout):
        """
        num_features  : number of input columns per day (14 in our case)
        lstm_hidden   : size of the hidden state (how big the summary is)
        num_layers    : how many LSTM layers to stack (deeper = more expressive)
        dropout       : randomly zero out some neurons during training
                        (prevents memorising training data — called overfitting)
        """
        super(LSTMBlock, self).__init__()

        self.lstm = nn.LSTM(
            input_size  = num_features,   # 14 features per day
            hidden_size = lstm_hidden,    # e.g. 64
            num_layers  = num_layers,     # e.g. 2
            batch_first = True,           # input shape is (batch, seq, features)
                                          # not (seq, batch, features)
            dropout     = dropout if num_layers > 1 else 0,
            bidirectional = False         # reads past → present (not both ways)
        )

        # Layer normalisation: stabilises training by normalising each sample
        self.layer_norm = nn.LayerNorm(lstm_hidden)

    def forward(self, x):
        """
        x: (batch_size, seq_len, num_features)

        Returns: (batch_size, lstm_hidden)
        """
        # lstm_out shape: (batch_size, seq_len, lstm_hidden)
        # We only need the LAST timestep's output — that's the summary
        lstm_out, _ = self.lstm(x)

        # Take only the last day's output  →  (batch_size, lstm_hidden)
        last_out = lstm_out[:, -1, :]

        # Normalise
        out = self.layer_norm(last_out)

        return out   # shape: (batch_size, lstm_hidden)


# =============================================================================
# PART 2 — GNN Block
# =============================================================================

class GNNBlock(nn.Module):
    """
    Lets each company "read" its neighbours' features.

    We use GCNConv (Graph Convolutional Network):
        For each node, it averages the features of all its neighbours
        (weighted by edge_weight / correlation strength) and combines
        that with the node's own features.

    Input:
        x           (num_companies, lstm_hidden)  — one row per company
        edge_index  (2, num_edges)                — which companies connect
        edge_weight (num_edges,)                  — how strong each connection

    Output:
        (num_companies, gnn_hidden)  — updated features for each company
    """

    def __init__(self, lstm_hidden, gnn_hidden, dropout):
        """
        lstm_hidden : input feature size (= LSTM output size)
        gnn_hidden  : output feature size after GNN
        dropout     : regularisation
        """
        super(GNNBlock, self).__init__()

        # First GCN layer: lstm_hidden → gnn_hidden
        self.conv1 = GCNConv(lstm_hidden, gnn_hidden)

        # Second GCN layer: gnn_hidden → gnn_hidden
        # (second pass lets each node collect info from 2-hop neighbours)
        self.conv2 = GCNConv(gnn_hidden, gnn_hidden)

        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(gnn_hidden)

    def forward(self, x, edge_index, edge_weight):
        """
        x           : (num_companies, lstm_hidden)
        edge_index  : (2, num_edges)   — LongTensor
        edge_weight : (num_edges,)     — FloatTensor
        """
        # First GCN pass — each node reads its direct neighbours
        x = self.conv1(x, edge_index, edge_weight)
        x = self.relu(x)
        x = self.dropout(x)

        # Second GCN pass — each node now reads 2-hop neighbours
        x = self.conv2(x, edge_index, edge_weight)
        x = self.relu(x)

        # Normalise
        x = self.layer_norm(x)

        return x   # shape: (num_companies, gnn_hidden)


# =============================================================================
# PART 3 — Prediction Head (MLP)
# =============================================================================

class PredictionHead(nn.Module):
    """
    Takes the combined LSTM + GNN features for one company and
    outputs a single number: the predicted next-day closing price.

    MLP = Multi-Layer Perceptron (just stacked linear/dense layers).

    Input:  (batch_size, lstm_hidden + gnn_hidden)
    Output: (batch_size, 1)   — one price prediction
    """

    def __init__(self, input_size, dropout):
        super(PredictionHead, self).__init__()

        # Hidden size for the MLP
        hidden = input_size // 2   # e.g. if input_size=128, hidden=64

        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),   # compress features
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),  # compress more
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),       # output: one price
        )

    def forward(self, x):
        return self.net(x)   # shape: (batch_size, 1)


# =============================================================================
# FULL MODEL — wires all 3 parts together
# =============================================================================

class LSTMGNNModel(nn.Module):
    """
    The complete LSTM-GNN model.

    Forward pass (what happens when you call model(X, edge_index, edge_weight)):

        1. For each company separately:
               X[:, company, :, :] → LSTMBlock → temporal_features

        2. Stack all companies' temporal features into one matrix:
               temporal_features shape: (batch_size, num_companies, lstm_hidden)

        3. For each sample in the batch:
               temporal_features[b] → GNNBlock → relational_features
               shape: (num_companies, gnn_hidden)

        4. Concatenate temporal + relational features per company:
               combined = [temporal, relational]
               shape: (batch_size, num_companies, lstm_hidden + gnn_hidden)

        5. For each company:
               combined[:, company, :] → PredictionHead → price_prediction

        6. Stack all predictions:
               output shape: (batch_size, num_companies)
    """

    def __init__(self, config):
        """
        config: a dict with all hyperparameters. Example:
            {
                "num_companies" : 5,
                "num_features"  : 14,
                "lstm_hidden"   : 64,
                "lstm_layers"   : 2,
                "gnn_hidden"    : 64,
                "dropout"       : 0.2,
            }
        """
        super(LSTMGNNModel, self).__init__()

        self.num_companies = config["num_companies"]
        self.lstm_hidden   = config["lstm_hidden"]
        self.gnn_hidden    = config["gnn_hidden"]

        # --- Part 1: one LSTM per company ---
        # We use nn.ModuleList so PyTorch tracks all LSTMs as parameters
        self.lstm_blocks = nn.ModuleList([
            LSTMBlock(
                num_features = config["num_features"],
                lstm_hidden  = config["lstm_hidden"],
                num_layers   = config["lstm_layers"],
                dropout      = config["dropout"],
            )
            for _ in range(self.num_companies)
        ])

        # --- Part 2: one shared GNN ---
        # All companies share the same GNN weights
        # (the GNN learns general "how to aggregate neighbours" logic)
        self.gnn_block = GNNBlock(
            lstm_hidden = config["lstm_hidden"],
            gnn_hidden  = config["gnn_hidden"],
            dropout     = config["dropout"],
        )

        # --- Part 3: one prediction head per company ---
        # Each company gets its own MLP because their price ranges differ
        fusion_size = config["lstm_hidden"] + config["gnn_hidden"]
        self.pred_heads = nn.ModuleList([
            PredictionHead(
                input_size = fusion_size,
                dropout    = config["dropout"],
            )
            for _ in range(self.num_companies)
        ])

    def forward(self, X, edge_index, edge_weight):
        """
        X           : (batch_size, num_companies, seq_len, num_features)
        edge_index  : (2, num_edges)   — same graph for every sample
        edge_weight : (num_edges,)

        Returns     : (batch_size, num_companies)
        """
        batch_size = X.shape[0]

        # ── Step 1: LSTM — extract temporal features per company ──────────
        # Result list will hold (batch_size, lstm_hidden) tensors
        temporal_list = []
        for c in range(self.num_companies):
            # X[:, c, :, :] grabs all batch items, company c, all days, all features
            # shape: (batch_size, seq_len, num_features)
            company_seq = X[:, c, :, :]

            # Pass through this company's LSTM
            # output shape: (batch_size, lstm_hidden)
            temporal = self.lstm_blocks[c](company_seq)
            temporal_list.append(temporal)

        # Stack into one tensor: (batch_size, num_companies, lstm_hidden)
        temporal_features = torch.stack(temporal_list, dim=1)

        # ── Step 2: GNN — let companies share info along edges ────────────
        # The GNN works on a single graph, not a batch
        # So we loop over each sample in the batch
        relational_list = []
        for b in range(batch_size):
            # temporal_features[b] shape: (num_companies, lstm_hidden)
            node_features = temporal_features[b]

            # GNN forward  →  (num_companies, gnn_hidden)
            relational = self.gnn_block(node_features, edge_index, edge_weight)
            relational_list.append(relational)

        # Stack: (batch_size, num_companies, gnn_hidden)
        relational_features = torch.stack(relational_list, dim=0)

        # ── Step 3: Fuse + predict ────────────────────────────────────────
        # Concatenate LSTM and GNN outputs along the feature dimension
        # temporal_features  : (batch_size, num_companies, lstm_hidden)
        # relational_features: (batch_size, num_companies, gnn_hidden)
        # combined           : (batch_size, num_companies, lstm_hidden + gnn_hidden)
        combined = torch.cat([temporal_features, relational_features], dim=2)

        # Pass each company through its own prediction head
        pred_list = []
        for c in range(self.num_companies):
            # combined[:, c, :] shape: (batch_size, lstm_hidden + gnn_hidden)
            company_features = combined[:, c, :]

            # PredictionHead output: (batch_size, 1)
            pred = self.pred_heads[c](company_features)
            pred_list.append(pred)

        # Stack and squeeze: (batch_size, num_companies)
        predictions = torch.cat(pred_list, dim=1)

        return predictions   # shape: (batch_size, num_companies)


# =============================================================================
# DEFAULT CONFIG — change these to experiment
# =============================================================================

DEFAULT_CONFIG = {
    "num_companies" : 5,    # AAPL, MSFT, JPM, GS, JNJ
    "num_features"  : 14,   # columns from data.py (Close, RSI, SMA, etc.)
    "lstm_hidden"   : 64,   # size of LSTM hidden state
                            # bigger = more expressive, slower to train
    "lstm_layers"   : 2,    # number of stacked LSTM layers
    "gnn_hidden"    : 64,   # size of GNN output
    "dropout"       : 0.2,  # 0.2 = randomly zero 20% of neurons each step
                            # helps prevent overfitting
}


# =============================================================================
# HELPER: build model and move to the right device (GPU or CPU)
# =============================================================================

def build_model(config=None):
    """
    Creates the model and puts it on GPU if available, else CPU.

    Usage:
        model, device = build_model()
        model, device = build_model(config=my_custom_config)
    """
    if config is None:
        config = DEFAULT_CONFIG

    # Detect device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple Silicon
        print("Using Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU found — training will be slower but works fine)")

    model = LSTMGNNModel(config).to(device)

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model built. Trainable parameters: {total_params:,}")

    return model, device


# =============================================================================
# HELPER: prepare graph tensors (convert numpy arrays from graph.py → torch)
# =============================================================================

def load_graph_tensors(data_dir="data", device=None):
    """
    Loads edge_index and edge_weight saved by graph.py and converts
    them to PyTorch tensors on the right device.

    Usage:
        edge_index, edge_weight = load_graph_tensors(device=device)
    """
    import numpy as np
    import os

    edge_index  = np.load(os.path.join(data_dir, "edge_index.npy"))
    edge_weight = np.load(os.path.join(data_dir, "edge_weight.npy"))

    # Convert to tensors
    # edge_index must be LongTensor (integer indices)
    # edge_weight must be FloatTensor
    ei = torch.tensor(edge_index,  dtype=torch.long)
    ew = torch.tensor(edge_weight, dtype=torch.float)

    if device is not None:
        ei = ei.to(device)
        ew = ew.to(device)

    print(f"Graph loaded: {ei.shape[1]} directed edges")
    return ei, ew


# =============================================================================
# QUICK TEST — run this file directly to verify the model works
# =============================================================================

if __name__ == "__main__":

    import numpy as np

    print("\n" + "=" * 60)
    print("  model.py — quick sanity check")
    print("=" * 60 + "\n")

    # Build model
    model, device = build_model()

    # Load graph
    try:
        edge_index, edge_weight = load_graph_tensors(device=device)
    except FileNotFoundError:
        print("graph.py not run yet — creating a dummy graph for testing")
        # Dummy: AAPL↔MSFT and JPM↔GS
        edge_index  = torch.tensor([[0,1,1,0, 2,3,3,2],
                                    [1,0,0,1, 3,2,2,3]], dtype=torch.long).to(device)
        edge_weight = torch.tensor([0.87,0.87,0.87,0.87,
                                    0.91,0.91,0.91,0.91], dtype=torch.float).to(device)

    # Create a fake batch of 4 samples
    batch_size   = 4
    num_companies = DEFAULT_CONFIG["num_companies"]
    seq_len      = 30
    num_features = DEFAULT_CONFIG["num_features"]

    # Random input — same shape as real data from data.py
    X_dummy = torch.randn(batch_size, num_companies, seq_len, num_features).to(device)

    print(f"\nInput shape : {list(X_dummy.shape)}")
    print(f"  = (batch={batch_size}, companies={num_companies}, "
          f"days={seq_len}, features={num_features})")

    # Forward pass
    model.eval()
    with torch.no_grad():
        predictions = model(X_dummy, edge_index, edge_weight)

    print(f"\nOutput shape: {list(predictions.shape)}")
    print(f"  = (batch={batch_size}, companies={num_companies})")
    print(f"\nSample predictions (raw, unscaled):")

    COMPANIES = ["AAPL", "MSFT", "JPM", "GS", "JNJ"]
    for c, ticker in enumerate(COMPANIES):
        vals = predictions[:, c].cpu().numpy()
        print(f"  {ticker}: {vals}")

    print("\n" + "=" * 60)
    print("  Model works correctly!")
    print("  Next step: run  python src/train.py")
    print("=" * 60 + "\n")