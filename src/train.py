# =============================================================================
# train.py  —  Train the LSTM-GNN model and evaluate predictions
# =============================================================================
#
# WHAT THIS FILE DOES (plain English):
#
#   1. Loads the data prepared by data.py
#   2. Loads the graph built by graph.py
#   3. Builds the model from model.py
#   4. TRAINING LOOP:
#        For each epoch (full pass through training data):
#          - Feed batches of sequences into the model
#          - Model makes predictions
#          - Calculate how wrong it was (loss)
#          - Nudge the model's weights to be less wrong (backprop)
#   5. VALIDATION: after each epoch check performance on unseen data
#   6. EARLY STOPPING: stop if validation stops improving (prevents overfitting)
#   7. TEST EVALUATION: final score on completely held-out test data
#   8. PREDICTION: show what the model predicts for each company
#
# RUN:  python src/train.py
#
# =============================================================================

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pickle
import matplotlib.pyplot as plt

# Import our own files
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import build_model, load_graph_tensors, DEFAULT_CONFIG

# =============================================================================
# CONFIGURATION
# =============================================================================

COMPANIES  = ["AAPL", "MSFT", "JPM", "GS", "JNJ"]
DATA_DIR   = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results"

TRAIN_CONFIG = {
    # --- model hyperparameters (passed to model.py) ---
    **DEFAULT_CONFIG,

    # --- training hyperparameters ---
    "batch_size"   : 32,     # how many sequences per gradient update
                             # smaller = more updates per epoch, more noise
                             # larger  = smoother gradients, needs more memory
    "epochs"       : 100,    # maximum training rounds
                             # early stopping will likely stop before this
    "learning_rate": 1e-3,   # how big each weight update step is
                             # too high = overshoots, too low = crawls
    "weight_decay" : 1e-4,   # L2 regularisation — penalises huge weights
    "patience"     : 15,     # early stopping: stop after this many epochs
                             # with no improvement in validation loss
    "grad_clip"    : 1.0,    # gradient clipping — prevents exploding gradients
                             # (a common problem with LSTMs)
}


# =============================================================================
# STEP 1 — Dataset class (wraps numpy arrays for PyTorch DataLoader)
# =============================================================================

class StockDataset(Dataset):
    """
    Wraps our numpy arrays so PyTorch's DataLoader can feed them
    in batches automatically.

    A Dataset just needs two methods:
        __len__   → how many samples total
        __getitem__ → return one sample by index
    """

    def __init__(self, X, y):
        """
        X : numpy array  (num_samples, num_companies, seq_len, num_features)
        y : numpy array  (num_samples, num_companies)
        """
        # Convert numpy → torch tensors
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # Returns one (input, target) pair
        return self.X[idx], self.y[idx]


# =============================================================================
# STEP 2 — Load data and graph
# =============================================================================

def load_data(data_dir=DATA_DIR):
    """Loads the numpy arrays saved by data.py."""

    print("Loading data...")

    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_val   = np.load(os.path.join(data_dir, "X_val.npy"))
    y_val   = np.load(os.path.join(data_dir, "y_val.npy"))
    X_test  = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test  = np.load(os.path.join(data_dir, "y_test.npy"))

    with open(os.path.join(data_dir, "scalers.pkl"), "rb") as f:
        scalers = pickle.load(f)

    print(f"  Train : {len(X_train)} sequences")
    print(f"  Val   : {len(X_val)}   sequences")
    print(f"  Test  : {len(X_test)}  sequences")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scalers


# =============================================================================
# STEP 3 — Metrics
# =============================================================================

def compute_metrics(y_true, y_pred):
    """
    Computes common regression metrics.

    y_true, y_pred : numpy arrays of shape (num_samples, num_companies)

    Returns a dict with:
        MSE   Mean Squared Error         — penalises big mistakes heavily
        RMSE  Root Mean Squared Error    — same unit as the price (dollars)
        MAE   Mean Absolute Error        — average dollar error
        MAPE  Mean Absolute % Error      — error as % of actual price
        DA    Directional Accuracy       — did we get UP/DOWN correct? (%)
    """
    mse  = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    # Directional accuracy: did the model predict the right direction?
    # Compare today's actual vs yesterday's actual (sign of change)
    # Compare today's predicted vs yesterday's actual
    if len(y_true) > 1:
        actual_dir = np.sign(y_true[1:]  - y_true[:-1])
        pred_dir   = np.sign(y_pred[1:]  - y_true[:-1])
        da = np.mean(actual_dir == pred_dir) * 100
    else:
        da = float("nan")

    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape, "DA": da}


# =============================================================================
# STEP 4 — Training loop (one epoch)
# =============================================================================

def train_one_epoch(model, loader, optimizer, criterion,
                    edge_index, edge_weight, device, grad_clip):
    """
    Runs ONE full pass through the training data.

    For each batch:
        1. Forward pass  → get predictions
        2. Compute loss  → how wrong are we?
        3. Backward pass → compute gradients (which direction to update)
        4. Clip gradients (safety)
        5. Step optimizer → update weights

    Returns: average loss over all batches
    """
    model.train()   # puts model in training mode (enables dropout)
    total_loss = 0.0

    for X_batch, y_batch in loader:
        # Move data to GPU/CPU
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # --- Forward pass ---
        optimizer.zero_grad()              # clear old gradients
        predictions = model(X_batch, edge_index, edge_weight)

        # Loss: how far off were our predictions?
        # MSELoss = mean of (prediction - actual)^2
        loss = criterion(predictions, y_batch)

        # --- Backward pass ---
        loss.backward()                    # compute gradients

        # Gradient clipping: if any gradient is too large, scale it down
        # This prevents the "exploding gradient" problem common with LSTMs
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()                   # update weights

        total_loss += loss.item()

    return total_loss / len(loader)        # average loss per batch


# =============================================================================
# STEP 5 — Validation (no weight updates)
# =============================================================================

def evaluate(model, loader, criterion, edge_index, edge_weight, device):
    """
    Runs through validation or test data WITHOUT updating weights.
    Just measures how well the model performs on unseen data.

    Returns: average loss
    """
    model.eval()   # disables dropout (we want deterministic predictions)
    total_loss = 0.0

    with torch.no_grad():   # don't track gradients (saves memory)
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch, edge_index, edge_weight)
            loss = criterion(predictions, y_batch)
            total_loss += loss.item()

    return total_loss / len(loader)


# =============================================================================
# STEP 6 — Full training run with early stopping
# =============================================================================

def train(config=TRAIN_CONFIG):

    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scalers = load_data()

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_dataset = StockDataset(X_train, y_train)
    val_dataset   = StockDataset(X_val,   y_val)
    test_dataset  = StockDataset(X_test,  y_test)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"],
                              shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=config["batch_size"],
                              shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=config["batch_size"],
                              shuffle=False)

    # ── Build model ───────────────────────────────────────────────────────
    print()
    model, device = build_model(config)

    # ── Load graph ────────────────────────────────────────────────────────
    edge_index, edge_weight = load_graph_tensors(DATA_DIR, device)

    # ── Loss & Optimizer ──────────────────────────────────────────────────
    criterion = nn.MSELoss()   # Mean Squared Error

    # Adam optimizer: adapts learning rate per parameter automatically
    # Much better than plain SGD for this kind of model
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = config["learning_rate"],
        weight_decay = config["weight_decay"],
    )

    # Learning rate scheduler: reduce LR when validation loss plateaus
    # After 8 epochs of no improvement, multiply LR by 0.5
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=8, factor=0.5
    )

    # ── Training loop ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING")
    print("=" * 60)
    print(f"  Epochs    : {config['epochs']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  LR        : {config['learning_rate']}")
    print(f"  Patience  : {config['patience']} epochs")
    print("=" * 60 + "\n")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>10} | "
          f"{'Time':>6} | Note")
    print("-" * 60)

    best_val_loss   = float("inf")
    patience_counter = 0
    train_losses    = []
    val_losses      = []
    best_model_path = os.path.join(MODELS_DIR, "best_model.pt")
    start_time      = time.time()

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()

        # One full pass through training data
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            edge_index, edge_weight, device, config["grad_clip"]
        )

        # Evaluate on validation data
        val_loss = evaluate(
            model, val_loader, criterion,
            edge_index, edge_weight, device
        )

        # Adjust learning rate based on validation loss
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        note = ""

        # Check if this is the best model so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save the best model weights
            torch.save(model.state_dict(), best_model_path)
            note = "✓ saved"
        else:
            patience_counter += 1
            note = f"patience {patience_counter}/{config['patience']}"

        print(f"{epoch:>6} | {train_loss:>10.6f} | {val_loss:>10.6f} | "
              f"{elapsed:>5.1f}s | {note}")

        # Early stopping: if no improvement for `patience` epochs, stop
        if patience_counter >= config["patience"]:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")
    print(f"Best validation loss: {best_val_loss:.6f}")

    # ── Plot training curves ───────────────────────────────────────────────
    plot_training_curves(train_losses, val_losses)

    # ── Final evaluation on test set ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TEST SET EVALUATION (best model)")
    print("=" * 60)

    # Load best weights
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    # Collect all predictions and targets
    all_preds  = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds   = model(X_batch, edge_index, edge_weight)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y_batch.numpy())

    all_preds   = np.concatenate(all_preds,   axis=0)  # (N, num_companies)
    all_targets = np.concatenate(all_targets, axis=0)  # (N, num_companies)

    # Print metrics per company
    print(f"\n{'Company':>8} | {'RMSE ($)':>8} | {'MAE ($)':>8} | {'MAPE%':>8} | {'Dir.Acc%':>9}")
    print("-" * 55)

    all_true_usd = np.zeros_like(all_targets)
    all_pred_usd = np.zeros_like(all_preds)

    for c, ticker in enumerate(COMPANIES):
        sc   = scalers[ticker]
        cmin = float(sc.data_min_[0])
        cmax = float(sc.data_max_[0])
        true_usd = np.clip(all_targets[:, c], 0, 1) * (cmax - cmin) + cmin
        pred_usd = np.clip(all_preds[:,   c], 0, 1) * (cmax - cmin) + cmin
        all_true_usd[:, c] = true_usd
        all_pred_usd[:, c] = pred_usd
        m = compute_metrics(true_usd, pred_usd)
        print(f"{ticker:>8} | {m['RMSE']:>8.2f} | {m['MAE']:>8.2f} | "
              f"{m['MAPE']:>7.2f}% | {m['DA']:>8.1f}%")

    overall = compute_metrics(all_true_usd, all_pred_usd)
    print("-" * 55)
    print(f"{'OVERALL':>8} | {overall['RMSE']:>8.2f} | {overall['MAE']:>8.2f} | "
          f"{overall['MAPE']:>7.2f}% | {overall['DA']:>8.1f}%")

    # ── Plot predictions vs actuals ────────────────────────────────────────
    plot_predictions(all_targets, all_preds, scalers)

    # ── Show what the model predicts NEXT ─────────────────────────────────
    print_next_day_predictions(model, X_test, edge_index, edge_weight,
                               device, scalers)

    print("\nDone! Check the results/ folder for plots.")
    return model, scalers


# =============================================================================
# VISUALISATION — training curves
# =============================================================================

def plot_training_curves(train_losses, val_losses):
    """Plots train vs validation loss over epochs."""

    fig, ax = plt.subplots(figsize=(10, 4))

    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train loss", color="#7F77DD", linewidth=1.5)
    ax.plot(epochs, val_losses,   label="Val loss",   color="#1D9E75", linewidth=1.5)

    # Mark best val loss
    best_epoch = int(np.argmin(val_losses)) + 1
    ax.axvline(best_epoch, color="#BA7517", linestyle="--",
               linewidth=1, label=f"Best epoch ({best_epoch})")

    ax.set_title("Training & Validation Loss over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    path = os.path.join(RESULTS_DIR, "training_curves.png")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


# =============================================================================
# VISUALISATION — predictions vs actuals per company
# =============================================================================

def plot_predictions(y_true, y_pred, scalers=None):
    """Plots actual vs predicted prices for each company on test set."""

    fig, axes = plt.subplots(len(COMPANIES), 1,
                             figsize=(12, 3 * len(COMPANIES)),
                             sharex=True)
    fig.suptitle("Actual vs Predicted — Test Set (dollar prices)", fontsize=13)

    for c, (ticker, ax) in enumerate(zip(COMPANIES, axes)):
        if scalers is not None:
            sc  = scalers[ticker]
            cmin = float(sc.data_min_[0])
            cmax = float(sc.data_max_[0])
            true_plot = np.clip(y_true[:, c], 0, 1) * (cmax - cmin) + cmin
            pred_plot = np.clip(y_pred[:, c], 0, 1) * (cmax - cmin) + cmin
        else:
            true_plot = y_true[:, c]
            pred_plot = y_pred[:, c]
        ax.plot(true_plot, label="Actual",    color="#7F77DD", linewidth=1.2)
        ax.plot(pred_plot, label="Predicted", color="#E8593C",
                linewidth=1.2, linestyle="--")
        ax.set_ylabel(f"{ticker} ($)", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Test day")

    path = os.path.join(RESULTS_DIR, "predictions.png")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


# =============================================================================
# STEP 7 — Show next-day predictions in plain English
# =============================================================================

def print_next_day_predictions(model, X_test, edge_index, edge_weight,
                                device, scalers):
    """
    Takes the very last sequence in the test set and asks the model:
    "What do you think tomorrow's price will be?"

    Then converts the raw prediction back to dollar amounts using scalers.
    """

    print("\n" + "=" * 60)
    print("  NEXT-DAY PREDICTION (from last test sequence)")
    print("=" * 60)

    model.eval()

    # Take the last 30-day window from the test set
    # X_test shape: (num_samples, num_companies, seq_len, num_features)
    last_sequence = X_test[-1]   # shape: (num_companies, seq_len, num_features)

    # Add batch dimension: (1, num_companies, seq_len, num_features)
    X_input = torch.tensor(last_sequence, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        raw_pred = model(X_input, edge_index, edge_weight)  # (1, num_companies)

    raw_pred = raw_pred.cpu().numpy()[0]   # (num_companies,)

    print(f"\n{'Company':<10} {'Predicted Price':>16} {'Direction':>12}")
    print("-" * 42)

    # The model outputs 0-1 scaled values.
    # Reverse the scaling: price = scaled * (close_max - close_min) + close_min
    for c, ticker in enumerate(COMPANIES):
        scaler    = scalers[ticker]
        close_min = float(scaler.data_min_[0])
        close_max = float(scaler.data_max_[0])

        pred_scaled      = float(np.clip(raw_pred[c], 0.0, 1.0))
        real_price       = pred_scaled * (close_max - close_min) + close_min

        last_scaled      = float(np.clip(X_test[-1, c, -1, 0], 0.0, 1.0))
        last_known_price = last_scaled * (close_max - close_min) + close_min

        change = real_price - last_known_price
        pct    = (change / (last_known_price + 1e-8)) * 100
        arrow  = "▲ UP" if change >= 0 else "▼ DOWN"

        print(f"{ticker:<10} ${real_price:>10.2f}   {arrow} ({pct:+.2f}%)")

    print()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  LSTM-GNN Stock Prediction — Training")
    print("  Companies:", ", ".join(COMPANIES))
    print("=" * 60)

    # Check that prerequisite files exist
    missing = []
    for fname in ["X_train.npy", "y_train.npy", "edge_index.npy"]:
        if not os.path.exists(os.path.join(DATA_DIR, fname)):
            missing.append(fname)

    if missing:
        print("\nERROR: Missing files:", missing)
        print("Please run these first:")
        print("  python src/data.py")
        print("  python src/graph.py")
        exit(1)

    model, scalers = train()