# Training Pipeline

## Overview

This document describes the training process for the LSTM-GNN stock prediction model, including data preparation, training loop, evaluation metrics, and best practices.

## Training Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Training Pipeline                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ Phase 1: Data Preparation                                            │   │
│  │                                                                        │   │
│  │  1. Download S&P 500 data (yfinance)                                 │   │
│  │  2. Add technical indicators                                          │   │
│  │  3. Align timestamps across all stocks                                │   │
│  │  4. Normalize using MinMaxScaler (fit on training only)               │   │
│  │  5. Create train/val/test splits (70/15/15)                          │   │
│  │  6. Create sequence datasets (sliding window)                        │   │
│  │  7. Build correlation graph from training returns only               │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                     │                                        │
│                                     ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ Phase 2: Model Training                                               │   │
│  │                                                                        │   │
│  │  for epoch in range(num_epochs):                                      │   │
│  │      │                                                                  │   │
│  │      ├──► Train Epoch                                                │   │
│  │      │      ├── Forward pass (LSTM → GNN → Fusion → FC)              │   │
│  │      │      ├── Compute MSE Loss                                      │   │
│  │      │      ├── Backward pass + Gradient clipping                    │   │
│  │      │      └── Update parameters (Adam)                              │   │
│  │      │                                                                  │   │
│  │      ├──► Validate Epoch                                             │   │
│  │      │      └── Compute validation loss (no gradient)                 │   │
│  │      │                                                                  │   │
│  │      └──► Early Stopping Check                                        │   │
│  │             ├── If val_loss improved: save best_model.pt             │   │
│  │             ├── If no improvement: patience_counter++                │   │
│  │             └── If patience reached: break                           │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                     │                                        │
│                                     ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ Phase 3: Evaluation                                                   │   │
│  │                                                                        │   │
│  │  1. Load best model                                                   │   │
│  │  2. Run inference on test set                                         │   │
│  │  3. Compute metrics (MSE, RMSE, MAE, MAPE, Directional Accuracy)    │   │
│  │  4. Generate visualizations                                          │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Training Configuration

```python
config = {
    # Data
    'tickers': sp500_tickers,           # List of S&P 500 stock tickers
    'start_date': '2022-01-01',
    'end_date': '2024-05-01',
    'seq_length': 30,                    # Input sequence length (trading days)
    'predict_length': 1,                 # Prediction horizon

    # Model
    'lstm_hidden_size': 64,
    'gnn_hidden_size': 64,
    'num_lstm_layers': 2,
    'num_gnn_layers': 2,
    'dropout': 0.2,
    'gnn_type': 'gat',                  # 'gat' or 'gcn'

    # Training
    'batch_size': 32,
    'num_epochs': 100,
    'learning_rate': 0.001,
    'early_stopping_patience': 15,

    # Graph
    'correlation_threshold': 0.3,        # Edge creation threshold
}
```

## Training Loop Details

### Per-Epoch Training

```python
def train_epoch(model, train_loader, optimizer, loss_fn, edge_index, edge_weight):
    model.train()
    total_loss = 0

    for batch_idx, (x, y) in enumerate(train_loader):
        # x: (batch_size, num_stocks, seq_len, features)
        # y: (batch_size, num_stocks, predict_len)

        # Move to device
        x = x.to(device)
        y = y.to(device)

        # Reshape for model
        batch_size = x.size(0)
        x_reshaped = x.view(batch_size * num_stocks, seq_len, features)
        y_reshaped = y.view(batch_size * num_stocks, -1)

        # Forward pass
        optimizer.zero_grad()
        predictions = model(x_reshaped, edge_index, edge_weight)

        # Compute loss
        loss = loss_fn(predictions, y_reshaped)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)
```

### Validation Loop

```python
def evaluate(model, val_loader, loss_fn, edge_index, edge_weight):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)

            # Same reshaping as training
            predictions = model(x_reshaped, edge_index, edge_weight)
            loss = loss_fn(predictions, y_reshaped)

            total_loss += loss.item()

    return total_loss / len(val_loader)
```

## Evaluation Metrics

### 1. Mean Squared Error (MSE)
```python
mse = np.mean((predictions - targets) ** 2)
```
**Interpretation**: Penalizes large errors heavily. Sensitive to outliers.

### 2. Root Mean Squared Error (RMSE)
```python
rmse = np.sqrt(mse)
```
**Interpretation**: Same unit as predictions. Good for interpretability.

### 3. Mean Absolute Error (MAE)
```python
mae = np.mean(np.abs(predictions - targets))
```
**Interpretation**: Linear penalty for errors. Robust to outliers.

### 4. Mean Absolute Percentage Error (MAPE)
```python
mape = np.mean(np.abs((targets - predictions) / (np.abs(targets) + 1e-10))) * 100
```
**Interpretation**: Percentage scale. Not defined when targets are near zero.

### 5. Directional Accuracy
```python
pred_direction = np.diff(predictions) > 0
true_direction = np.diff(targets) > 0
directional_accuracy = np.mean(pred_direction == true_direction) * 100
```
**Interpretation**: Measures how often the model correctly predicts price movement direction (up/down). Key for trading applications.

## Early Stopping

```python
class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def should_stop(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience
```

## Checkpointing

```python
# Best model (based on validation loss)
torch.save(model.state_dict(), 'models/best_model.pt')

# Final checkpoint (includes training history)
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_losses': train_losses,
    'val_losses': val_losses,
    'best_val_loss': best_val_loss,
}, 'models/final_checkpoint.pt')
```

## Training Time Estimates

For S&P 500 (500 stocks, ~600 trading days in training):

| Configuration | Time per Epoch | Total (100 epochs) |
|--------------|---------------|-------------------|
| Batch=32, LSTM hidden=64, GNN hidden=64 | ~30 seconds | ~50 minutes |
| Batch=32, LSTM hidden=128, GNN hidden=128 | ~60 seconds | ~100 minutes |
| Batch=16 (larger model) | ~90 seconds | ~150 minutes |

## Memory Requirements

For 500 stocks, batch size 32:

```
Input:  32 * 500 * 30 * 12 * 4 bytes  = ~22 MB (float32)
LSTM:   ~50K parameters               = ~0.2 MB
GNN:    ~250K parameters              = ~1 MB
Activations: ~50 MB (estimated)
────────────────────────────────────────────────
Total per batch: ~75 MB
```

With gradient存储需要 ~150 MB per batch.

## Hyperparameter Tuning

Recommended approach: Use Optuna for hyperparameter optimization.

```python
def objective(trial):
    lstm_hidden = trial.suggest_categorical('lstm_hidden', [32, 64, 128])
    gnn_hidden = trial.suggest_categorical('gnn_hidden', [32, 64, 128])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)

    # Train model with these params
    model = LSTMGNNModel(
        lstm_hidden_size=lstm_hidden,
        gnn_hidden_size=gnn_hidden,
        dropout=dropout
    )
    # ... training and validation ...

    return val_loss
```

## Common Issues and Fixes

### 1. CUDA Out of Memory
- Reduce batch size
- Reduce model hidden dimensions
- Use gradient accumulation

### 2. Training Loss Not Decreasing
- Check learning rate (try 10x smaller)
- Verify data normalization is correct
- Ensure graph is properly constructed

### 3. Overfitting
- Increase dropout
- Reduce model size
- Add more regularization
- Use early stopping

### 4. NaN Losses
- Check for inf/nan in input data
- Reduce learning rate
- Increase epsilon in loss computation

## Logging and Monitoring

```python
# TensorBoard integration
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/lstm-gnn')

for epoch in range(num_epochs):
    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    writer.add_scalar('Metrics/directional_accuracy', dir_acc, epoch)
```

## Prediction After Training

```python
# Load best model
model.load_state_dict(torch.load('models/best_model.pt'))
model.eval()

# Make predictions
with torch.no_grad():
    test_predictions = model(test_x, edge_index, edge_weight)
    test_predictions = scaler.inverse_transform(test_predictions)
```

## Future Enhancements

- [ ] Mixed precision training for faster training
- [ ] Distributed training for larger datasets
- [ ] Learning rate scheduling (CosineAnnealing, ReduceLROnPlateau)
- [ ] Automated hyperparameter tuning with Optuna
- [ ] Experiment tracking with MLflow/Weights & Biases