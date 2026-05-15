"""
Main training script for LSTM-GNN stock prediction model
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.model import LSTMGNNModel, StockGraphBuilder
from src.data import StockDataLoader, StockDataset
from src.train import Trainer, compute_metrics


def main():
    """Main training script"""
    
    # Configuration
    config = {
        'tickers': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ'],
        'start_date': '2022-01-01',
        'end_date': '2024-05-01',
        'seq_length': 30,
        'batch_size': 32,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'lstm_hidden_size': 64,
        'gnn_hidden_size': 64,
        'num_lstm_layers': 2,
        'num_gnn_layers': 2,
        'dropout': 0.2,
        'gnn_type': 'gat',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }
    
    print("=" * 80)
    print("LSTM-GNN Stock Prediction Training")
    print("=" * 80)
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Device
    device = torch.device(config['device'])
    print(f"\nUsing device: {device}")
    
    # 1. Download and prepare data
    print("\n" + "=" * 80)
    print("Step 1: Loading data...")
    print("=" * 80)
    
    data_loader = StockDataLoader()
    
    # Download data
    data_dict = data_loader.download_data(
        config['tickers'],
        config['start_date'],
        config['end_date']
    )
    
    if len(data_dict) == 0:
        print("No data downloaded. Exiting.")
        return
    
    # Add technical indicators
    print("\nAdding technical indicators...")
    for ticker in data_dict:
        data_dict[ticker] = data_loader.add_technical_indicators(data_dict[ticker])
    
    # Prepare data
    print("\nPreparing data...")
    data, tickers = data_loader.prepare_data(data_dict)
    print(f"Data shape: {data.shape}")
    print(f"Tickers: {tickers}")
    
    # Split data
    train_data, val_data, test_data = data_loader.split_data(data)
    
    # 2. Create datasets and dataloaders
    print("\n" + "=" * 80)
    print("Step 2: Creating datasets...")
    print("=" * 80)
    
    train_dataset = StockDataset(train_data, seq_length=config['seq_length'])
    val_dataset = StockDataset(val_data, seq_length=config['seq_length'])
    test_dataset = StockDataset(test_data, seq_length=config['seq_length'])
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # 3. Build graph
    print("\n" + "=" * 80)
    print("Step 3: Building correlation graph...")
    print("=" * 80)
    
    # Use training data to build graph
    returns = np.diff(train_data[:, :, 0], axis=1) / (train_data[:, :-1, 0] + 1e-10)
    
    graph_builder = StockGraphBuilder()
    edge_index, edge_weight = graph_builder.build_correlation_graph(returns, threshold=0.2)
    
    print(f"Graph edges: {edge_index.shape[1]}")
    print(f"Number of stocks: {len(tickers)}")
    
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)
    
    # 4. Create model
    print("\n" + "=" * 80)
    print("Step 4: Creating model...")
    print("=" * 80)
    
    input_size = train_data.shape[-1]  # Number of features
    model = LSTMGNNModel(
        num_stocks=len(tickers),
        input_size=input_size,
        lstm_hidden_size=config['lstm_hidden_size'],
        gnn_hidden_size=config['gnn_hidden_size'],
        num_lstm_layers=config['num_lstm_layers'],
        num_gnn_layers=config['num_gnn_layers'],
        output_size=1,
        dropout=config['dropout'],
        gnn_type=config['gnn_type']
    )
    
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # 5. Train model
    print("\n" + "=" * 80)
    print("Step 5: Training model...")
    print("=" * 80)
    
    trainer = Trainer(model, device=device, save_dir='models')
    
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate'],
        edge_index=edge_index,
        edge_weight=edge_weight,
        early_stopping_patience=15
    )
    
    # 6. Evaluate on test set
    print("\n" + "=" * 80)
    print("Step 6: Evaluating on test set...")
    print("=" * 80)
    
    # Load best model
    trainer.load_model('best_model.pt')
    
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            
            batch_size = x.size(0)
            num_stocks = x.size(1)
            seq_len = x.size(2)
            features = x.size(3)
            
            x_reshaped = x.view(batch_size * num_stocks, seq_len, features)
            predictions = model(x_reshaped, edge_index, edge_weight)
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Compute metrics
    metrics = compute_metrics(all_predictions, all_targets)
    
    print("\nTest Set Metrics:")
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  MAE: {metrics['mae']:.6f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    print(f"  Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
    
    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)


if __name__ == '__main__':
    main()
