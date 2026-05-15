"""
Training pipeline for LSTM-GNN model
"""
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import os
from datetime import datetime
import json


class Trainer:
    """Training manager for the model"""
    
    def __init__(self, model, device='cpu', save_dir='models'):
        self.model = model
        self.device = device
        self.save_dir = save_dir
        self.model.to(device)
        
        os.makedirs(save_dir, exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(self, train_loader, optimizer, loss_fn, edge_index, edge_weight=None):
        """
        Train for one epoch
        
        Args:
            train_loader: DataLoader for training data
            optimizer: Optimizer
            loss_fn: Loss function
            edge_index: Graph edge indices
            edge_weight: Graph edge weights
        
        Returns:
            average loss for the epoch
        """
        self.model.train()
        total_loss = 0
        
        for batch_idx, (x, y) in enumerate(tqdm(train_loader, desc="Training")):
            x = x.to(self.device)
            y = y.to(self.device)
            
            # Reshape x to (batch_size * num_stocks, seq_len, features)
            batch_size = x.size(0)
            num_stocks = x.size(1)
            seq_len = x.size(2)
            features = x.size(3)
            
            x_reshaped = x.view(batch_size * num_stocks, seq_len, features)
            y_reshaped = y.view(batch_size * num_stocks, -1)
            
            # Forward pass
            optimizer.zero_grad()
            predictions = self.model(x_reshaped, edge_index, edge_weight)
            
            # Compute loss
            loss = loss_fn(predictions, y_reshaped)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def evaluate(self, val_loader, loss_fn, edge_index, edge_weight=None):
        """
        Evaluate model on validation data
        
        Args:
            val_loader: DataLoader for validation data
            loss_fn: Loss function
            edge_index: Graph edge indices
            edge_weight: Graph edge weights
        
        Returns:
            average validation loss
        """
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc="Validating"):
                x = x.to(self.device)
                y = y.to(self.device)
                
                batch_size = x.size(0)
                num_stocks = x.size(1)
                seq_len = x.size(2)
                features = x.size(3)
                
                x_reshaped = x.view(batch_size * num_stocks, seq_len, features)
                y_reshaped = y.view(batch_size * num_stocks, -1)
                
                predictions = self.model(x_reshaped, edge_index, edge_weight)
                loss = loss_fn(predictions, y_reshaped)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader, val_loader, num_epochs, learning_rate, 
              edge_index, edge_weight=None, early_stopping_patience=15):
        """
        Full training loop
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            num_epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
            edge_index: Graph edge indices
            edge_weight: Graph edge weights
            early_stopping_patience: Patience for early stopping
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, loss_fn, 
                                         edge_index, edge_weight)
            print(f"Train Loss: {train_loss:.6f}")
            
            # Validate
            val_loss = self.evaluate(val_loader, loss_fn, edge_index, edge_weight)
            print(f"Val Loss: {val_loss:.6f}")
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_model(f"best_model.pt")
                print(f"✓ New best validation loss: {val_loss:.6f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= early_stopping_patience:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break
        
        print("\nTraining completed!")
        self.save_checkpoint(f"final_checkpoint.pt")
    
    def save_model(self, filename):
        """Save model weights"""
        filepath = os.path.join(self.save_dir, filename)
        torch.save(self.model.state_dict(), filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filename):
        """Load model weights"""
        filepath = os.path.join(self.save_dir, filename)
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        print(f"Model loaded from {filepath}")
    
    def save_checkpoint(self, filename):
        """Save full checkpoint including training state"""
        filepath = os.path.join(self.save_dir, filename)
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filename):
        """Load full checkpoint"""
        filepath = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Checkpoint loaded from {filepath}")


def compute_metrics(predictions, targets):
    """
    Compute evaluation metrics
    
    Args:
        predictions: (N,) or (N, 1) array of predictions
        targets: (N,) or (N, 1) array of targets
    
    Returns:
        Dictionary with metrics
    """
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    
    # Mean Squared Error
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error
    mae = np.mean(np.abs(predictions - targets))
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((targets - predictions) / (np.abs(targets) + 1e-10))) * 100
    
    # Directional Accuracy
    pred_direction = np.diff(predictions) > 0
    true_direction = np.diff(targets) > 0
    directional_accuracy = np.mean(pred_direction == true_direction) * 100
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'directional_accuracy': directional_accuracy
    }
