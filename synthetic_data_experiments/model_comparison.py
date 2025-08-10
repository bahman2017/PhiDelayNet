#!/usr/bin/env python3
"""
Model Comparison for PhiDelayNet Experiments

This script compares PhiDelayNet against various baseline models on synthetic
datasets with known delay patterns to validate performance.

Author: PhiDelayNet Team
Date: 2024
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.phidelaynet import PhiDelayNet
from models.baseline_lstm import BaselineLSTM
from utils.metrics import calculate_metrics
from utils.preprocessing import normalize_data

class GRUModel(nn.Module):
    """Gated Recurrent Unit baseline model."""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float = 0.3):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, 
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        gru_out, _ = self.gru(x)
        # Take the last output
        last_output = gru_out[:, -1, :]
        output = self.fc(self.dropout(last_output))
        return output

class TransformerModel(nn.Module):
    """Transformer baseline model."""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                 num_heads: int = 8, dropout: float = 0.3):
        super(TransformerModel, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1000, hidden_size))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        batch_size, seq_len, _ = x.shape
        
        # Project input to hidden size
        x = self.input_projection(x)
        
        # Add positional encoding
        pos_enc = self.pos_encoding[:seq_len, :].unsqueeze(0)
        x = x + pos_enc
        
        # Apply transformer
        transformer_out = self.transformer(x)
        
        # Take mean of sequence outputs
        sequence_mean = torch.mean(transformer_out, dim=1)
        
        # Project to output
        output = self.output_projection(self.dropout(sequence_mean))
        return output

class LinearRegressionModel(nn.Module):
    """Simple linear regression baseline."""
    
    def __init__(self, input_size: int, sequence_length: int):
        super(LinearRegressionModel, self).__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(input_size * sequence_length, 1)
        
    def forward(self, x):
        # Flatten the sequence
        x = self.flatten(x)
        # Apply linear transformation
        output = self.linear(x)
        return output

class ModelComparison:
    """
    Compares PhiDelayNet against various baseline models on synthetic data.
    """
    
    def __init__(self, device: str = 'auto'):
        """
        Initialize the model comparison.
        
        Args:
            device: Device to use for training ('auto', 'cpu', or 'cuda')
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🚀 Using device: {self.device}")
        
        # Create results directory
        os.makedirs('results/performance_metrics', exist_ok=True)
        os.makedirs('results/trained_models', exist_ok=True)
        
        # Initialize models
        self.models = {}
        self.model_configs = {}
        
    def setup_models(self, input_size: int, sequence_length: int):
        """
        Setup all models for comparison.
        
        Args:
            input_size: Number of input features
            sequence_length: Length of input sequences
        """
        print("🔄 Setting up models for comparison...")
        
        # Common hyperparameters
        hidden_size = 64
        num_layers = 2
        dropout = 0.3
        
        # PhiDelayNet
        self.models['PhiDelayNet'] = PhiDelayNet(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        
        # LSTM baseline
        self.models['LSTM'] = BaselineLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        
        # GRU baseline
        self.models['GRU'] = GRUModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        
        # Transformer baseline
        self.models['Transformer'] = TransformerModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        
        # Linear regression baseline
        self.models['Linear'] = LinearRegressionModel(
            input_size=input_size,
            sequence_length=sequence_length
        ).to(self.device)
        
        # Store configurations
        self.model_configs = {
            'PhiDelayNet': {'hidden_size': hidden_size, 'num_layers': num_layers, 'dropout': dropout},
            'LSTM': {'hidden_size': hidden_size, 'num_layers': num_layers, 'dropout': dropout},
            'GRU': {'hidden_size': hidden_size, 'num_layers': num_layers, 'dropout': dropout},
            'Transformer': {'hidden_size': hidden_size, 'num_layers': num_layers, 'dropout': dropout},
            'Linear': {'input_size': input_size, 'sequence_length': sequence_length}
        }
        
        print(f"✅ {len(self.models)} models setup completed")
        
        # Print model information
        for name, model in self.models.items():
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"   {name}: {total_params:,} parameters ({trainable_params:,} trainable)")
    
    def prepare_data(self, input_sequences: np.ndarray, output_sequences: np.ndarray,
                    batch_size: int = 32) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare data loaders for training and testing.
        
        Args:
            input_sequences: Input sequences
            output_sequences: Output sequences
            batch_size: Batch size for training
            
        Returns:
            Tuple of (train_loader, test_loader)
        """
        print("🔄 Preparing data loaders...")
        
        # Convert to tensors
        X = torch.FloatTensor(input_sequences)
        y = torch.FloatTensor(output_sequences[:, -1])  # Take last output value
        
        # Create train/test split
        n_train = int(0.8 * len(X))
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]
        
        # Create datasets
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"✅ Train: {len(X_train)} samples, Test: {len(X_test)} samples")
        print(f"✅ Batch size: {batch_size}")
        
        return train_loader, test_loader
    
    def train_model(self, model_name: str, model: nn.Module, 
                   train_loader: DataLoader, test_loader: DataLoader,
                   epochs: int = 100, learning_rate: float = 0.001,
                   patience: int = 20) -> Dict[str, List[float]]:
        """
        Train a single model.
        
        Args:
            model_name: Name of the model
            model: PyTorch model
            train_loader: Training data loader
            test_loader: Test data loader
            epochs: Maximum number of epochs
            learning_rate: Learning rate
            patience: Early stopping patience
            
        Returns:
            Dictionary with training history
        """
        print(f"🔄 Training {model_name}...")
        
        # Setup optimizer and loss
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        # Training history
        train_losses = []
        test_losses = []
        best_test_loss = float('inf')
        patience_counter = 0
        
        # Training loop
        for epoch in tqdm(range(epochs), desc=f"Training {model_name}"):
            # Training phase
            model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                
                if model_name == 'PhiDelayNet':
                    outputs, _ = model(batch_X)
                else:
                    outputs = model(batch_X)
                
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Testing phase
            model.eval()
            test_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    if model_name == 'PhiDelayNet':
                        outputs, _ = model(batch_X)
                    else:
                        outputs = model(batch_X)
                    
                    loss = criterion(outputs.squeeze(), batch_y)
                    test_loss += loss.item()
                
                test_loss /= len(test_loader)
                test_losses.append(test_loss)
            
            # Early stopping
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), f'results/trained_models/{model_name.lower()}_best_model.pth')
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"   Early stopping at epoch {epoch + 1}")
                break
            
            # Print progress
            if (epoch + 1) % 20 == 0:
                print(f"   Epoch {epoch + 1}/{epochs}: Train Loss: {train_loss:.6f}, Test Loss: {test_loss:.6f}")
        
        print(f"✅ {model_name} training completed")
        return {'train_losses': train_losses, 'test_losses': test_losses}
    
    def evaluate_model(self, model_name: str, model: nn.Module, 
                      test_loader: DataLoader, true_delays: np.ndarray) -> Dict[str, float]:
        """
        Evaluate a trained model.
        
        Args:
            model_name: Name of the model
            model: Trained PyTorch model
            test_loader: Test data loader
            true_delays: True delay values for delay accuracy calculation
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"🔍 Evaluating {model_name}...")
        
        model.eval()
        predictions = []
        actuals = []
        learned_delays = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                if model_name == 'PhiDelayNet':
                    outputs, delays = model(batch_X)
                    learned_delays.extend(delays.cpu().numpy().flatten())
                else:
                    outputs = model(batch_X)
                
                predictions.extend(outputs.cpu().numpy().flatten())
                actuals.extend(batch_y.cpu().numpy().flatten())
        
        # Calculate basic metrics
        metrics = calculate_metrics(np.array(actuals), np.array(predictions))
        
        # Calculate delay accuracy for PhiDelayNet
        if model_name == 'PhiDelayNet' and len(learned_delays) > 0:
            # Use test set delays
            test_delays = true_delays[-len(learned_delays):]
            if len(test_delays.shape) > 1:
                # For variable delays, take mean
                test_delays = np.mean(test_delays, axis=1)
            
            # Calculate delay correlation
            delay_correlation = np.corrcoef(test_delays, learned_delays)[0, 1]
            if np.isnan(delay_correlation):
                delay_correlation = 0.0
            
            metrics['Delay_Correlation'] = delay_correlation
            metrics['Delay_MAE'] = np.mean(np.abs(np.array(test_delays) - np.array(learned_delays)))
        
        print(f"✅ {model_name} evaluation completed")
        return metrics
    
    def run_comparison(self, dataset_path: str, epochs: int = 100, 
                      learning_rate: float = 0.001, batch_size: int = 32) -> Dict[str, Dict]:
        """
        Run complete model comparison on a dataset.
        
        Args:
            dataset_path: Path to the dataset file
            epochs: Number of training epochs
            learning_rate: Learning rate for training
            batch_size: Batch size for training
            
        Returns:
            Dictionary with all results
        """
        print(f"🔬 Running model comparison on {dataset_path}...")
        
        # Load dataset
        data = np.load(dataset_path)
        input_sequences = data['train_input']
        output_sequences = data['train_output']
        true_delays = data['train_delays']
        
        print(f"📊 Dataset loaded: {input_sequences.shape}")
        
        # Setup models
        input_size = input_sequences.shape[2]
        sequence_length = input_sequences.shape[1]
        self.setup_models(input_size, sequence_length)
        
        # Prepare data
        train_loader, test_loader = self.prepare_data(input_sequences, output_sequences, batch_size)
        
        # Training and evaluation results
        results = {}
        training_history = {}
        
        # Train and evaluate each model
        for model_name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"Processing {model_name}")
            print(f"{'='*50}")
            
            # Train model
            history = self.train_model(
                model_name, model, train_loader, test_loader,
                epochs=epochs, learning_rate=learning_rate
            )
            training_history[model_name] = history
            
            # Evaluate model
            metrics = self.evaluate_model(model_name, model, test_loader, true_delays)
            results[model_name] = metrics
            
            print(f"📊 {model_name} Results:")
            for metric, value in metrics.items():
                print(f"   {metric}: {value:.6f}")
        
        # Save results
        self.save_results(results, training_history, dataset_path)
        
        # Create visualizations
        self.create_comparison_plots(results, training_history, dataset_path)
        
        return results
    
    def save_results(self, results: Dict[str, Dict], training_history: Dict[str, Dict], dataset_path: str):
        """Save comparison results to files."""
        print("💾 Saving results...")
        
        # Save metrics
        metrics_df = pd.DataFrame(results).T
        dataset_name = os.path.basename(dataset_path).replace('.npz', '')
        metrics_df.to_csv(f'results/performance_metrics/{dataset_name}_model_comparison.csv')
        
        # Save training history
        history_data = {}
        max_length = 0
        
        # Find the maximum length of training histories
        for model_name, history in training_history.items():
            for metric, values in history.items():
                max_length = max(max_length, len(values))
        
        # Pad all arrays to the same length
        for model_name, history in training_history.items():
            for metric, values in history.items():
                # Pad with the last value to maintain the same length
                padded_values = list(values) + [values[-1]] * (max_length - len(values))
                history_data[f'{model_name}_{metric}'] = padded_values
        
        history_df = pd.DataFrame(history_data)
        history_df.to_csv(f'results/performance_metrics/{dataset_name}_training_history.csv', index=False)
        
        print(f"✅ Results saved to results/performance_metrics/")
    
    def create_comparison_plots(self, results: Dict[str, Dict], training_history: Dict[str, Dict], dataset_path: str):
        """Create comparison visualizations."""
        print("🎨 Creating comparison plots...")
        
        dataset_name = os.path.basename(dataset_path).replace('.npz', '')
        
        # 1. Performance comparison bar plot
        # Calculate subplot layout based on number of metrics
        metrics_to_plot = ['MSE', 'RMSE', 'MAE', 'R²']
        if 'PhiDelayNet' in results and 'Delay_Correlation' in results['PhiDelayNet']:
            metrics_to_plot.append('Delay_Correlation')
        
        num_metrics = len(metrics_to_plot)
        cols = min(3, num_metrics)  # Max 3 columns
        rows = (num_metrics + cols - 1) // cols  # Calculate needed rows
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if num_metrics == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i, metric in enumerate(metrics_to_plot):
            row = i // cols
            col = i % cols
            ax = axes[row, col]
            
            values = []
            labels = []
            for model_name, model_results in results.items():
                if metric in model_results:
                    values.append(model_results[metric])
                    labels.append(model_name)
            
            if values:
                bars = ax.bar(labels, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
                ax.set_title(f'{metric} Comparison')
                ax.set_ylabel(metric)
                ax.grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{value:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f'results/performance_metrics/{dataset_name}_model_comparison.png', 
                   dpi=300, bbox_inches='tight')
        
        # 2. Training history plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, model_name in enumerate(training_history.keys()):
            if i < len(axes):
                ax = axes[i]
                history = training_history[model_name]
                
                ax.plot(history['train_losses'], label='Train Loss', alpha=0.7)
                ax.plot(history['test_losses'], label='Test Loss', alpha=0.7)
                ax.set_title(f'{model_name} Training History')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Loss')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(f'results/performance_metrics/{dataset_name}_training_history.png', 
                   dpi=300, bbox_inches='tight')
        
        print(f"✅ Plots saved to results/performance_metrics/")

def main():
    """Main function to run model comparison."""
    print("🔬 Model Comparison for PhiDelayNet Experiments")
    print("=" * 60)
    
    # Initialize comparison
    comparison = ModelComparison()
    
    # Check if datasets exist
    dataset_dir = 'results/synthetic_datasets'
    if not os.path.exists(dataset_dir):
        print("🔴 Error: No synthetic datasets found!")
        print("   Please run data_generator.py first to create datasets.")
        return
    
    # Find available datasets
    available_datasets = [f for f in os.listdir(dataset_dir) if f.endswith('.npz')]
    
    if not available_datasets:
        print("🔴 Error: No .npz datasets found in results/synthetic_datasets/")
        return
    
    print(f"📁 Found {len(available_datasets)} datasets:")
    for dataset in available_datasets:
        print(f"   - {dataset}")
    
    # Run comparison on each dataset
    for dataset in available_datasets:
        print(f"\n{'='*60}")
        print(f"Running comparison on {dataset}")
        print(f"{'='*60}")
        
        dataset_path = os.path.join(dataset_dir, dataset)
        results = comparison.run_comparison(
            dataset_path=dataset_path,
            epochs=100,
            learning_rate=0.001,
            batch_size=32
        )
        
        print(f"\n✅ Comparison completed for {dataset}")
    
    print(f"\n🎉 All model comparisons completed successfully!")
    print(f"📁 Results saved in: results/performance_metrics/")

if __name__ == "__main__":
    main()
