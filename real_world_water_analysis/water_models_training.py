#!/usr/bin/env python3
"""
Water Models Training for PhiDelayNet Project

This script trains both PhiDelayNet and baseline LSTM models on real-world water data
and compares their performance.

Author: PhiDelayNet Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import sys
import time

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.phidelaynet import PhiDelayNet
from models.baseline_lstm import BaselineLSTM
from utils.metrics import calculate_metrics
from utils.visualization import plot_comparison

class WaterDataTrainer:
    """
    Trainer class for water data models.
    """
    
    def __init__(self, data_path, sequence_length=30, train_split=0.8, batch_size=64):
        """
        Initialize the trainer.
        
        Args:
            data_path (str): Path to processed water data
            sequence_length (int): Length of input sequences
            train_split (float): Fraction of data for training
            batch_size (int): Batch size for training
        """
        self.data_path = data_path
        self.sequence_length = sequence_length
        self.train_split = train_split
        self.batch_size = batch_size
        
        # Initialize scalers
        self.input_scaler = MinMaxScaler()
        self.output_scaler = MinMaxScaler()
        
        # Training parameters
        self.epochs = 100
        self.learning_rate = 0.001
        self.patience = 15
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
    def load_and_prepare_data(self):
        """
        Load and prepare data for training.
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test, input_scaler, output_scaler)
        """
        print("🔄 Loading and preparing data...")
        
        # Load processed data
        if not os.path.exists(self.data_path):
            print(f"🔴 Error: Data file '{self.data_path}' not found")
            print("   Please run 'water_data_preprocessor.py' first")
            return None, None, None, None, None, None
        
        df = pd.read_csv(self.data_path, index_col=0, parse_dates=True)
        print(f"✅ Data loaded: {len(df)} records")
        
        # Prepare input (precipitation) and output (discharge) data
        input_data = df['precipitation'].values.reshape(-1, 1)
        output_data = df['discharge'].values.reshape(-1, 1)
        
        # Normalize data
        input_scaled = self.input_scaler.fit_transform(input_data)
        output_scaled = self.output_scaler.fit_transform(output_data)
        
        # Create sequences
        X, y = self._create_sequences(input_scaled, output_scaled)
        print(f"✅ Sequences created: {len(X)} samples")
        
        # Split into train/test
        train_size = int(len(X) * self.train_split)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        print(f"✅ Data split: {len(X_train)} train, {len(X_test)} test")
        
        return X_train, X_test, y_train, y_test, self.input_scaler, self.output_scaler
    
    def _create_sequences(self, input_data, output_data):
        """
        Create input-output sequences for time series prediction.
        
        Args:
            input_data (np.ndarray): Input time series
            output_data (np.ndarray): Output time series
            
        Returns:
            tuple: (X, y) sequences
        """
        X, y = [], []
        for i in range(len(input_data) - self.sequence_length):
            X.append(input_data[i:(i + self.sequence_length)])
            y.append(output_data[i + self.sequence_length])
        return np.array(X), np.array(y)
    
    def create_data_loaders(self, X_train, y_train, X_test, y_test):
        """
        Create PyTorch data loaders.
        
        Args:
            X_train, y_train, X_test, y_test: Training and test data
            
        Returns:
            tuple: (train_loader, test_loader)
        """
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test).to(self.device)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        # Create loaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, test_loader
    
    def train_model(self, model, train_loader, test_loader, model_name):
        """
        Train a model and return training history.
        
        Args:
            model: PyTorch model to train
            train_loader, test_loader: Data loaders
            model_name (str): Name of the model for logging
            
        Returns:
            dict: Training history
        """
        print(f"\n🚀 Training {model_name}...")
        
        # Move model to device
        model = model.to(self.device)
        
        # Loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'best_val_loss': float('inf'),
            'patience_counter': 0
        }
        
        # Training loop
        start_time = time.time()
        
        for epoch in range(self.epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                
                if model_name == 'PhiDelayNet':
                    predictions, delays = model(batch_X)
                else:
                    predictions = model(batch_X)
                
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    if model_name == 'PhiDelayNet':
                        predictions, delays = model(batch_X)
                    else:
                        predictions = model(batch_X)
                    
                    loss = criterion(predictions, batch_y)
                    val_loss += loss.item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(test_loader)
            
            # Update history
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            
            # Learning rate scheduling
            scheduler.step(avg_val_loss)
            
            # Early stopping
            if avg_val_loss < history['best_val_loss']:
                history['best_val_loss'] = avg_val_loss
                history['patience_counter'] = 0
                # Save best model
                if model_name == 'PhiDelayNet':
                    torch.save(model.state_dict(), 'phidelaynet_best_model.pth')
                else:
                    torch.save(model.state_dict(), 'lstm_best_model.pth')
            else:
                history['patience_counter'] += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"   Epoch {epoch+1:3d}/{self.epochs}: "
                      f"Train Loss: {avg_train_loss:.6f}, "
                      f"Val Loss: {avg_val_loss:.6f}")
            
            # Early stopping check
            if history['patience_counter'] >= self.patience:
                print(f"   Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        print(f"✅ {model_name} training completed in {training_time:.2f} seconds")
        
        return history
    
    def evaluate_model(self, model, test_loader, model_name, output_scaler):
        """
        Evaluate a trained model.
        
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            model_name (str): Name of the model
            output_scaler: Scaler for denormalizing predictions
            
        Returns:
            tuple: (predictions, actual_values, metrics)
        """
        print(f"🔍 Evaluating {model_name}...")
        
        model.eval()
        predictions = []
        actual_values = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                if model_name == 'PhiDelayNet':
                    batch_pred, delays = model(batch_X)
                else:
                    batch_pred = model(batch_X)
                
                predictions.extend(batch_pred.cpu().numpy())
                actual_values.extend(batch_y.cpu().numpy())
        
        # Convert to numpy arrays
        predictions = np.array(predictions)
        actual_values = np.array(actual_values)
        
        # Denormalize predictions
        predictions_denorm = output_scaler.inverse_transform(predictions)
        actual_denorm = output_scaler.inverse_transform(actual_values)
        
        # Calculate metrics
        metrics = calculate_metrics(actual_denorm, predictions_denorm)
        
        print(f"✅ {model_name} evaluation completed")
        print(f"   MSE: {metrics['MSE']:.4f}")
        print(f"   RMSE: {metrics['RMSE']:.4f}")
        print(f"   MAE: {metrics['MAE']:.4f}")
        print(f"   R²: {metrics['R²']:.4f}")
        
        return predictions_denorm, actual_denorm, metrics
    
    def run_training(self):
        """
        Run the complete training pipeline.
        """
        print("🌊 Water Models Training Pipeline")
        print("=" * 40)
        
        # Load and prepare data
        data_result = self.load_and_prepare_data()
        if data_result[0] is None:
            return
        
        X_train, X_test, y_train, y_test, input_scaler, output_scaler = data_result
        
        # Create data loaders
        train_loader, test_loader = self.create_data_loaders(X_train, y_train, X_test, y_test)
        
        # Initialize models
        input_size = 1
        hidden_size = 64
        num_layers = 2
        
        pdn_model = PhiDelayNet(input_size=input_size, hidden_size=hidden_size, 
                               num_layers=num_layers, dropout=0.3)
        lstm_model = BaselineLSTM(input_size=input_size, hidden_size=hidden_size, 
                                 num_layers=num_layers, dropout=0.3)
        
        # Train models
        print("\n" + "="*50)
        pdn_history = self.train_model(pdn_model, train_loader, test_loader, "PhiDelayNet")
        print("\n" + "="*50)
        lstm_history = self.train_model(lstm_model, train_loader, test_loader, "LSTM")
        
        # Load best models
        pdn_model.load_state_dict(torch.load('phidelaynet_best_model.pth'))
        lstm_model.load_state_dict(torch.load('lstm_best_model.pth'))
        
        # Evaluate models
        print("\n" + "="*50)
        pdn_pred, pdn_actual, pdn_metrics = self.evaluate_model(
            pdn_model, test_loader, "PhiDelayNet", output_scaler)
        print("\n" + "="*50)
        lstm_pred, lstm_actual, lstm_metrics = self.evaluate_model(
            lstm_model, test_loader, "LSTM", output_scaler)
        
        # Compare models
        print("\n" + "="*50)
        print("📊 Model Comparison")
        print("="*50)
        
        comparison_df = pd.DataFrame({
            'Metric': ['MSE', 'RMSE', 'MAE', 'R²'],
            'PhiDelayNet': [pdn_metrics['MSE'], pdn_metrics['RMSE'], 
                           pdn_metrics['MAE'], pdn_metrics['R²']],
            'LSTM': [lstm_metrics['MSE'], lstm_metrics['RMSE'], 
                     lstm_metrics['MAE'], lstm_metrics['R²']]
        })
        
        print(comparison_df.to_string(index=False))
        
        # Save results
        self._save_results(pdn_pred, lstm_pred, pdn_actual, pdn_metrics, lstm_metrics)
        
        # Generate comparison plot
        self._generate_comparison_plot(pdn_pred, lstm_pred, pdn_actual)
        
        print("\n🎉 Training pipeline completed successfully!")
        print("   Next step: Run 'water_delay_analysis.py' to analyze learned delays")
    
    def _save_results(self, pdn_pred, lstm_pred, actual, pdn_metrics, lstm_metrics):
        """Save training results to files."""
        print("\n💾 Saving results...")
        
        # Save predictions
        results_df = pd.DataFrame({
            'actual': actual.flatten(),
            'phidelaynet_pred': pdn_pred.flatten(),
            'lstm_pred': lstm_pred.flatten()
        })
        results_df.to_csv('water_models_predictions.csv', index=False)
        
        # Save metrics
        metrics_df = pd.DataFrame({
            'Model': ['PhiDelayNet', 'LSTM'],
            'MSE': [pdn_metrics['MSE'], lstm_metrics['MSE']],
            'RMSE': [pdn_metrics['RMSE'], lstm_metrics['RMSE']],
            'MAE': [pdn_metrics['MAE'], lstm_metrics['MAE']],
            'R²': [pdn_metrics['R²'], lstm_metrics['R²']]
        })
        metrics_df.to_csv('water_models_metrics.csv', index=False)
        
        print("✅ Results saved to 'water_models_predictions.csv' and 'water_models_metrics.csv'")
    
    def _generate_comparison_plot(self, pdn_pred, lstm_pred, actual):
        """Generate comparison plot of model predictions."""
        print("📈 Generating comparison plot...")
        
        # Create comparison plot
        plot_comparison(
            actual=actual,
            predictions_dict={
                'PhiDelayNet': pdn_pred,
                'LSTM': lstm_pred
            },
            title="Water Data Model Comparison",
            save_path="water_models_comparison.png"
        )
        
        print("✅ Comparison plot saved as 'water_models_comparison.png'")

def main():
    """Main function to run the training pipeline."""
    # Check if processed data exists
    if not os.path.exists('processed_water_data.csv'):
        print("🔴 Error: Processed water data not found")
        print("   Please run 'water_data_preprocessor.py' first")
        return
    
    # Initialize trainer
    trainer = WaterDataTrainer(
        data_path='processed_water_data.csv',
        sequence_length=30,
        train_split=0.8,
        batch_size=64
    )
    
    # Run training
    trainer.run_training()

if __name__ == "__main__":
    main()
