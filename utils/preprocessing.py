"""
Data Preprocessing Utilities for PhiDelayNet

This module provides functions for preparing data for neural network training,
including sequence creation and data normalization.
"""

import torch
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def create_sequences(input_data, output_data, seq_length):
    """
    Create input-output sequences for time series prediction.
    
    Args:
        input_data (torch.Tensor): Input data tensor
        output_data (torch.Tensor): Output data tensor
        seq_length (int): Length of input sequences
        
    Returns:
        tuple: (X, y) where X contains sequences and y contains targets
    """
    xs, ys = [], []
    
    for i in range(len(input_data) - seq_length):
        x = input_data[i:(i + seq_length)]
        y = output_data[i + seq_length]
        xs.append(x)
        ys.append(y)
    
    return torch.stack(xs), torch.stack(ys)


def normalize_data(data, scaler=None, fit=True):
    """
    Normalize data using MinMaxScaler.
    
    Args:
        data (np.array): Input data to normalize
        scaler (MinMaxScaler, optional): Pre-fitted scaler
        fit (bool): Whether to fit the scaler on the data
        
    Returns:
        tuple: (normalized_data, scaler)
    """
    if scaler is None:
        scaler = MinMaxScaler()
    
    if fit:
        normalized_data = scaler.fit_transform(data.reshape(-1, 1)).flatten()
    else:
        normalized_data = scaler.transform(data.reshape(-1, 1)).flatten()
    
    return normalized_data, scaler


def prepare_training_data(input_data, output_data, seq_length, train_split=0.8):
    """
    Prepare complete training and testing datasets.
    
    Args:
        input_data (np.array): Input features
        output_data (np.array): Output targets
        seq_length (int): Length of input sequences
        train_split (float): Fraction of data to use for training
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler_input, scaler_output)
    """
    # Normalize data
    input_normalized, scaler_input = normalize_data(input_data)
    output_normalized, scaler_output = normalize_data(output_data)
    
    # Convert to tensors
    input_tensor = torch.FloatTensor(input_normalized).view(-1, 1)
    output_tensor = torch.FloatTensor(output_normalized).view(-1, 1)
    
    # Create sequences
    X, y = create_sequences(input_tensor, output_tensor, seq_length)
    
    # Split into train/test
    train_size = int(len(X) * train_split)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    return X_train, X_test, y_train, y_test, scaler_input, scaler_output
