"""
Baseline LSTM Model for Time Series Prediction

This module provides a standard LSTM baseline for comparison with PhiDelayNet.
It serves as a reference implementation to evaluate the effectiveness of
the physics-inspired delay learning approach.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineLSTM(nn.Module):
    """
    Standard LSTM model for time series prediction.
    
    This is a baseline implementation that does not include dynamic delay learning,
    making it suitable for comparison with PhiDelayNet.
    """
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.3):
        """
        Initialize the Baseline LSTM.
        
        Args:
            input_size (int): Number of input features
            hidden_size (int): Size of LSTM hidden layers
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate for regularization
        """
        super().__init__()
        
        # LSTM layers for sequence modeling
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers for final prediction
        self.linear1 = nn.Linear(hidden_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        """
        Forward pass through the LSTM network.
        
        Args:
            x (torch.Tensor): Input sequence tensor of shape (batch_size, seq_len, features)
            
        Returns:
            torch.Tensor: Predicted output values
        """
        # Process through LSTM layers
        lstm_out, _ = self.lstm(x)
        
        # Take the last output and apply final layers
        out = self.dropout(lstm_out[:, -1, :])
        out = F.relu(self.linear1(out))
        prediction = self.linear2(out)
        
        return prediction
