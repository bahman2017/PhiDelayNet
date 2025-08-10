"""
PhiDelayNet: Physics-Informed Time Delay Neural Network

This is the main neural network architecture that combines the DynamicDelayModule
with LSTM layers for time series prediction with learned delays.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .dynamic_delay_module import DynamicDelayModule


class PhiDelayNet(nn.Module):
    """
    PhiDelayNet: A neural network that learns dynamic delays for time series prediction.
    
    This architecture combines:
    - DynamicDelayModule for physics-inspired delay learning
    - LSTM layers for sequence modeling
    - Fully connected layers for final prediction
    """
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.3):
        """
        Initialize PhiDelayNet.
        
        Args:
            input_size (int): Number of input features
            hidden_size (int): Size of LSTM hidden layers
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate for regularization
        """
        super().__init__()
        
        # Dynamic delay module
        self.delay_module = DynamicDelayModule()
        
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
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input sequence tensor of shape (batch_size, seq_len, features)
            
        Returns:
            tuple: (prediction, delays) where prediction is the output and delays are learned delays
        """
        # Learn dynamic delays for the input sequence
        delays = self.delay_module(x)
        
        # Apply delays to input (weighted input)
        weighted_x = x * (1 + delays.unsqueeze(-1))
        
        # Process through LSTM layers
        lstm_out, _ = self.lstm(weighted_x)
        
        # Take the last output and apply final layers
        out = self.dropout(lstm_out[:, -1, :])
        out = F.relu(self.linear1(out))
        prediction = self.linear2(out)
        
        return prediction, delays
