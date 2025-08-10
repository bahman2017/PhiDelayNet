"""
Dynamic Delay Module for PhiDelayNet

This module implements a physics-inspired approach to learning dynamic delays
in time series data, incorporating concepts from 5D scalar field theory.
"""

import torch
import torch.nn as nn


class DynamicDelayModule(nn.Module):
    """
    A physics-inspired module that learns dynamic delays for time series prediction.
    
    This module combines:
    - Variance-based delay learning
    - High-frequency component analysis
    - Yukawa potential-inspired mode interactions
    """
    
    def __init__(self, num_modes=2, R=10.0):
        """
        Initialize the Dynamic Delay Module.
        
        Args:
            num_modes (int): Number of Yukawa modes to consider
            R (float): Characteristic length scale for Yukawa interactions
        """
        super().__init__()
        self.num_modes = num_modes
        self.R = R
        
        # Learnable parameters
        self.phi_0 = nn.Parameter(torch.randn(1) * 0.1)  # Base delay
        self.beta = nn.Parameter(torch.tensor(0.1))       # High-frequency coupling
        self.mode_amplitudes = nn.Parameter(torch.randn(self.num_modes))  # Mode strengths
    
    def forward(self, x_window):
        """
        Compute dynamic delays for input sequences.
        
        Args:
            x_window (torch.Tensor): Input sequence tensor of shape (batch_size, seq_len, features)
            
        Returns:
            torch.Tensor: Learned delay values for each sequence
        """
        # Variance-based delay term
        var_term = torch.exp(-torch.var(x_window, dim=1, unbiased=False))
        
        # High-frequency component analysis using FFT
        x_fft = torch.fft.fft(x_window, dim=1)
        high_freq_part = x_fft[:, x_fft.shape[1] // 2:, :]
        rho_gamma = torch.mean(torch.abs(high_freq_part), dim=1)
        photonic_term = self.beta * rho_gamma
        
        # Yukawa potential-inspired mode interactions
        i = x_window.shape[1]  # Sequence length
        n = torch.arange(1, self.num_modes + 1, device=x_window.device).view(1, -1)
        yukawa_terms = self.mode_amplitudes * torch.exp(-n * i / self.R) / i
        yukawa_sum = torch.sum(yukawa_terms, dim=1).unsqueeze(-1)
        
        # Combine all terms to compute final delay
        delay = var_term * (self.phi_0 + yukawa_sum + photonic_term)
        
        return delay
