"""
PhiDelayNet Models Package

This package contains the core neural network models used in the PhiDelayNet project:
- DynamicDelayModule: Physics-inspired delay learning module
- PhiDelayNet: Main neural network with dynamic delay capabilities
- BaselineLSTM: Standard LSTM baseline for comparison
"""

from .dynamic_delay_module import DynamicDelayModule
from .phidelaynet import PhiDelayNet
from .baseline_lstm import BaselineLSTM

__all__ = ['DynamicDelayModule', 'PhiDelayNet', 'BaselineLSTM']
