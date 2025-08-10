#!/usr/bin/env python3
"""
Synthetic Data Generator for PhiDelayNet Experiments

This module generates synthetic datasets with known delay patterns to validate
and benchmark PhiDelayNet against various baseline models.

Author: PhiDelayNet Team
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

@dataclass
class DatasetConfig:
    """Configuration for synthetic dataset generation."""
    num_samples: int = 10000
    sequence_length: int = 50
    num_features: int = 1
    noise_level: float = 0.05
    delay_type: str = 'linear'  # 'linear', 'nonlinear', 'seasonal', 'chaotic'
    seed: int = 42

class SyntheticDataGenerator:
    """
    Generates synthetic datasets with known delay patterns for experimentation.
    """
    
    def __init__(self, config: DatasetConfig):
        """
        Initialize the data generator.
        
        Args:
            config: Configuration object for dataset generation
        """
        self.config = config
        np.random.seed(config.seed)
        
        # Create results directory
        os.makedirs('results/synthetic_datasets', exist_ok=True)
        
    def generate_linear_delays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate data with linear (constant) delays.
        
        Returns:
            Tuple of (input_sequences, output_sequences, true_delays)
        """
        print("🔄 Generating linear delay dataset...")
        
        # Generate input sequences
        input_sequences = np.random.randn(self.config.num_samples, self.config.sequence_length, self.config.num_features)
        
        # Create constant delays for each sequence
        true_delays = np.random.uniform(0.1, 0.9, self.config.num_samples)
        
        # Generate outputs with delays
        output_sequences = np.zeros((self.config.num_samples, self.config.sequence_length))
        
        for i in range(self.config.num_samples):
            delay = true_delays[i]
            delay_steps = int(delay * self.config.sequence_length)
            
            for t in range(self.config.sequence_length):
                if t >= delay_steps:
                    # Output depends on delayed input
                    output_sequences[i, t] = (
                        0.7 * input_sequences[i, t - delay_steps, 0] +
                        0.3 * np.random.randn() * self.config.noise_level
                    )
                else:
                    # Initial values
                    output_sequences[i, t] = np.random.randn() * 0.1
        
        return input_sequences, output_sequences, true_delays
    
    def generate_nonlinear_delays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate data with nonlinear delays based on input magnitude.
        
        Returns:
            Tuple of (input_sequences, output_sequences, true_delays)
        """
        print("🔄 Generating nonlinear delay dataset...")
        
        # Generate input sequences
        input_sequences = np.random.randn(self.config.num_samples, self.config.sequence_length, self.config.num_features)
        
        # Calculate delays based on input magnitude
        input_magnitudes = np.mean(np.abs(input_sequences), axis=(1, 2))
        true_delays = 0.1 + 0.8 * (input_magnitudes - np.min(input_magnitudes)) / (np.max(input_magnitudes) - np.min(input_magnitudes))
        
        # Generate outputs with variable delays
        output_sequences = np.zeros((self.config.num_samples, self.config.sequence_length))
        
        for i in range(self.config.num_samples):
            delay = true_delays[i]
            delay_steps = int(delay * self.config.sequence_length)
            
            for t in range(self.config.sequence_length):
                if t >= delay_steps:
                    # Nonlinear transformation with delay
                    delayed_input = input_sequences[i, t - delay_steps, 0]
                    output_sequences[i, t] = (
                        0.5 * delayed_input + 
                        0.3 * delayed_input**2 + 
                        0.2 * np.random.randn() * self.config.noise_level
                    )
                else:
                    output_sequences[i, t] = np.random.randn() * 0.1
        
        return input_sequences, output_sequences, true_delays
    
    def generate_seasonal_delays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate data with seasonal (periodic) delay patterns.
        
        Returns:
            Tuple of (input_sequences, output_sequences, true_delays)
        """
        print("🔄 Generating seasonal delay dataset...")
        
        # Generate input sequences
        input_sequences = np.random.randn(self.config.num_samples, self.config.sequence_length, self.config.num_features)
        
        # Create seasonal delays
        time_steps = np.arange(self.config.sequence_length)
        seasonal_pattern = 0.3 + 0.4 * np.sin(2 * np.pi * time_steps / (self.config.sequence_length / 4))
        
        # Add some randomness to delays
        true_delays = np.tile(seasonal_pattern, (self.config.num_samples, 1))
        true_delays += np.random.normal(0, 0.05, true_delays.shape)
        true_delays = np.clip(true_delays, 0.1, 0.9)
        
        # Generate outputs with seasonal delays
        output_sequences = np.zeros((self.config.num_samples, self.config.sequence_length))
        
        for i in range(self.config.num_samples):
            for t in range(self.config.sequence_length):
                delay = true_delays[i, t]
                delay_steps = int(delay * self.config.sequence_length)
                
                if t >= delay_steps:
                    # Seasonal pattern in output
                    seasonal_factor = 1 + 0.5 * np.sin(2 * np.pi * t / (self.config.sequence_length / 4))
                    output_sequences[i, t] = (
                        seasonal_factor * input_sequences[i, t - delay_steps, 0] +
                        np.random.randn() * self.config.noise_level
                    )
                else:
                    output_sequences[i, t] = np.random.randn() * 0.1
        
        return input_sequences, output_sequences, true_delays
    
    def generate_chaotic_delays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate data with chaotic (unpredictable) delay patterns.
        
        Returns:
            Tuple of (input_sequences, output_sequences, true_delays)
        """
        print("🔄 Generating chaotic delay dataset...")
        
        # Generate input sequences
        input_sequences = np.random.randn(self.config.num_samples, self.config.sequence_length, self.config.num_features)
        
        # Create chaotic delays using logistic map
        def logistic_map(r, x0, n):
            x = x0
            sequence = []
            for _ in range(n):
                x = r * x * (1 - x)
                sequence.append(x)
            return np.array(sequence)
        
        # Generate chaotic delays for each sequence
        true_delays = np.zeros((self.config.num_samples, self.config.sequence_length))
        for i in range(self.config.num_samples):
            r = 3.8 + 0.2 * np.random.rand()  # Chaotic regime
            x0 = 0.1 + 0.8 * np.random.rand()
            chaotic_seq = logistic_map(r, x0, self.config.sequence_length)
            # Scale to [0.1, 0.9] range
            true_delays[i] = 0.1 + 0.8 * (chaotic_seq - np.min(chaotic_seq)) / (np.max(chaotic_seq) - np.min(chaotic_seq))
        
        # Generate outputs with chaotic delays
        output_sequences = np.zeros((self.config.num_samples, self.config.sequence_length))
        
        for i in range(self.config.num_samples):
            for t in range(self.config.sequence_length):
                delay = true_delays[i, t]
                delay_steps = int(delay * self.config.sequence_length)
                
                if t >= delay_steps:
                    # Chaotic transformation
                    delayed_input = input_sequences[i, t - delay_steps, 0]
                    output_sequences[i, t] = (
                        0.6 * delayed_input + 
                        0.4 * np.tanh(delayed_input) +
                        np.random.randn() * self.config.noise_level
                    )
                else:
                    output_sequences[i, t] = np.random.randn() * 0.1
        
        return input_sequences, output_sequences, true_delays
    
    def generate_dataset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate dataset based on configured delay type.
        
        Returns:
            Tuple of (input_sequences, output_sequences, true_delays)
        """
        if self.config.delay_type == 'linear':
            return self.generate_linear_delays()
        elif self.config.delay_type == 'nonlinear':
            return self.generate_nonlinear_delays()
        elif self.config.delay_type == 'seasonal':
            return self.generate_seasonal_delays()
        elif self.config.delay_type == 'chaotic':
            return self.generate_chaotic_delays()
        else:
            raise ValueError(f"Unknown delay type: {self.config.delay_type}")
    
    def create_train_test_split(self, input_sequences: np.ndarray, 
                               output_sequences: np.ndarray, 
                               true_delays: np.ndarray,
                               train_ratio: float = 0.8) -> Dict[str, np.ndarray]:
        """
        Create train/test split of the dataset.
        
        Args:
            input_sequences: Input sequences
            output_sequences: Output sequences
            true_delays: True delay values
            train_ratio: Ratio of training data
            
        Returns:
            Dictionary with train/test splits
        """
        print("🔄 Creating train/test split...")
        
        n_train = int(self.config.num_samples * train_ratio)
        
        # Random shuffle
        indices = np.random.permutation(self.config.num_samples)
        
        train_indices = indices[:n_train]
        test_indices = indices[n_train:]
        
        split_data = {
            'train_input': input_sequences[train_indices],
            'train_output': output_sequences[train_indices],
            'train_delays': true_delays[train_indices] if len(true_delays.shape) == 1 else true_delays[train_indices],
            'test_input': input_sequences[test_indices],
            'test_output': output_sequences[test_indices],
            'test_delays': true_delays[test_indices] if len(true_delays.shape) == 1 else true_delays[test_indices]
        }
        
        print(f"✅ Train set: {len(train_indices)} samples")
        print(f"✅ Test set: {len(test_indices)} samples")
        
        return split_data
    
    def save_dataset(self, split_data: Dict[str, np.ndarray], filename: str):
        """
        Save the dataset to files.
        
        Args:
            split_data: Dictionary with train/test splits
            filename: Base filename for saving
        """
        print(f"💾 Saving dataset to {filename}...")
        
        # Save as numpy arrays
        np.savez(f'results/synthetic_datasets/{filename}.npz', **split_data)
        
        # Save metadata
        metadata = {
            'delay_type': self.config.delay_type,
            'num_samples': self.config.num_samples,
            'sequence_length': self.config.sequence_length,
            'num_features': self.config.num_features,
            'noise_level': self.config.noise_level,
            'seed': self.config.seed
        }
        
        metadata_df = pd.DataFrame([metadata])
        metadata_df.to_csv(f'results/synthetic_datasets/{filename}_metadata.csv', index=False)
        
        print(f"✅ Dataset saved successfully")
    
    def visualize_dataset(self, input_sequences: np.ndarray, 
                         output_sequences: np.ndarray, 
                         true_delays: np.ndarray,
                         num_examples: int = 5):
        """
        Visualize the generated dataset.
        
        Args:
            input_sequences: Input sequences
            output_sequences: Output sequences
            true_delays: True delay values
            num_examples: Number of examples to visualize
        """
        print("🎨 Creating dataset visualizations...")
        
        fig, axes = plt.subplots(num_examples, 3, figsize=(15, 3*num_examples))
        if num_examples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(min(num_examples, len(input_sequences))):
            # Input sequence
            axes[i, 0].plot(input_sequences[i, :, 0], 'b-', alpha=0.7)
            axes[i, 0].set_title(f'Input Sequence {i+1}')
            axes[i, 0].set_ylabel('Value')
            axes[i, 0].grid(True, alpha=0.3)
            
            # Output sequence
            axes[i, 1].plot(output_sequences[i, :], 'r-', alpha=0.7)
            axes[i, 1].set_title(f'Output Sequence {i+1}')
            axes[i, 1].set_ylabel('Value')
            axes[i, 1].grid(True, alpha=0.3)
            
            # Delay pattern
            if len(true_delays.shape) == 1:
                # Constant delay
                axes[i, 2].axhline(y=true_delays[i], color='g', linestyle='--', alpha=0.7)
                axes[i, 2].set_title(f'Delay: {true_delays[i]:.3f}')
            else:
                # Variable delay
                axes[i, 2].plot(true_delays[i, :], 'g-', alpha=0.7)
                axes[i, 2].set_title(f'Variable Delay Pattern {i+1}')
            
            axes[i, 2].set_ylabel('Delay Value')
            axes[i, 2].grid(True, alpha=0.3)
        
        # Add x-labels to bottom row
        for j in range(3):
            axes[-1, j].set_xlabel('Time Step')
        
        plt.tight_layout()
        plt.savefig(f'results/synthetic_datasets/{self.config.delay_type}_dataset_visualization.png', 
                   dpi=300, bbox_inches='tight')
        print(f"✅ Visualization saved as {self.config.delay_type}_dataset_visualization.png")
        plt.show()

def main():
    """Main function to generate synthetic datasets."""
    print("🔬 Synthetic Data Generator for PhiDelayNet Experiments")
    print("=" * 60)
    
    # Create results directory
    os.makedirs('results/synthetic_datasets', exist_ok=True)
    
    # Generate datasets for different delay types
    delay_types = ['linear', 'nonlinear', 'seasonal', 'chaotic']
    
    for delay_type in delay_types:
        print(f"\n🌊 Generating {delay_type} delay dataset...")
        
        # Configure generator
        config = DatasetConfig(
            num_samples=5000,
            sequence_length=50,
            num_features=1,
            noise_level=0.05,
            delay_type=delay_type,
            seed=42
        )
        
        # Generate data
        generator = SyntheticDataGenerator(config)
        input_sequences, output_sequences, true_delays = generator.generate_dataset()
        
        # Create train/test split
        split_data = generator.create_train_test_split(input_sequences, output_sequences, true_delays)
        
        # Save dataset
        generator.save_dataset(split_data, f'{delay_type}_delays')
        
        # Visualize dataset
        generator.visualize_dataset(input_sequences, output_sequences, true_delays, num_examples=3)
        
        print(f"✅ {delay_type} delay dataset completed")
    
    print(f"\n🎉 All synthetic datasets generated successfully!")
    print(f"📁 Results saved in: results/synthetic_datasets/")

if __name__ == "__main__":
    main()
