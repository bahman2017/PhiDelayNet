"""
Data Loading Utilities for PhiDelayNet

This module provides standardized functions for loading different types of data
used in the project, including water data and synthetic data.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def load_data(file_path, **kwargs):
    """
    Generic data loading function that automatically detects file type and loads accordingly.
    
    Args:
        file_path (str): Path to the data file
        **kwargs: Additional arguments passed to pandas read functions
        
    Returns:
        pd.DataFrame: Loaded data
    """
    try:
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.csv':
            return pd.read_csv(file_path, **kwargs)
        elif file_path.suffix.lower() in ['.xlsx', '.xls']:
            return pd.read_excel(file_path, **kwargs)
        elif file_path.suffix.lower() == '.json':
            return pd.read_json(file_path, **kwargs)
        elif file_path.suffix.lower() == '.parquet':
            return pd.read_parquet(file_path, **kwargs)
        else:
            # Try to read as CSV by default
            return pd.read_csv(file_path, **kwargs)
            
    except Exception as e:
        print(f"🔴 Error loading data from {file_path}: {e}")
        raise


def load_water_data(discharge_path, precipitation_path):
    """
    Load and merge water data (river discharge and precipitation).
    
    Args:
        discharge_path (str): Path to discharge data file
        precipitation_path (str): Path to precipitation data file
        
    Returns:
        pd.DataFrame: Merged and cleaned water data
    """
    try:
        # Load discharge data
        discharge_df = pd.read_csv(
            discharge_path, 
            comment='#', 
            sep='\t', 
            header=0, 
            skiprows=[1, 26], 
            low_memory=False
        )
        discharge_df = discharge_df.iloc[1:].reset_index(drop=True)
        discharge_df = discharge_df.rename(columns={
            'datetime': 'date', 
            '10977_00060_00003': 'discharge'
        })
        discharge_df = discharge_df[['date', 'discharge']]
        discharge_df['date'] = pd.to_datetime(discharge_df['date'])
        discharge_df['discharge'] = pd.to_numeric(discharge_df['discharge'], errors='coerce')
        
        # Load precipitation data
        weather_df = pd.read_csv(precipitation_path)
        weather_df = weather_df.rename(columns={'DATE': 'date', 'PRCP': 'precipitation'})
        weather_df = weather_df[['date', 'precipitation']]
        weather_df['date'] = pd.to_datetime(weather_df['date'])
        
        # Merge and clean
        final_df = pd.merge(
            discharge_df, 
            weather_df, 
            on='date', 
            how='outer'
        ).sort_values(by='date').set_index('date')
        
        final_df['precipitation'] = final_df['precipitation'].fillna(0)
        final_df['discharge'] = final_df['discharge'].ffill()
        final_df = final_df.dropna()
        
        print("✅ Water data loaded and merged successfully.")
        return final_df
        
    except FileNotFoundError as e:
        print(f"🔴 Error: Could not find data file: {e}")
        raise
    except Exception as e:
        print(f"🔴 Error loading water data: {e}")
        raise


def load_synthetic_data(num_samples=1000, noise_level=0.1):
    """
    Generate synthetic sinusoidal data for testing and validation.
    
    Args:
        num_samples (int): Number of data points to generate
        noise_level (float): Standard deviation of noise to add
        
    Returns:
        tuple: (input_data, output_data) as numpy arrays
    """
    # Generate time points
    t = np.linspace(0, 10, num_samples)
    
    # Generate input signal (precipitation-like)
    input_signal = np.sin(2 * np.pi * t) + 0.5 * np.sin(4 * np.pi * t)
    
    # Generate output signal with delay (discharge-like)
    delay = 0.3
    output_signal = np.roll(input_signal, int(delay * num_samples / 10))
    
    # Add noise
    input_noise = np.random.normal(0, noise_level, num_samples)
    output_noise = np.random.normal(0, noise_level, num_samples)
    
    input_data = input_signal + input_noise
    output_data = output_signal + output_noise
    
    return input_data, output_data
