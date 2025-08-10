#!/usr/bin/env python3
"""
Test Setup Script for Real-World Water Analysis

This script tests that all required modules and data files are accessible.
"""

import os
import sys
import pandas as pd
import numpy as np

def test_imports():
    """Test that all required modules can be imported."""
    print("🔍 Testing module imports...")
    
    try:
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"🔴 PyTorch import failed: {e}")
        return False
    
    try:
        import sklearn
        print(f"✅ Scikit-learn: {sklearn.__version__}")
    except ImportError as e:
        print(f"🔴 Scikit-learn import failed: {e}")
        return False
    
    try:
        import matplotlib
        print(f"✅ Matplotlib: {matplotlib.__version__}")
    except ImportError as e:
        print(f"🔴 Matplotlib import failed: {e}")
        return False
    
    try:
        import seaborn
        print(f"✅ Seaborn: {seaborn.__version__}")
    except ImportError as e:
        print(f"🔴 Seaborn import failed: {e}")
        return False
    
    try:
        import scipy
        print(f"✅ SciPy: {scipy.__version__}")
    except ImportError as e:
        print(f"🔴 SciPy import failed: {e}")
        return False
    
    return True

def test_data_files():
    """Test that data files are accessible and readable."""
    print("\n🔍 Testing data files...")
    
    # Test discharge data
    try:
        discharge_df = pd.read_csv('river_discharge_data.txt', comment='#', sep='\t', header=0, skiprows=[1, 26], low_memory=False)
        print(f"✅ Discharge data: {len(discharge_df)} records")
        print(f"   Columns: {discharge_df.columns.tolist()}")
    except Exception as e:
        print(f"🔴 Discharge data read failed: {e}")
        return False
    
    # Test precipitation data
    try:
        weather_df = pd.read_csv('precipitation_data.csv')
        print(f"✅ Precipitation data: {len(weather_df)} records")
        print(f"   Columns: {weather_df.columns.tolist()}")
    except Exception as e:
        print(f"🔴 Precipitation data read failed: {e}")
        return False
    
    return True

def test_shared_modules():
    """Test that shared modules can be imported."""
    print("\n🔍 Testing shared module imports...")
    
    # Add parent directory to path
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(parent_dir)
    
    try:
        from models.phidelaynet import PhiDelayNet
        print("✅ PhiDelayNet model imported successfully")
    except ImportError as e:
        print(f"🔴 PhiDelayNet import failed: {e}")
        print("   This is expected if the models directory doesn't exist yet")
    
    try:
        from models.baseline_lstm import BaselineLSTM
        print("✅ BaselineLSTM model imported successfully")
    except ImportError as e:
        print(f"🔴 BaselineLSTM import failed: {e}")
        print("   This is expected if the models directory doesn't exist yet")
    
    try:
        from utils.metrics import calculate_metrics
        print("✅ Metrics utility imported successfully")
    except ImportError as e:
        print(f"🔴 Metrics utility import failed: {e}")
        print("   This is expected if the utils directory doesn't exist yet")
    
    try:
        from utils.visualization import plot_comparison
        print("✅ Visualization utility imported successfully")
    except ImportError as e:
        print(f"🔴 Visualization utility import failed: {e}")
        print("   This is expected if the utils directory doesn't exist yet")
    
    return True

def test_data_processing():
    """Test basic data processing functionality."""
    print("\n🔍 Testing data processing...")
    
    try:
        # Load discharge data
        discharge_df = pd.read_csv('river_discharge_data.txt', comment='#', sep='\t', header=0, skiprows=[1, 26], low_memory=False)
        discharge_df = discharge_df.iloc[1:].reset_index(drop=True)
        discharge_df = discharge_df.rename(columns={'datetime': 'date', '10977_00060_00003': 'discharge'})
        discharge_df = discharge_df[['date', 'discharge']]
        discharge_df['date'] = pd.to_datetime(discharge_df['date'])
        discharge_df['discharge'] = pd.to_numeric(discharge_df['discharge'], errors='coerce')
        
        # Load precipitation data
        weather_df = pd.read_csv('precipitation_data.csv')
        weather_df = weather_df.rename(columns={'DATE': 'date', 'PRCP': 'precipitation'})
        weather_df = weather_df[['date', 'precipitation']]
        weather_df['date'] = pd.to_datetime(weather_df['date'])
        
        # Merge data
        final_df = pd.merge(discharge_df, weather_df, on='date', how='outer')
        final_df = final_df.sort_values(by='date').set_index('date')
        final_df['precipitation'] = final_df['precipitation'].fillna(0)
        final_df['discharge'] = final_df['discharge'].fillna(method='ffill')
        final_df = final_df.dropna()
        
        print(f"✅ Data processing successful: {len(final_df)} final records")
        print(f"   Date range: {final_df.index.min()} to {final_df.index.max()}")
        print(f"   Discharge range: {final_df['discharge'].min():.2f} to {final_df['discharge'].max():.2f} cfs")
        print(f"   Precipitation range: {final_df['precipitation'].min():.2f} to {final_df['precipitation'].max():.2f} inches")
        
        return True
        
    except Exception as e:
        print(f"🔴 Data processing failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Real-World Water Analysis Setup")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n🔴 Import tests failed. Please install required packages.")
        return False
    
    # Test data files
    if not test_data_files():
        print("\n🔴 Data file tests failed. Please check data files.")
        return False
    
    # Test shared modules (optional)
    test_shared_modules()
    
    # Test data processing
    if not test_data_processing():
        print("\n🔴 Data processing tests failed.")
        return False
    
    print("\n🎉 All tests passed! Setup is ready.")
    print("\n📋 Next steps:")
    print("   1. Run: python3 water_data_preprocessor.py")
    print("   2. Run: python3 water_models_training.py")
    print("   3. Run: python3 water_delay_analysis.py")
    
    return True

if __name__ == "__main__":
    main()
