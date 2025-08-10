#!/usr/bin/env python3
"""
Test Setup for Synthetic Data Experiments

This script verifies the environment and dependencies before running
the synthetic data experiments.

Author: PhiDelayNet Team
Date: 2024
"""

import os
import sys
import importlib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported."""
    print("🔍 Testing module imports...")
    
    required_modules = [
        'numpy',
        'pandas', 
        'torch',
        'matplotlib',
        'seaborn',
        'scipy',
        'sklearn',
        'tqdm'
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"   ✅ {module}")
        except ImportError as e:
            print(f"   ❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n🔴 Failed to import: {', '.join(failed_imports)}")
        return False
    
    print("✅ All required modules imported successfully")
    return True

def test_pytorch():
    """Test PyTorch installation and CUDA availability."""
    print("\n🔥 Testing PyTorch...")
    
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Test basic tensor operations
    try:
        x = torch.randn(10, 10)
        y = torch.randn(10, 10)
        z = torch.mm(x, y)
        print("   ✅ Basic tensor operations work")
    except Exception as e:
        print(f"   ❌ Tensor operations failed: {e}")
        return False
    
    return True

def test_models():
    """Test if required model modules can be imported."""
    print("\n🤖 Testing model modules...")
    
    # Add parent directory to path
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(parent_dir)
    
    try:
        from models.phidelaynet import PhiDelayNet
        print("   ✅ PhiDelayNet imported")
        
        from models.baseline_lstm import BaselineLSTM
        print("   ✅ BaselineLSTM imported")
        
        from models.dynamic_delay_module import DynamicDelayModule
        print("   ✅ DynamicDelayModule imported")
        
    except ImportError as e:
        print(f"   ❌ Model import failed: {e}")
        return False
    
    return True

def test_utils():
    """Test if utility modules can be imported."""
    print("\n🛠️ Testing utility modules...")
    
    # Add parent directory to path
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(parent_dir)
    
    try:
        from utils.metrics import calculate_metrics
        print("   ✅ Metrics module imported")
        
        from utils.preprocessing import normalize_data
        print("   ✅ Preprocessing module imported")
        
        from utils.visualization import create_time_series_plot
        print("   ✅ Visualization module imported")
        
        from utils.data_loader import load_data
        print("   ✅ Data loader module imported")
        
    except ImportError as e:
        print(f"   ❌ Utility import failed: {e}")
        return False
    
    return True

def test_synthetic_modules():
    """Test if synthetic data experiment modules can be imported."""
    print("\n🔬 Testing synthetic data modules...")
    
    try:
        from synthetic_data_experiments.data_generator import SyntheticDataGenerator, DatasetConfig
        print("   ✅ Data generator imported")
        
        from synthetic_data_experiments.model_comparison import ModelComparison
        print("   ✅ Model comparison imported")
        
    except ImportError as e:
        print(f"   ❌ Synthetic module import failed: {e}")
        return False
    
    return True

def test_data_generation():
    """Test synthetic data generation."""
    print("\n🌊 Testing data generation...")
    
    try:
        # Add parent directory to path
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.append(parent_dir)
        
        from synthetic_data_experiments.data_generator import SyntheticDataGenerator, DatasetConfig
        
        # Test configuration
        config = DatasetConfig(
            num_samples=100,
            sequence_length=20,
            num_features=1,
            noise_level=0.05,
            delay_type='linear',
            seed=42
        )
        print("   ✅ Configuration created")
        
        # Test generator initialization
        generator = SyntheticDataGenerator(config)
        print("   ✅ Generator initialized")
        
        # Test data generation
        input_sequences, output_sequences, true_delays = generator.generate_dataset()
        print(f"   ✅ Data generated: {input_sequences.shape}, {output_sequences.shape}, {true_delays.shape}")
        
        # Test train/test split
        split_data = generator.create_train_test_split(input_sequences, output_sequences, true_delays)
        print("   ✅ Train/test split created")
        
    except Exception as e:
        print(f"   ❌ Data generation failed: {e}")
        return False
    
    return True

def test_model_comparison():
    """Test model comparison setup."""
    print("\n🔬 Testing model comparison...")
    
    try:
        # Add parent directory to path
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.append(parent_dir)
        
        from synthetic_data_experiments.model_comparison import ModelComparison
        
        # Test comparison initialization
        comparison = ModelComparison()
        print("   ✅ Comparison initialized")
        
        # Test model setup
        comparison.setup_models(input_size=1, sequence_length=20)
        print("   ✅ Models setup completed")
        
    except Exception as e:
        print(f"   ❌ Model comparison failed: {e}")
        return False
    
    return True

def test_directories():
    """Test if required directories exist and can be created."""
    print("\n📁 Testing directories...")
    
    # Add parent directory to path
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = Path(parent_dir) / 'results'
    
    required_dirs = [
        results_dir / 'synthetic_datasets',
        results_dir / 'performance_metrics',
        results_dir / 'trained_models',
        results_dir / 'synthetic_analysis'
    ]
    
    for dir_path in required_dirs:
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"   ✅ {dir_path.name}")
        except Exception as e:
            print(f"   ❌ {dir_path.name}: {e}")
            return False
    
    return True

def test_visualization():
    """Test if matplotlib and seaborn work correctly."""
    print("\n🎨 Testing visualization...")
    
    try:
        # Create a simple plot
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        ax.plot(x, y)
        ax.set_title('Test Plot')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        
        # Save the plot
        test_plot_path = 'test_plot.png'
        plt.savefig(test_plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        # Check if file was created
        if os.path.exists(test_plot_path):
            os.remove(test_plot_path)
            print("   ✅ Plot creation and saving works")
        else:
            print("   ❌ Plot file not created")
            return False
            
    except Exception as e:
        print(f"   ❌ Visualization failed: {e}")
        return False
    
    return True

def run_all_tests():
    """Run all tests."""
    print("🚀 Synthetic Data Experiments - Environment Test")
    print("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("PyTorch", test_pytorch),
        ("Model Modules", test_models),
        ("Utility Modules", test_utils),
        ("Synthetic Modules", test_synthetic_modules),
        ("Data Generation", test_data_generation),
        ("Model Comparison", test_model_comparison),
        ("Directories", test_directories),
        ("Visualization", test_visualization)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print(f"{'='*50}")
        
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"   ❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Environment is ready for experiments.")
        return True
    else:
        print("🔴 Some tests failed. Please fix the issues before running experiments.")
        return False

def main():
    """Main function."""
    success = run_all_tests()
    
    if success:
        print("\n🚀 Ready to run synthetic data experiments!")
        print("   Run: python synthetic_data_analysis.py")
    else:
        print("\n🔴 Environment setup incomplete. Please fix the issues above.")
    
    return success

if __name__ == "__main__":
    main()
