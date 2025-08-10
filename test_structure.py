#!/usr/bin/env python3
"""
Test Script for PhiDelayNet Project Structure

This script verifies that all the new organized structure is working correctly.
"""

import sys
import os

def test_imports():
    """Test that all modules can be imported correctly."""
    print("🧪 Testing imports...")
    
    try:
        # Test model imports
        from models import PhiDelayNet, BaselineLSTM, DynamicDelayModule
        print("✅ Models imported successfully")
        
        # Test utility imports
        from utils import load_water_data, prepare_training_data, plot_comparison
        print("✅ Utilities imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_model_creation():
    """Test that models can be created and have the right structure."""
    print("\n🏗️ Testing model creation...")
    
    try:
        from models import PhiDelayNet, BaselineLSTM
        
        # Create models
        pdn = PhiDelayNet(input_size=1, hidden_size=32)
        lstm = BaselineLSTM(input_size=1, hidden_size=32)
        
        print(f"✅ PhiDelayNet created: {pdn}")
        print(f"✅ BaselineLSTM created: {lstm}")
        
        # Check model parameters
        pdn_params = sum(p.numel() for p in pdn.parameters())
        lstm_params = sum(p.numel() for p in lstm.parameters())
        
        print(f"📊 PhiDelayNet parameters: {pdn_params:,}")
        print(f"📊 BaselineLSTM parameters: {lstm_params:,}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation error: {e}")
        return False

def test_directory_structure():
    """Test that the directory structure is correct."""
    print("\n📁 Testing directory structure...")
    
    expected_dirs = [
        'real_world_water_analysis',
        'synthetic_data_experiments', 
        'models',
        'utils',
        'data',
        'results',
        'docs',
        'notebooks'
    ]
    
    for dir_name in expected_dirs:
        if os.path.exists(dir_name):
            print(f"✅ {dir_name}/ exists")
        else:
            print(f"❌ {dir_name}/ missing")
            return False
    
    return True

def test_file_availability():
    """Test that key files are available."""
    print("\n📄 Testing file availability...")
    
    expected_files = [
        'real_world_water_analysis/water_data_preprocessor.py',
        'real_world_water_analysis/water_models_training.py',
        'real_world_water_analysis/water_delay_analysis.py',
        'synthetic_data_experiments/synthetic_sine_generator.py',
        'synthetic_data_experiments/baseline_lstm_model.py',
        'synthetic_data_experiments/phidelaynet_model.py',
        'models/__init__.py',
        'models/dynamic_delay_module.py',
        'models/phidelaynet.py',
        'models/baseline_lstm.py',
        'utils/__init__.py',
        'utils/data_loader.py',
        'utils/preprocessing.py',
        'utils/visualization.py',
        'utils/metrics.py',
        'README.md',
        'requirements.txt'
    ]
    
    for file_path in expected_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path} exists")
        else:
            print(f"❌ {file_path} missing")
            return False
    
    return True

def main():
    """Run all tests."""
    print("🚀 PhiDelayNet Project Structure Test")
    print("=" * 50)
    
    tests = [
        test_directory_structure,
        test_file_availability,
        test_imports,
        test_model_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The project structure is ready.")
        return 0
    else:
        print("⚠️ Some tests failed. Please check the structure.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
