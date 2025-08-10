#!/usr/bin/env python3
"""
Quick Start Script for Synthetic Data Experiments

This script provides an easy way to run synthetic data experiments
with different options and configurations.

Author: PhiDelayNet Team
Date: 2024
"""

import os
import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_environment_test():
    """Run environment test to verify setup."""
    print("🔍 Testing environment...")
    try:
        from test_setup import main as test_main
        return test_main()
    except ImportError as e:
        print(f"❌ Could not import test setup: {e}")
        return False

def run_data_generation():
    """Run synthetic data generation."""
    print("🌊 Generating synthetic datasets...")
    try:
        from data_generator import main as generator_main
        generator_main()
        return True
    except Exception as e:
        print(f"❌ Data generation failed: {e}")
        return False

def run_model_comparison():
    """Run model comparison experiments."""
    print("🔬 Running model comparisons...")
    try:
        from model_comparison import main as comparison_main
        comparison_main()
        return True
    except Exception as e:
        print(f"❌ Model comparison failed: {e}")
        return False

def run_complete_analysis():
    """Run complete analysis pipeline."""
    print("🚀 Running complete analysis...")
    try:
        from synthetic_data_analysis import SyntheticDataAnalyzer
        analyzer = SyntheticDataAnalyzer()
        analyzer.run_complete_analysis()
        return True
    except Exception as e:
        print(f"❌ Complete analysis failed: {e}")
        return False

def check_results():
    """Check what results are available."""
    print("📊 Checking available results...")
    
    results_dir = Path('../results')
    if not results_dir.exists():
        print("❌ No results directory found")
        return
    
    # Check synthetic datasets
    synthetic_dir = results_dir / 'synthetic_datasets'
    if synthetic_dir.exists():
        datasets = list(synthetic_dir.glob('*.npz'))
        print(f"📁 Synthetic datasets: {len(datasets)} found")
        for dataset in datasets:
            print(f"   - {dataset.name}")
    else:
        print("📁 Synthetic datasets: None found")
    
    # Check performance metrics
    metrics_dir = results_dir / 'performance_metrics'
    if metrics_dir.exists():
        metrics = list(metrics_dir.glob('*.csv'))
        print(f"📊 Performance metrics: {len(metrics)} found")
        for metric in metrics:
            print(f"   - {metric.name}")
    else:
        print("📊 Performance metrics: None found")
    
    # Check analysis results
    analysis_dir = results_dir / 'synthetic_analysis'
    if analysis_dir.exists():
        analysis_files = list(analysis_dir.glob('*'))
        print(f"🎨 Analysis results: {len(analysis_files)} found")
        for file in analysis_files:
            print(f"   - {file.name}")
    else:
        print("🎨 Analysis results: None found")

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description='Quick Start for Synthetic Data Experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quick_start.py --test                    # Test environment only
  python quick_start.py --data                   # Generate data only
  python quick_start.py --compare                # Run comparisons only
  python quick_start.py --complete               # Run complete analysis
  python quick_start.py --check                  # Check available results
  python quick_start.py --all                    # Run everything
        """
    )
    
    parser.add_argument('--test', action='store_true',
                       help='Test environment setup')
    parser.add_argument('--data', action='store_true',
                       help='Generate synthetic datasets')
    parser.add_argument('--compare', action='store_true',
                       help='Run model comparisons')
    parser.add_argument('--complete', action='store_true',
                       help='Run complete analysis pipeline')
    parser.add_argument('--check', action='store_true',
                       help='Check available results')
    parser.add_argument('--all', action='store_true',
                       help='Run complete pipeline (test + data + compare + complete)')
    
    args = parser.parse_args()
    
    # If no arguments, show help
    if not any(vars(args).values()):
        parser.print_help()
        return
    
    print("🚀 PhiDelayNet Synthetic Data Experiments - Quick Start")
    print("=" * 60)
    
    success = True
    
    # Run requested operations
    if args.test or args.all:
        print("\n" + "="*60)
        print("🔍 STEP 1: Environment Testing")
        print("="*60)
        if not run_environment_test():
            print("❌ Environment test failed. Please fix issues before continuing.")
            success = False
            if args.test:  # If only testing, stop here
                return
        else:
            print("✅ Environment test passed!")
    
    if args.data or args.all:
        if success:  # Only continue if previous steps succeeded
            print("\n" + "="*60)
            print("🌊 STEP 2: Data Generation")
            print("="*60)
            if not run_data_generation():
                print("❌ Data generation failed.")
                success = False
            else:
                print("✅ Data generation completed!")
    
    if args.compare or args.all:
        if success:  # Only continue if previous steps succeeded
            print("\n" + "="*60)
            print("🔬 STEP 3: Model Comparison")
            print("="*60)
            if not run_model_comparison():
                print("❌ Model comparison failed.")
                success = False
            else:
                print("✅ Model comparison completed!")
    
    if args.complete or args.all:
        if success:  # Only continue if previous steps succeeded
            print("\n" + "="*60)
            print("📊 STEP 4: Complete Analysis")
            print("="*60)
            if not run_complete_analysis():
                print("❌ Complete analysis failed.")
                success = False
            else:
                print("✅ Complete analysis completed!")
    
    if args.check:
        print("\n" + "="*60)
        print("📊 RESULTS CHECK")
        print("="*60)
        check_results()
    
    # Final summary
    print("\n" + "="*60)
    print("📋 FINAL SUMMARY")
    print("="*60)
    
    if success:
        print("🎉 All requested operations completed successfully!")
        print("\n📁 Results are available in the results/ directory")
        print("📊 Check results/synthetic_analysis/ for comprehensive analysis")
        print("📝 Read COMPLETE_ANALYSIS_REPORT.md for detailed findings")
    else:
        print("🔴 Some operations failed. Please check the error messages above.")
        print("\n💡 Troubleshooting tips:")
        print("   - Run 'python test_setup.py' to diagnose issues")
        print("   - Check that all dependencies are installed")
        print("   - Verify that the parent directory structure is correct")
    
    print("\n🚀 Ready for the next experiment!")

if __name__ == "__main__":
    main()
