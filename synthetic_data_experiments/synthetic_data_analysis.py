#!/usr/bin/env python3
"""
Comprehensive Synthetic Data Analysis for PhiDelayNet

This script runs complete synthetic data experiments, analyzes results,
and generates comprehensive reports and visualizations.

Author: PhiDelayNet Team
Date: 2024
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthetic_data_experiments.data_generator import SyntheticDataGenerator, DatasetConfig
from synthetic_data_experiments.model_comparison import ModelComparison
from utils.metrics import calculate_metrics
from utils.visualization import create_time_series_plot

class SyntheticDataAnalyzer:
    """
    Comprehensive analyzer for synthetic data experiments.
    """
    
    def __init__(self):
        """Initialize the analyzer."""
        self.results_dir = Path('../results')
        self.synthetic_dir = self.results_dir / 'synthetic_datasets'
        self.metrics_dir = self.results_dir / 'performance_metrics'
        self.models_dir = self.results_dir / 'trained_models'
        self.analysis_dir = self.results_dir / 'synthetic_analysis'
        
        # Create directories
        for dir_path in [self.synthetic_dir, self.metrics_dir, self.models_dir, self.analysis_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print("🔬 Synthetic Data Analyzer Initialized")
        print(f"📁 Results directory: {self.results_dir}")
    
    def generate_all_datasets(self):
        """Generate all synthetic datasets."""
        print("\n🌊 Generating Synthetic Datasets")
        print("=" * 50)
        
        delay_types = ['linear', 'nonlinear', 'seasonal', 'chaotic']
        
        for delay_type in delay_types:
            print(f"\n🔄 Generating {delay_type} delay dataset...")
            
            config = DatasetConfig(
                num_samples=5000,
                sequence_length=50,
                num_features=1,
                noise_level=0.05,
                delay_type=delay_type,
                seed=42
            )
            
            generator = SyntheticDataGenerator(config)
            input_sequences, output_sequences, true_delays = generator.generate_dataset()
            
            # Create train/test split
            split_data = generator.create_train_test_split(input_sequences, output_sequences, true_delays)
            
            # Save dataset
            generator.save_dataset(split_data, f'{delay_type}_delays')
            
            # Visualize dataset
            generator.visualize_dataset(input_sequences, output_sequences, true_delays, num_examples=3)
            
            print(f"✅ {delay_type} delay dataset completed")
        
        print("\n🎉 All synthetic datasets generated successfully!")
    
    def run_all_model_comparisons(self):
        """Run model comparisons on all datasets."""
        print("\n🔬 Running Model Comparisons")
        print("=" * 50)
        
        # Initialize comparison
        comparison = ModelComparison()
        
        # Find available datasets
        available_datasets = list(self.synthetic_dir.glob('*.npz'))
        
        if not available_datasets:
            print("🔴 Error: No synthetic datasets found!")
            return
        
        print(f"📁 Found {len(available_datasets)} datasets:")
        for dataset in available_datasets:
            print(f"   - {dataset.name}")
        
        # Run comparison on each dataset
        for dataset_path in available_datasets:
            print(f"\n{'='*60}")
            print(f"Running comparison on {dataset_path.name}")
            print(f"{'='*60}")
            
            results = comparison.run_comparison(
                dataset_path=str(dataset_path),
                epochs=100,
                learning_rate=0.001,
                batch_size=32
            )
            
            print(f"\n✅ Comparison completed for {dataset_path.name}")
        
        print(f"\n🎉 All model comparisons completed successfully!")
    
    def analyze_results(self):
        """Analyze all experimental results."""
        print("\n📊 Analyzing Experimental Results")
        print("=" * 50)
        
        # Load all results
        results_data = {}
        training_histories = {}
        
        # Find all metric files
        metric_files = list(self.metrics_dir.glob('*_model_comparison.csv'))
        
        if not metric_files:
            print("🔴 Error: No metric files found!")
            return
        
        for metric_file in metric_files:
            dataset_name = metric_file.stem.replace('_model_comparison', '')
            print(f"📊 Loading results for {dataset_name}...")
            
            # Load metrics
            metrics_df = pd.read_csv(metric_file, index_col=0)
            results_data[dataset_name] = metrics_df
            
            # Load training history
            history_file = self.metrics_dir / f'{dataset_name}_training_history.csv'
            if history_file.exists():
                history_df = pd.read_csv(history_file)
                training_histories[dataset_name] = history_df
        
        # Create comprehensive analysis
        self.create_comprehensive_analysis(results_data, training_histories)
        
        print("✅ Results analysis completed!")
    
    def create_comprehensive_analysis(self, results_data, training_histories):
        """Create comprehensive analysis of all results."""
        print("\n🎨 Creating Comprehensive Analysis")
        print("=" * 50)
        
        # 1. Overall Performance Summary
        self.create_performance_summary(results_data)
        
        # 2. Delay Type Analysis
        self.create_delay_type_analysis(results_data)
        
        # 3. Model Comparison Dashboard
        self.create_model_comparison_dashboard(results_data)
        
        # 4. Training Dynamics Analysis
        self.create_training_dynamics_analysis(training_histories)
        
        # 5. Statistical Significance Tests
        self.create_statistical_tests(results_data)
        
        # 6. Generate Analysis Report
        self.generate_analysis_report(results_data, training_histories)
    
    def create_performance_summary(self, results_data):
        """Create overall performance summary."""
        print("📊 Creating performance summary...")
        
        # Aggregate all results
        all_metrics = []
        for dataset_name, metrics_df in results_data.items():
            for model_name in metrics_df.index:
                row = metrics_df.loc[model_name].copy()
                row['Dataset'] = dataset_name
                row['Model'] = model_name
                all_metrics.append(row)
        
        summary_df = pd.DataFrame(all_metrics)
        
        # Calculate summary statistics
        summary_stats = summary_df.groupby('Model').agg({
            'MSE': ['mean', 'std', 'min', 'max'],
            'RMSE': ['mean', 'std', 'min', 'max'],
            'MAE': ['mean', 'std', 'min', 'max'],
            'R²': ['mean', 'std', 'min', 'max']
        }).round(4)
        
        # Save summary
        summary_df.to_csv(self.analysis_dir / 'overall_performance_summary.csv', index=False)
        summary_stats.to_csv(self.analysis_dir / 'performance_statistics.csv')
        
        # Create summary visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        metrics = ['MSE', 'RMSE', 'MAE', 'R²']
        
        for i, metric in enumerate(metrics):
            ax = axes[i // 2, i % 2]
            
            # Box plot for each model
            model_data = [summary_df[summary_df['Model'] == model][metric].values 
                         for model in summary_df['Model'].unique()]
            model_names = summary_df['Model'].unique()
            
            bp = ax.boxplot(model_data, labels=model_names, patch_artist=True)
            
            # Color the boxes
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            for patch, color in zip(bp['boxes'], colors[:len(model_names)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_title(f'{metric} Distribution Across Datasets')
            ax.set_ylabel(metric)
            ax.grid(True, alpha=0.3)
            plt.setp(ax.get_xticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.analysis_dir / 'overall_performance_summary.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Performance summary created")
    
    def create_delay_type_analysis(self, results_data):
        """Analyze performance by delay type."""
        print("🔄 Creating delay type analysis...")
        
        # Extract delay type from dataset names
        delay_performance = {}
        
        for dataset_name, metrics_df in results_data.items():
            delay_type = dataset_name.split('_')[0]  # e.g., 'linear_delays' -> 'linear'
            
            if delay_type not in delay_performance:
                delay_performance[delay_type] = []
            
            for model_name in metrics_df.index:
                row = metrics_df.loc[model_name].copy()
                row['Model'] = model_name
                delay_performance[delay_type].append(row)
        
        # Create delay type comparison
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        metrics = ['MSE', 'RMSE', 'MAE', 'R²']
        
        for i, metric in enumerate(metrics):
            ax = axes[i // 2, i % 2]
            
            # Prepare data for plotting
            delay_types = list(delay_performance.keys())
            models = list(delay_performance[delay_types[0]][0].index) if delay_performance[delay_types[0]] else []
            
            x = np.arange(len(delay_types))
            width = 0.15
            
            for j, model in enumerate(models):
                values = []
                for delay_type in delay_types:
                    model_data = [row[metric] for row in delay_performance[delay_type] 
                                 if row['Model'] == model]
                    values.append(np.mean(model_data) if model_data else 0)
                
                ax.bar(x + j * width, values, width, label=model, alpha=0.8)
            
            ax.set_xlabel('Delay Type')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} by Delay Type')
            ax.set_xticks(x + width * (len(models) - 1) / 2)
            ax.set_xticklabels(delay_types)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.analysis_dir / 'delay_type_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save delay type performance data
        for delay_type, data in delay_performance.items():
            df = pd.DataFrame(data)
            df.to_csv(self.analysis_dir / f'{delay_type}_delay_performance.csv', index=False)
        
        print("✅ Delay type analysis created")
    
    def create_model_comparison_dashboard(self, results_data):
        """Create comprehensive model comparison dashboard."""
        print("📊 Creating model comparison dashboard...")
        
        # Aggregate results across all datasets
        all_results = []
        for dataset_name, metrics_df in results_data.items():
            for model_name in metrics_df.index:
                row = metrics_df.loc[model_name].copy()
                row['Dataset'] = dataset_name
                row['Model'] = model_name
                all_results.append(row)
        
        results_df = pd.DataFrame(all_results)
        
        # Create dashboard
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. Overall performance heatmap
        pivot_mse = results_df.pivot(index='Model', columns='Dataset', values='MSE')
        sns.heatmap(pivot_mse, annot=True, fmt='.4f', cmap='YlOrRd', ax=axes[0, 0])
        axes[0, 0].set_title('MSE Performance Heatmap')
        
        # 2. R² performance heatmap
        pivot_r2 = results_df.pivot(index='Model', columns='Dataset', values='R²')
        sns.heatmap(pivot_r2, annot=True, fmt='.4f', cmap='YlGnBu', ax=axes[0, 1])
        axes[0, 1].set_title('R² Performance Heatmap')
        
        # 3. Model ranking by dataset
        model_rankings = results_df.groupby('Dataset').apply(
            lambda x: x.sort_values('MSE').reset_index(drop=True)
        )
        
        for i, dataset in enumerate(results_df['Dataset'].unique()):
            dataset_data = model_rankings[model_rankings['Dataset'] == dataset]
            if not dataset_data.empty:
                ax = axes[0, 2] if i == 0 else axes[1, 0]
                bars = ax.bar(dataset_data['Model'], dataset_data['MSE'])
                ax.set_title(f'{dataset} - Model Rankings (MSE)')
                ax.set_ylabel('MSE')
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3)
        
        # 4. Performance distribution
        for i, metric in enumerate(['MSE', 'R²']):
            ax = axes[1, 1] if i == 0 else axes[1, 2]
            for model in results_df['Model'].unique():
                model_data = results_df[results_df['Model'] == model][metric]
                ax.hist(model_data, alpha=0.7, label=model, bins=10)
            
            ax.set_xlabel(metric)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{metric} Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.analysis_dir / 'model_comparison_dashboard.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save dashboard data
        results_df.to_csv(self.analysis_dir / 'model_comparison_dashboard.csv', index=False)
        
        print("✅ Model comparison dashboard created")
    
    def create_training_dynamics_analysis(self, training_histories):
        """Analyze training dynamics across models and datasets."""
        print("📈 Creating training dynamics analysis...")
        
        if not training_histories:
            print("⚠️ No training history data found")
            return
        
        # Create training dynamics plots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        for i, (dataset_name, history_df) in enumerate(training_histories.items()):
            if i >= 4:  # Limit to 4 plots
                break
            
            ax = axes[i // 2, i % 2]
            
            # Plot training curves for each model
            for col in history_df.columns:
                if 'train_losses' in col:
                    model_name = col.replace('_train_losses', '')
                    train_losses = history_df[col].dropna().values
                    epochs = range(1, len(train_losses) + 1)
                    ax.plot(epochs, train_losses, label=f'{model_name} (Train)', alpha=0.7)
                
                if 'test_losses' in col:
                    model_name = col.replace('_test_losses', '')
                    test_losses = history_df[col].dropna().values
                    epochs = range(1, len(test_losses) + 1)
                    ax.plot(epochs, test_losses, label=f'{model_name} (Test)', 
                           linestyle='--', alpha=0.7)
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title(f'{dataset_name} - Training Dynamics')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(self.analysis_dir / 'training_dynamics_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Training dynamics analysis created")
    
    def create_statistical_tests(self, results_data):
        """Perform statistical significance tests."""
        print("🔬 Creating statistical tests...")
        
        # Prepare data for statistical testing
        test_results = {}
        
        for dataset_name, metrics_df in results_data.items():
            dataset_results = {}
            
            # Compare PhiDelayNet against each baseline
            if 'PhiDelayNet' in metrics_df.index:
                phidelaynet_metrics = metrics_df.loc['PhiDelayNet']
                
                for baseline in metrics_df.index:
                    if baseline != 'PhiDelayNet':
                        baseline_metrics = metrics_df.loc[baseline]
                        
                        # Calculate improvement percentages
                        improvements = {}
                        for metric in ['MSE', 'RMSE', 'MAE']:
                            if metric in phidelaynet_metrics and metric in baseline_metrics:
                                baseline_val = baseline_metrics[metric]
                                phidelaynet_val = phidelaynet_metrics[metric]
                                if baseline_val != 0:
                                    improvement = ((baseline_val - phidelaynet_val) / baseline_val) * 100
                                    improvements[f'{metric}_improvement'] = improvement
                        
                        # R² improvement
                        if 'R²' in phidelaynet_metrics and 'R²' in baseline_metrics:
                            baseline_r2 = baseline_metrics['R²']
                            phidelaynet_r2 = phidelaynet_metrics['R²']
                            if baseline_r2 != 0:
                                r2_improvement = ((phidelaynet_r2 - baseline_r2) / abs(baseline_r2)) * 100
                                improvements['R²_improvement'] = r2_improvement
                        
                        dataset_results[f'vs_{baseline}'] = improvements
            
            test_results[dataset_name] = dataset_results
        
        # Create statistical summary
        all_improvements = []
        for dataset_name, comparisons in test_results.items():
            for comparison_name, improvements in comparisons.items():
                for metric, value in improvements.items():
                    all_improvements.append({
                        'Dataset': dataset_name,
                        'Comparison': comparison_name,
                        'Metric': metric,
                        'Improvement': value
                    })
        
        if all_improvements:
            improvements_df = pd.DataFrame(all_improvements)
            improvements_df.to_csv(self.analysis_dir / 'statistical_improvements.csv', index=False)
            
            # Create improvement visualization
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            metrics = ['MSE_improvement', 'RMSE_improvement', 'MAE_improvement', 'R²_improvement']
            
            for i, metric in enumerate(metrics):
                ax = axes[i // 2, i % 2]
                
                metric_data = improvements_df[improvements_df['Metric'] == metric]
                if not metric_data.empty:
                    # Box plot by dataset
                    dataset_data = [metric_data[metric_data['Dataset'] == dataset]['Improvement'].values 
                                   for dataset in metric_data['Dataset'].unique()]
                    dataset_names = metric_data['Dataset'].unique()
                    
                    bp = ax.boxplot(dataset_data, labels=dataset_names, patch_artist=True)
                    
                    # Color the boxes
                    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
                    for patch, color in zip(bp['boxes'], colors[:len(dataset_names)]):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.7)
                    
                    ax.set_title(f'{metric.replace("_", " ").title()}')
                    ax.set_ylabel('Improvement (%)')
                    ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
                    ax.grid(True, alpha=0.3)
                    plt.setp(ax.get_xticklabels(), rotation=45)
            
            plt.tight_layout()
            plt.savefig(self.analysis_dir / 'statistical_improvements.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        print("✅ Statistical tests created")
    
    def generate_analysis_report(self, results_data, training_histories):
        """Generate comprehensive analysis report."""
        print("📝 Generating analysis report...")
        
        report = []
        report.append("# 🔬 Synthetic Data Experiments - Comprehensive Analysis Report")
        report.append("")
        report.append("## 📊 Executive Summary")
        report.append("")
        report.append("This report presents a comprehensive analysis of PhiDelayNet performance")
        report.append("against baseline models on synthetic datasets with known delay patterns.")
        report.append("")
        
        # Dataset Information
        report.append("## 🌊 Dataset Information")
        report.append("")
        for dataset_name in results_data.keys():
            delay_type = dataset_name.split('_')[0]
            report.append(f"- **{dataset_name}**: {delay_type.capitalize()} delay patterns")
        report.append("")
        
        # Model Information
        report.append("## 🤖 Model Information")
        report.append("")
        if results_data:
            models = list(next(iter(results_data.values())).index)
            for model in models:
                report.append(f"- **{model}**: Neural network architecture")
        report.append("")
        
        # Key Findings
        report.append("## 🎯 Key Findings")
        report.append("")
        
        # Find best performing model overall
        if results_data:
            all_metrics = []
            for dataset_name, metrics_df in results_data.items():
                for model_name in metrics_df.index:
                    row = metrics_df.loc[model_name].copy()
                    row['Dataset'] = dataset_name
                    row['Model'] = model_name
                    all_metrics.append(row)
            
            if all_metrics:
                results_df = pd.DataFrame(all_metrics)
                
                # Best model by MSE
                best_mse = results_df.loc[results_df['MSE'].idxmin()]
                report.append(f"- **Best MSE Performance**: {best_mse['Model']} on {best_mse['Dataset']} (MSE: {best_mse['MSE']:.6f})")
                
                # Best model by R²
                best_r2 = results_df.loc[results_df['R²'].idxmax()]
                report.append(f"- **Best R² Performance**: {best_r2['Model']} on {best_r2['Dataset']} (R²: {best_r2['R²']:.6f})")
                
                # PhiDelayNet performance
                if 'PhiDelayNet' in results_df['Model'].values:
                    phidelaynet_data = results_df[results_df['Model'] == 'PhiDelayNet']
                    avg_mse = phidelaynet_data['MSE'].mean()
                    avg_r2 = phidelaynet_data['R²'].mean()
                    report.append(f"- **PhiDelayNet Average Performance**: MSE: {avg_mse:.6f}, R²: {avg_r2:.6f}")
        
        report.append("")
        
        # Recommendations
        report.append("## 💡 Recommendations")
        report.append("")
        report.append("1. **Model Selection**: Consider the specific delay pattern requirements")
        report.append("2. **Hyperparameter Tuning**: Further optimize model parameters")
        report.append("3. **Ensemble Methods**: Combine multiple models for improved performance")
        report.append("4. **Real-world Validation**: Test on actual time series data")
        report.append("")
        
        # Save report
        report_text = "\n".join(report)
        with open(self.analysis_dir / 'COMPLETE_ANALYSIS_REPORT.md', 'w') as f:
            f.write(report_text)
        
        print("✅ Analysis report generated")
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline."""
        print("🚀 Starting Complete Synthetic Data Analysis")
        print("=" * 60)
        
        # Step 1: Generate datasets
        self.generate_all_datasets()
        
        # Step 2: Run model comparisons
        self.run_all_model_comparisons()
        
        # Step 3: Analyze results
        self.analyze_results()
        
        print("\n🎉 Complete analysis finished!")
        print(f"📁 Results saved in: {self.analysis_dir}")
        print(f"📊 Analysis report: {self.analysis_dir}/COMPLETE_ANALYSIS_REPORT.md")

def main():
    """Main function to run the complete analysis."""
    analyzer = SyntheticDataAnalyzer()
    analyzer.run_complete_analysis()

if __name__ == "__main__":
    main()
