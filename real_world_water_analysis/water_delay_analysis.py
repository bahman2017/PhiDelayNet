#!/usr/bin/env python3
"""
Water Delay Analysis for PhiDelayNet Project

This script analyzes the learned delays from PhiDelayNet model on water data,
focusing on seasonal patterns and hydrological insights.

Author: PhiDelayNet Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import torch
import os
import sys
from scipy import stats
import seaborn as sns

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.phidelaynet import PhiDelayNet


class WaterDelayAnalyzer:
    """
    Analyzer class for water data delays.
    """
    
    def __init__(self, data_path, model_path, sequence_length=30):
        """
        Initialize the analyzer.
        
        Args:
            data_path (str): Path to processed water data
            model_path (str): Path to trained PhiDelayNet model
            sequence_length (int): Length of input sequences
        """
        self.data_path = data_path
        self.model_path = model_path
        self.sequence_length = sequence_length
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        # Analysis results
        self.delays = None
        self.analysis_df = None
        
    def load_data_and_model(self):
        """
        Load processed data and trained model.
        
        Returns:
            bool: True if successful, False otherwise
        """
        print("🔄 Loading data and model...")
        
        # Load processed data
        if not os.path.exists(self.data_path):
            print(f"🔴 Error: Data file '{self.data_path}' not found")
            print("   Please run 'water_data_preprocessor.py' first")
            return False
        
        self.data = pd.read_csv(self.data_path, index_col=0, parse_dates=True)
        print(f"✅ Data loaded: {len(self.data)} records")
        
        # Load trained model
        if not os.path.exists(self.model_path):
            print(f"🔴 Error: Model file '{self.model_path}' not found")
            print("   Please run 'water_models_training.py' first")
            return False
        
        # Initialize model
        self.model = PhiDelayNet(input_size=1, hidden_size=64, num_layers=2, dropout=0.3)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ Model loaded from {self.model_path}")
        
        return True
    
    def prepare_sequences(self):
        """
        Prepare input sequences for delay analysis.
        
        Returns:
            bool: True if successful, False otherwise
        """
        print("🔄 Preparing sequences for delay analysis...")
        
        try:
            # Prepare input data (precipitation)
            input_data = self.data['precipitation'].values.reshape(-1, 1)
            
            # Normalize input data (using the same scaler approach as training)
            from sklearn.preprocessing import MinMaxScaler
            input_scaler = MinMaxScaler()
            input_scaled = input_scaler.fit_transform(input_data)
            
            # Create sequences
            sequences = []
            for i in range(len(input_scaled) - self.sequence_length):
                seq = input_scaled[i:(i + self.sequence_length)]
                sequences.append(seq)
            
            self.sequences = torch.FloatTensor(sequences).to(self.device)
            print(f"✅ Sequences prepared: {len(self.sequences)} samples")
            
            return True
            
        except Exception as e:
            print(f"🔴 Error preparing sequences: {e}")
            return False
    
    def extract_delays(self):
        """
        Extract learned delays from the trained model.
        
        Returns:
            bool: True if successful, False otherwise
        """
        print("🔄 Extracting learned delays...")
        
        try:
            delays_list = []
            
            with torch.no_grad():
                for i in range(0, len(self.sequences), 64):  # Process in batches
                    batch = self.sequences[i:i+64]
                    _, batch_delays = self.model(batch)
                    delays_list.extend(batch_delays.cpu().numpy())
            
            self.delays = np.array(delays_list)
            print(f"✅ Delays extracted: {len(self.delays)} samples")
            
            return True
            
        except Exception as e:
            print(f"🔴 Error extracting delays: {e}")
            return False
    
    def create_analysis_dataframe(self):
        """
        Create analysis dataframe with delays and seasonal information.
        
        Returns:
            bool: True if successful, False otherwise
        """
        print("🔄 Creating analysis dataframe...")
        
        try:
            # Get dates for the delay samples (accounting for sequence length)
            delay_dates = self.data.index[self.sequence_length:len(self.delays) + self.sequence_length]
            
            # Create analysis dataframe
            self.analysis_df = pd.DataFrame({
                'date': delay_dates,
                'learned_delay': self.delays.flatten(),
                'precipitation': self.data.loc[delay_dates, 'precipitation'].values,
                'discharge': self.data.loc[delay_dates, 'discharge'].values
            })
            
            # Add seasonal features
            self.analysis_df['month'] = self.analysis_df['date'].dt.month
            self.analysis_df['season'] = self.analysis_df['month'].map(
                lambda x: 'Dry' if 5 <= x <= 9 else 'Wet'
            )
            self.analysis_df['day_of_year'] = self.analysis_df['date'].dt.dayofyear
            
            # Set date as index
            self.analysis_df = self.analysis_df.set_index('date')
            
            print(f"✅ Analysis dataframe created: {len(self.analysis_df)} records")
            return True
            
        except Exception as e:
            print(f"🔴 Error creating analysis dataframe: {e}")
            return False
    
    def analyze_seasonal_patterns(self):
        """
        Analyze seasonal patterns in learned delays.
        
        Returns:
            dict: Seasonal analysis results
        """
        print("🔍 Analyzing seasonal patterns...")
        
        results = {}
        
        # Basic seasonal statistics
        seasonal_stats = self.analysis_df.groupby('season')['learned_delay'].agg([
            'count', 'mean', 'std', 'min', 'max'
        ]).round(4)
        
        results['seasonal_stats'] = seasonal_stats
        
        # Monthly statistics
        monthly_stats = self.analysis_df.groupby('month')['learned_delay'].agg([
            'mean', 'std', 'count'
        ]).round(4)
        
        results['monthly_stats'] = monthly_stats
        
        # Statistical tests
        wet_delays = self.analysis_df[self.analysis_df['season'] == 'Wet']['learned_delay']
        dry_delays = self.analysis_df[self.analysis_df['season'] == 'Dry']['learned_delay']
        
        # T-test for seasonal difference
        t_stat, p_value = stats.ttest_ind(wet_delays, dry_delays)
        results['seasonal_t_test'] = {
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
        
        # Mann-Whitney U test (non-parametric)
        u_stat, u_p_value = stats.mannwhitneyu(wet_delays, dry_delays, alternative='two-sided')
        results['seasonal_mannwhitney'] = {
            'u_statistic': u_stat,
            'p_value': u_p_value,
            'significant': u_p_value < 0.05
        }
        
        # Print results
        print("\n📊 Seasonal Analysis Results:")
        print("=" * 40)
        print("Seasonal Statistics:")
        print(seasonal_stats)
        
        print(f"\nSeasonal T-Test:")
        print(f"  T-statistic: {t_stat:.4f}")
        print(f"  P-value: {p_value:.4f}")
        print(f"  Significant difference: {'Yes' if p_value < 0.05 else 'No'}")
        
        print(f"\nSeasonal Mann-Whitney U Test:")
        print(f"  U-statistic: {u_stat:.4f}")
        print(f"  P-value: {u_p_value:.4f}")
        print(f"  Significant difference: {'Yes' if u_p_value < 0.05 else 'No'}")
        
        return results
    
    def analyze_correlations(self):
        """
        Analyze correlations between delays and other variables.
        
        Returns:
            dict: Correlation analysis results
        """
        print("🔍 Analyzing correlations...")
        
        # Calculate correlations
        correlations = self.analysis_df[['learned_delay', 'precipitation', 'discharge']].corr()
        
        # Spearman correlations (non-parametric)
        spearman_corr = self.analysis_df[['learned_delay', 'precipitation', 'discharge']].corr(method='spearman')
        
        # Seasonal correlations
        seasonal_correlations = {}
        for season in ['Wet', 'Dry']:
            season_data = self.analysis_df[self.analysis_df['season'] == season]
            seasonal_correlations[season] = season_data[['learned_delay', 'precipitation', 'discharge']].corr()
        
        results = {
            'pearson_correlations': correlations,
            'spearman_correlations': spearman_corr,
            'seasonal_correlations': seasonal_correlations
        }
        
        # Print results
        print("\n📊 Correlation Analysis:")
        print("=" * 40)
        print("Pearson Correlations:")
        print(correlations.round(4))
        
        print("\nSpearman Correlations:")
        print(spearman_corr.round(4))
        
        print("\nSeasonal Correlations:")
        for season, corr_matrix in seasonal_correlations.items():
            print(f"\n{season} Season:")
            print(corr_matrix.round(4))
        
        return results
    
    def generate_visualizations(self):
        """
        Generate comprehensive visualizations for delay analysis.
        """
        print("📈 Generating visualizations...")
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1], width_ratios=[2, 1, 1])
        
        # Plot 1: Time series of delays with seasonal background
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_delays_time_series(ax1)
        
        # Plot 2: Seasonal box plots
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_seasonal_boxplots(ax2)
        
        # Plot 3: Monthly patterns
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_monthly_patterns(ax3)
        
        # Plot 4: Delay vs precipitation scatter
        ax4 = fig.add_subplot(gs[1, 2])
        self._plot_delay_vs_precipitation(ax4)
        
        # Plot 5: Delay vs discharge scatter
        ax5 = fig.add_subplot(gs[2, 0])
        self._plot_delay_vs_discharge(ax5)
        
        # Plot 6: Seasonal correlation heatmap
        ax6 = fig.add_subplot(gs[2, 1:])
        self._plot_seasonal_correlations(ax6)
        
        # Plot 7: Delay distribution by season
        ax7 = fig.add_subplot(gs[3, :])
        self._plot_delay_distributions(ax7)
        
        plt.tight_layout()
        plt.savefig('water_seasonal_delay_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Visualization saved as 'water_seasonal_delay_analysis.png'")
        
        # Show plot
        plt.show()
    
    def _plot_delays_time_series(self, ax):
        """Plot delays over time with seasonal background."""
        # Plot delays
        ax.plot(self.analysis_df.index, self.analysis_df['learned_delay'], 
                color='red', linewidth=0.8, label='Learned Delay (τ)')
        
        # Add seasonal background shading
        for year in self.analysis_df.index.year.unique():
            # Shade Dry Season (May 1 to Sep 30)
            ax.axvspan(pd.Timestamp(f'{year}-05-01'), pd.Timestamp(f'{year}-09-30'), 
                       facecolor='orange', alpha=0.2, label='Dry Season' if year == self.analysis_df.index.year.min() else "")
        
        ax.set_ylabel('Delay Value (τ)')
        ax.set_title('Learned Delays Over Time with Seasonal Background')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Format x-axis
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    def _plot_seasonal_boxplots(self, ax):
        """Plot seasonal box plots of delays."""
        seasons = ['Wet', 'Dry']
        delay_data = [self.analysis_df[self.analysis_df['season'] == season]['learned_delay'].values 
                     for season in seasons]
        
        bp = ax.boxplot(delay_data, labels=seasons, patch_artist=True)
        colors = ['lightblue', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_ylabel('Delay Value (τ)')
        ax.set_title('Delay Distribution by Season')
        ax.grid(True, alpha=0.3)
    
    def _plot_monthly_patterns(self, ax):
        """Plot monthly patterns of delays."""
        monthly_means = self.analysis_df.groupby('month')['learned_delay'].mean()
        monthly_stds = self.analysis_df.groupby('month')['learned_delay'].std()
        
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        ax.errorbar(range(1, 13), monthly_means.values, yerr=monthly_stds.values, 
                   marker='o', capsize=5, capthick=2)
        ax.set_xlabel('Month')
        ax.set_ylabel('Average Delay (τ)')
        ax.set_title('Monthly Delay Patterns')
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(months, rotation=45)
        ax.grid(True, alpha=0.3)
    
    def _plot_delay_vs_precipitation(self, ax):
        """Plot delay vs precipitation scatter plot."""
        ax.scatter(self.analysis_df['precipitation'], self.analysis_df['learned_delay'], 
                  alpha=0.6, s=20)
        ax.set_xlabel('Precipitation (inches)')
        ax.set_ylabel('Delay Value (τ)')
        ax.set_title('Delay vs Precipitation')
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(self.analysis_df['precipitation'], self.analysis_df['learned_delay'], 1)
        p = np.poly1d(z)
        ax.plot(self.analysis_df['precipitation'], p(self.analysis_df['precipitation']), 
                "r--", alpha=0.8)
    
    def _plot_delay_vs_discharge(self, ax):
        """Plot delay vs discharge scatter plot."""
        ax.scatter(self.analysis_df['discharge'], self.analysis_df['learned_delay'], 
                  alpha=0.6, s=20, color='green')
        ax.set_xlabel('Discharge (cfs)')
        ax.set_ylabel('Delay Value (τ)')
        ax.set_title('Delay vs Discharge')
        ax.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(self.analysis_df['discharge'], self.analysis_df['learned_delay'], 1)
        p = np.poly1d(z)
        ax.plot(self.analysis_df['discharge'], p(self.analysis_df['discharge']), 
                "r--", alpha=0.8)
    
    def _plot_seasonal_correlations(self, ax):
        """Plot seasonal correlation heatmap."""
        # Calculate seasonal correlations
        seasonal_corr = {}
        for season in ['Wet', 'Dry']:
            season_data = self.analysis_df[self.analysis_df['season'] == season]
            seasonal_corr[season] = season_data[['learned_delay', 'precipitation', 'discharge']].corr()
        
        # Create combined correlation matrix
        combined_corr = pd.concat([
            seasonal_corr['Wet'].add_suffix(' (Wet)'),
            seasonal_corr['Dry'].add_suffix(' (Dry)')
        ], axis=1)
        
        # Plot heatmap
        im = ax.imshow(combined_corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation Coefficient')
        
        # Set labels
        ax.set_xticks(range(len(combined_corr.columns)))
        ax.set_yticks(range(len(combined_corr.index)))
        ax.set_xticklabels(combined_corr.columns, rotation=45, ha='right')
        ax.set_yticklabels(combined_corr.index)
        ax.set_title('Seasonal Correlations')
        
        # Add correlation values
        for i in range(len(combined_corr.index)):
            for j in range(len(combined_corr.columns)):
                text = ax.text(j, i, f'{combined_corr.iloc[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=8)
    
    def _plot_delay_distributions(self, ax):
        """Plot delay distributions by season."""
        seasons = ['Wet', 'Dry']
        colors = ['lightblue', 'lightcoral']
        
        for i, season in enumerate(seasons):
            season_data = self.analysis_df[self.analysis_df['season'] == season]['learned_delay']
            ax.hist(season_data, bins=30, alpha=0.7, color=colors[i], 
                   label=f'{season} Season (μ={season_data.mean():.3f})', density=True)
        
        ax.set_xlabel('Delay Value (τ)')
        ax.set_ylabel('Density')
        ax.set_title('Delay Distributions by Season')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def save_analysis_results(self, seasonal_results, correlation_results):
        """
        Save analysis results to files.
        
        Args:
            seasonal_results (dict): Seasonal analysis results
            correlation_results (dict): Correlation analysis results
        """
        print("💾 Saving analysis results...")
        
        # Save analysis dataframe
        self.analysis_df.to_csv('water_delay_analysis_data.csv')
        
        # Save seasonal statistics
        seasonal_results['seasonal_stats'].to_csv('water_seasonal_delay_stats.csv')
        seasonal_results['monthly_stats'].to_csv('water_monthly_delay_stats.csv')
        
        # Save correlation matrices
        correlation_results['pearson_correlations'].to_csv('water_pearson_correlations.csv')
        correlation_results['spearman_correlations'].to_csv('water_spearman_correlations.csv')
        
        # Save seasonal correlations
        for season, corr_matrix in correlation_results['seasonal_correlations'].items():
            corr_matrix.to_csv(f'water_{season.lower()}_season_correlations.csv')
        
        # Save statistical test results
        test_results = pd.DataFrame({
            'Test': ['T-Test', 'Mann-Whitney U'],
            'Statistic': [
                seasonal_results['seasonal_t_test']['t_statistic'],
                seasonal_results['seasonal_mannwhitney']['u_statistic']
            ],
            'P_Value': [
                seasonal_results['seasonal_t_test']['p_value'],
                seasonal_results['seasonal_mannwhitney']['p_value']
            ],
            'Significant': [
                seasonal_results['seasonal_t_test']['significant'],
                seasonal_results['seasonal_mannwhitney']['significant']
            ]
        })
        test_results.to_csv('water_statistical_tests.csv', index=False)
        
        print("✅ Analysis results saved to CSV files")
    
    def run_analysis(self):
        """
        Run the complete delay analysis pipeline.
        """
        print("🌊 Water Delay Analysis Pipeline")
        print("=" * 40)
        
        # Load data and model
        if not self.load_data_and_model():
            return
        
        # Prepare sequences
        if not self.prepare_sequences():
            return
        
        # Extract delays
        if not self.extract_delays():
            return
        
        # Create analysis dataframe
        if not self.create_analysis_dataframe():
            return
        
        # Run analyses
        print("\n" + "="*50)
        seasonal_results = self.analyze_seasonal_patterns()
        
        print("\n" + "="*50)
        correlation_results = self.analyze_correlations()
        
        # Generate visualizations
        print("\n" + "="*50)
        self.generate_visualizations()
        
        # Save results
        print("\n" + "="*50)
        self.save_analysis_results(seasonal_results, correlation_results)
        
        print("\n🎉 Delay analysis completed successfully!")
        print("   Generated files:")
        print("   - water_seasonal_delay_analysis.png")
        print("   - water_delay_analysis_data.csv")
        print("   - water_seasonal_delay_stats.csv")
        print("   - water_monthly_delay_stats.csv")
        print("   - water_pearson_correlations.csv")
        print("   - water_spearman_correlations.csv")
        print("   - water_statistical_tests.csv")

def main():
    """Main function to run the delay analysis."""
    # Check if required files exist
    if not os.path.exists('processed_water_data.csv'):
        print("🔴 Error: Processed water data not found")
        print("   Please run 'water_data_preprocessor.py' first")
        return
    
    if not os.path.exists('phidelaynet_best_model.pth'):
        print("🔴 Error: Trained PhiDelayNet model not found")
        print("   Please run 'water_models_training.py' first")
        return
    
    # Initialize analyzer
    analyzer = WaterDelayAnalyzer(
        data_path='processed_water_data.csv',
        model_path='phidelaynet_best_model.pth',
        sequence_length=30
    )
    
    # Run analysis
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
