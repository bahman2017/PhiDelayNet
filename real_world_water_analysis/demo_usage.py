#!/usr/bin/env python3
"""
Demo Usage Script for Real-World Water Analysis

This script demonstrates how to use the trained PhiDelayNet and LSTM models
for making predictions and analyzing learned delays.

Author: PhiDelayNet Team
Date: 2024
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import sys

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.phidelaynet import PhiDelayNet
from models.baseline_lstm import BaselineLSTM
from sklearn.preprocessing import MinMaxScaler

class WaterAnalysisDemo:
    """
    Demo class for water analysis using trained models.
    """
    
    def __init__(self):
        """Initialize the demo with trained models."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")
        
        # Load trained models
        self.load_models()
        
        # Load processed data
        self.load_data()
        
        # Initialize scalers
        self.setup_scalers()
    
    def load_models(self):
        """Load the trained PhiDelayNet and LSTM models."""
        print("🔄 Loading trained models...")
        
        # Load PhiDelayNet
        self.pdn_model = PhiDelayNet(input_size=1, hidden_size=64, num_layers=2, dropout=0.3)
        self.pdn_model.load_state_dict(torch.load('phidelaynet_best_model.pth', map_location=self.device))
        self.pdn_model.to(self.device)
        self.pdn_model.eval()
        
        # Load LSTM
        self.lstm_model = BaselineLSTM(input_size=1, hidden_size=64, num_layers=2, dropout=0.3)
        self.lstm_model.load_state_dict(torch.load('lstm_best_model.pth', map_location=self.device))
        self.lstm_model.to(self.device)
        self.lstm_model.eval()
        
        print("✅ Models loaded successfully")
    
    def load_data(self):
        """Load the processed water data."""
        print("🔄 Loading processed data...")
        
        self.data = pd.read_csv('processed_water_data.csv', index_col=0, parse_dates=True)
        print(f"✅ Data loaded: {len(self.data)} records")
        print(f"   Date range: {self.data.index.min()} to {self.data.index.max()}")
    
    def setup_scalers(self):
        """Setup scalers for input and output data."""
        print("🔄 Setting up data scalers...")
        
        # Fit scalers on the data
        self.input_scaler = MinMaxScaler()
        self.output_scaler = MinMaxScaler()
        
        input_data = self.data['precipitation'].values.reshape(-1, 1)
        output_data = self.data['discharge'].values.reshape(-1, 1)
        
        self.input_scaler.fit(input_data)
        self.output_scaler.fit(output_data)
        
        print("✅ Scalers configured")
    
    def prepare_sequence(self, start_idx, sequence_length=30):
        """
        Prepare a single sequence for prediction.
        
        Args:
            start_idx (int): Starting index for the sequence
            sequence_length (int): Length of the input sequence
            
        Returns:
            torch.Tensor: Input sequence tensor
        """
        # Extract precipitation sequence
        sequence_data = self.data['precipitation'].iloc[start_idx:start_idx + sequence_length].values
        
        # Normalize
        sequence_scaled = self.input_scaler.transform(sequence_data.reshape(-1, 1))
        
        # Convert to tensor
        sequence_tensor = torch.FloatTensor(sequence_scaled).unsqueeze(0).to(self.device)
        
        return sequence_tensor
    
    def make_predictions(self, start_idx, sequence_length=30):
        """
        Make predictions using both models.
        
        Args:
            start_idx (int): Starting index for prediction
            sequence_length (int): Length of input sequence
            
        Returns:
            dict: Predictions from both models
        """
        print(f"🔮 Making predictions for sequence starting at index {start_idx}...")
        
        # Prepare input sequence
        input_sequence = self.prepare_sequence(start_idx, sequence_length)
        
        # Get predictions
        with torch.no_grad():
            # PhiDelayNet prediction
            pdn_pred, pdn_delays = self.pdn_model(input_sequence)
            
            # LSTM prediction
            lstm_pred = self.lstm_model(input_sequence)
        
        # Denormalize predictions
        pdn_pred_denorm = self.output_scaler.inverse_transform(pdn_pred.cpu().numpy())
        lstm_pred_denorm = self.output_scaler.inverse_transform(lstm_pred.cpu().numpy())
        
        # Get actual value
        actual_idx = start_idx + sequence_length
        actual_value = self.data['discharge'].iloc[actual_idx]
        
        results = {
            'actual': actual_value,
            'phidelaynet_pred': pdn_pred_denorm[0, 0],
            'lstm_pred': lstm_pred_denorm[0, 0],
            'learned_delay': pdn_delays[0, 0].cpu().numpy(),
            'date': self.data.index[actual_idx],
            'precipitation': self.data['precipitation'].iloc[actual_idx]
        }
        
        return results
    
    def analyze_seasonal_delays(self, num_samples=100):
        """
        Analyze seasonal patterns in learned delays.
        
        Args:
            num_samples (int): Number of random samples to analyze
        """
        print(f"🔍 Analyzing seasonal delays with {num_samples} samples...")
        
        # Randomly sample sequences
        np.random.seed(42)  # For reproducibility
        sample_indices = np.random.choice(len(self.data) - 30, num_samples, replace=False)
        
        delays = []
        seasons = []
        dates = []
        
        for idx in sample_indices:
            input_sequence = self.prepare_sequence(idx)
            
            with torch.no_grad():
                _, batch_delays = self.pdn_model(input_sequence)
                delay = batch_delays[0, 0].cpu().numpy()
            
            delays.append(delay)
            date = self.data.index[idx + 30]
            season = 'Dry' if 5 <= date.month <= 9 else 'Wet'
            
            seasons.append(season)
            dates.append(date)
        
        # Create analysis dataframe
        analysis_df = pd.DataFrame({
            'date': dates,
            'delay': delays,
            'season': seasons
        })
        
        # Calculate seasonal statistics
        seasonal_stats = analysis_df.groupby('season')['delay'].agg(['mean', 'std', 'count'])
        
        print("\n📊 Seasonal Delay Analysis:")
        print("=" * 40)
        print(seasonal_stats.round(4))
        
        # Plot seasonal distribution
        self.plot_seasonal_delays(analysis_df)
        
        return analysis_df
    
    def plot_seasonal_delays(self, analysis_df):
        """Plot seasonal delay distribution."""
        plt.figure(figsize=(12, 8))
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Box plot
        seasons = ['Wet', 'Dry']
        delay_data = [analysis_df[analysis_df['season'] == season]['delay'].values 
                     for season in seasons]
        
        bp = ax1.boxplot(delay_data, labels=seasons, patch_artist=True)
        colors = ['lightblue', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax1.set_ylabel('Delay Value (τ)')
        ax1.set_title('Delay Distribution by Season')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Histogram
        for i, season in enumerate(seasons):
            season_data = analysis_df[analysis_df['season'] == season]['delay']
            ax2.hist(season_data, bins=20, alpha=0.7, color=colors[i], 
                    label=f'{season} Season (μ={season_data.mean():.3f})', density=True)
        
        ax2.set_xlabel('Delay Value (τ)')
        ax2.set_ylabel('Density')
        ax2.set_title('Delay Distributions by Season')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('demo_seasonal_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Seasonal analysis plot saved as 'demo_seasonal_analysis.png'")
        plt.show()
    
    def interactive_prediction(self):
        """Interactive prediction demo."""
        print("\n🎮 Interactive Prediction Demo")
        print("=" * 40)
        print("Enter a date to make predictions (format: YYYY-MM-DD)")
        print("Or press Enter to use a random date")
        print("Type 'quit' to exit")
        
        while True:
            user_input = input("\nEnter date (or 'quit'): ").strip()
            
            if user_input.lower() == 'quit':
                break
            
            try:
                if user_input:
                    # Parse user date
                    target_date = pd.to_datetime(user_input)
                    # Find closest date in data
                    date_diff = abs(self.data.index - target_date)
                    start_idx = date_diff.argmin()
                else:
                    # Use random date
                    start_idx = np.random.randint(0, len(self.data) - 30)
                    target_date = self.data.index[start_idx]
                
                # Make prediction
                results = self.make_predictions(start_idx)
                
                print(f"\n📅 Date: {results['date'].strftime('%Y-%m-%d')}")
                print(f"🌧️  Precipitation: {results['precipitation']:.3f} inches")
                print(f"🌊 Actual Discharge: {results['actual']:.1f} cfs")
                print(f"🤖 PhiDelayNet Prediction: {results['phidelaynet_pred']:.1f} cfs")
                print(f"🧠 LSTM Prediction: {results['lstm_pred']:.1f} cfs")
                print(f"⏱️  Learned Delay: {results['learned_delay']:.4f}")
                
                # Calculate errors
                pdn_error = abs(results['actual'] - results['phidelaynet_pred'])
                lstm_error = abs(results['actual'] - results['lstm_pred'])
                
                print(f"📊 PhiDelayNet Error: {pdn_error:.1f} cfs")
                print(f"📊 LSTM Error: {lstm_error:.1f} cfs")
                
                if pdn_error < lstm_error:
                    print("🏆 PhiDelayNet performed better!")
                else:
                    print("🏆 LSTM performed better!")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                print("Please try again with a valid date format (YYYY-MM-DD)")
    
    def run_demo(self):
        """Run the complete demo."""
        print("🌊 Water Analysis Demo - Using Trained Models")
        print("=" * 50)
        
        # Show data overview
        print(f"\n📊 Data Overview:")
        print(f"   Total records: {len(self.data):,}")
        print(f"   Date range: {self.data.index.min().strftime('%Y-%m-%d')} to {self.data.index.max().strftime('%Y-%m-%d')}")
        print(f"   Variables: Precipitation, Discharge, Seasonal features")
        
        # Show model information
        print(f"\n🤖 Model Information:")
        print(f"   PhiDelayNet: Physics-inspired delay learning")
        print(f"   LSTM: Baseline recurrent neural network")
        print(f"   Both models trained on 10 years of data")
        
        # Run seasonal analysis
        print(f"\n🔍 Running seasonal delay analysis...")
        seasonal_df = self.analyze_seasonal_delays(num_samples=200)
        
        # Interactive prediction
        print(f"\n🎯 Starting interactive prediction demo...")
        self.interactive_prediction()
        
        print("\n🎉 Demo completed successfully!")
        print("   Generated files:")
        print("   - demo_seasonal_analysis.png")

def main():
    """Main function to run the demo."""
    # Check if required files exist
    required_files = [
        'phidelaynet_best_model.pth',
        'lstm_best_model.pth',
        'processed_water_data.csv'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print("🔴 Error: Missing required files:")
        for f in missing_files:
            print(f"   - {f}")
        print("\n   Please run the complete pipeline first:")
        print("   1. python3 water_data_preprocessor.py")
        print("   2. python3 water_models_training.py")
        print("   3. python3 water_delay_analysis.py")
        return
    
    # Run demo
    demo = WaterAnalysisDemo()
    demo.run_demo()

if __name__ == "__main__":
    main()
