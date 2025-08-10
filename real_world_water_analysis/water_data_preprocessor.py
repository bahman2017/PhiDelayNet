#!/usr/bin/env python3
"""
Water Data Preprocessor for PhiDelayNet Project

This script loads and merges real-world water data:
- River discharge data from USGS
- Precipitation data from weather stations

Author: PhiDelayNet Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add parent directory to path to import shared modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import normalize_data

def load_discharge_data(file_path):
    """
    Load USGS river discharge data from text file.
    
    Args:
        file_path (str): Path to discharge data file
        
    Returns:
        pd.DataFrame: Cleaned discharge data with date and discharge columns
    """
    print(f"🔄 Loading discharge data from {file_path}...")
    
    try:
        # Load the file, skipping comment lines and metadata
        discharge_df = pd.read_csv(
            file_path,
            comment='#',
            sep='\t',
            header=0,
            skiprows=[1, 26],  # Skip metadata rows
            low_memory=False
        )
        
        # Remove metadata row and reset index
        discharge_df = discharge_df.iloc[1:].reset_index(drop=True)
        
        # Rename columns for clarity
        discharge_df = discharge_df.rename(columns={
            'datetime': 'date',
            '10977_00060_00003': 'discharge'  # 00060 is USGS code for Discharge
        })
        
        # Select only needed columns
        discharge_df = discharge_df[['date', 'discharge']]
        
        # Convert date and discharge to proper types
        discharge_df['date'] = pd.to_datetime(discharge_df['date'])
        discharge_df['discharge'] = pd.to_numeric(discharge_df['discharge'], errors='coerce')
        
        print(f"✅ Discharge data loaded: {len(discharge_df)} records")
        print(f"   Date range: {discharge_df['date'].min()} to {discharge_df['date'].max()}")
        
        return discharge_df
        
    except FileNotFoundError:
        print(f"🔴 Error: Discharge data file not found at {file_path}")
        return None
    except Exception as e:
        print(f"🔴 Error loading discharge data: {e}")
        return None

def load_precipitation_data(file_path):
    """
    Load precipitation data from weather CSV file.
    
    Args:
        file_path (str): Path to weather data file
        
    Returns:
        pd.DataFrame: Cleaned precipitation data with date and precipitation columns
    """
    print(f"🔄 Loading precipitation data from {file_path}...")
    
    try:
        # Load the CSV file
        weather_df = pd.read_csv(file_path)
        
        # Rename columns for clarity
        weather_df = weather_df.rename(columns={
            'DATE': 'date',
            'PRCP': 'precipitation'
        })
        
        # Select only needed columns
        weather_df = weather_df[['date', 'precipitation']]
        
        # Convert date to proper type
        weather_df['date'] = pd.to_datetime(weather_df['date'])
        
        print(f"✅ Precipitation data loaded: {len(weather_df)} records")
        print(f"   Date range: {weather_df['date'].min()} to {weather_df['date'].max()}")
        
        return weather_df
        
    except FileNotFoundError:
        print(f"🔴 Error: Precipitation data file not found at {file_path}")
        return None
    except Exception as e:
        print(f"🔴 Error loading precipitation data: {e}")
        return None

def merge_and_clean_data(discharge_df, weather_df):
    """
    Merge discharge and precipitation data, handling missing values.
    
    Args:
        discharge_df (pd.DataFrame): Discharge data
        weather_df (pd.DataFrame): Precipitation data
        
    Returns:
        pd.DataFrame: Merged and cleaned dataset
    """
    print("🔄 Merging and cleaning data...")
    
    # Merge datasets on date
    final_df = pd.merge(discharge_df, weather_df, on='date', how='outer')
    
    # Sort by date
    final_df = final_df.sort_values(by='date')
    
    # Set date as index
    final_df = final_df.set_index('date')
    
    # Handle missing values
    # Fill missing precipitation with 0 (no rain)
    final_df['precipitation'] = final_df['precipitation'].fillna(0)
    
    # Forward-fill missing discharge values (assuming gradual changes)
    final_df['discharge'] = final_df['discharge'].ffill()
    
    # Drop any remaining rows with missing data
    final_df = final_df.dropna()
    
    print(f"✅ Data merged and cleaned: {len(final_df)} final records")
    print(f"   Final date range: {final_df.index.min()} to {final_df.index.max()}")
    
    return final_df

def add_seasonal_features(df):
    """
    Add seasonal features to the dataset.
    
    Args:
        df (pd.DataFrame): Input dataframe with date index
        
    Returns:
        pd.DataFrame: Dataframe with added seasonal features
    """
    print("🔄 Adding seasonal features...")
    
    # Add month and season columns
    df['month'] = df.index.month
    df['season'] = df['month'].map(lambda x: 'Dry' if 5 <= x <= 9 else 'Wet')
    
    # Add day of year for seasonal analysis
    df['day_of_year'] = df.index.dayofyear
    
    print("✅ Seasonal features added")
    return df

def save_processed_data(df, output_path):
    """
    Save processed data to CSV file.
    
    Args:
        df (pd.DataFrame): Processed dataframe
        output_path (str): Output file path
    """
    print(f"💾 Saving processed data to {output_path}...")
    
    try:
        df.to_csv(output_path)
        print(f"✅ Data saved successfully to {output_path}")
    except Exception as e:
        print(f"🔴 Error saving data: {e}")

def main():
    """
    Main function to run the water data preprocessing pipeline.
    """
    print("🌊 Water Data Preprocessor for PhiDelayNet Project")
    print("=" * 50)
    
    # Define file paths
    discharge_file = 'river_discharge_data.txt'
    precipitation_file = 'precipitation_data.csv'
    output_file = 'processed_water_data.csv'
    
    # Check if input files exist
    if not os.path.exists(discharge_file):
        print(f"🔴 Error: Discharge data file '{discharge_file}' not found in current directory")
        print("   Please ensure the file is present or update the file path")
        return
    
    if not os.path.exists(precipitation_file):
        print(f"🔴 Error: Precipitation data file '{precipitation_file}' not found in current directory")
        print("   Please ensure the file is present or update the file path")
        return
    
    # Load data
    discharge_df = load_discharge_data(discharge_file)
    if discharge_df is None:
        return
        
    precipitation_df = load_precipitation_data(precipitation_file)
    if precipitation_df is None:
        return
    
    # Merge and clean data
    final_df = merge_and_clean_data(discharge_df, precipitation_df)
    
    # Add seasonal features
    final_df = add_seasonal_features(final_df)
    
    # Display summary statistics
    print("\n📊 Data Summary:")
    print(f"   Total records: {len(final_df):,}")
    print(f"   Date range: {final_df.index.min().strftime('%Y-%m-%d')} to {final_df.index.max().strftime('%Y-%m-%d')}")
    print(f"   Discharge range: {final_df['discharge'].min():.2f} to {final_df['discharge'].max():.2f} cfs")
    print(f"   Precipitation range: {final_df['precipitation'].min():.2f} to {final_df['precipitation'].max():.2f} inches")
    
    # Seasonal statistics
    seasonal_stats = final_df.groupby('season').agg({
        'discharge': ['mean', 'std'],
        'precipitation': ['mean', 'std']
    }).round(2)
    
    print("\n🌦️ Seasonal Statistics:")
    print(seasonal_stats)
    
    # Save processed data
    save_processed_data(final_df, output_file)
    
    # Generate visualization
    print("\n📈 Generating data visualization...")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    fig.suptitle('Processed Water Data for PhiDelayNet Analysis', fontsize=16)
    
    # Plot precipitation
    ax1.bar(final_df.index, final_df['precipitation'], color='blue', alpha=0.7, width=1)
    ax1.set_ylabel('Precipitation (inches)')
    ax1.set_title('Daily Rainfall')
    ax1.grid(True, alpha=0.3)
    
    # Plot discharge
    ax2.plot(final_df.index, final_df['discharge'], color='green', linewidth=0.8)
    ax2.set_ylabel('Discharge (cfs)')
    ax2.set_title('River Discharge')
    ax2.grid(True, alpha=0.3)
    
    # Format x-axis
    ax2.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
    ax2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y'))
    
    plt.tight_layout()
    plt.savefig('water_data_overview.png', dpi=300, bbox_inches='tight')
    print("✅ Visualization saved as 'water_data_overview.png'")
    
    print("\n🎉 Water data preprocessing completed successfully!")
    print(f"   Output file: {output_file}")
    print(f"   Visualization: water_data_overview.png")
    print("\n   Next steps:")
    print("   1. Run 'water_models_training.py' to train models")
    print("   2. Run 'water_delay_analysis.py' to analyze learned delays")

if __name__ == "__main__":
    main()
