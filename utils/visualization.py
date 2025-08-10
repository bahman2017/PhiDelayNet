"""
Visualization Utilities for PhiDelayNet

This module provides standardized plotting functions for comparing model performance
and visualizing learned delays across different experiments.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def create_time_series_plot(data, title="Time Series Plot", xlabel="Time Steps", ylabel="Values", save_path=None):
    """
    Create a simple time series plot.
    
    Args:
        data (np.array): Time series data to plot
        title (str): Plot title
        xlabel (str): X-axis label
        ylabel (str): Y-axis label
        save_path (str, optional): Path to save the plot
    """
    plt.figure(figsize=(12, 6))
    plt.plot(data, color='blue', linewidth=1.5)
    plt.title(title, fontsize=14)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Time series plot saved to {save_path}")
    
    plt.show()


def plot_comparison(actual, predictions_dict, title="Model Comparison", save_path=None):
    """
    Plot comparison of actual values vs. model predictions.
    
    Args:
        actual (np.array): Actual/true values
        predictions_dict (dict): Dictionary of model predictions {model_name: predictions}
        title (str): Plot title
        save_path (str, optional): Path to save the plot
    """
    plt.figure(figsize=(15, 8))
    
    # Plot actual values
    plt.plot(actual, label='Actual', color='black', linewidth=2)
    
    # Plot predictions for each model
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    for i, (model_name, predictions) in enumerate(predictions_dict.items()):
        color = colors[i % len(colors)]
        plt.plot(predictions, label=f'{model_name}', color=color, alpha=0.8)
    
    plt.title(title, fontsize=16)
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Values', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()


def plot_delays(delays, dates=None, title="Learned Delays Over Time", save_path=None):
    """
    Plot learned delays over time.
    
    Args:
        delays (np.array): Learned delay values
        dates (pd.DatetimeIndex, optional): Date index for x-axis
        title (str): Plot title
        save_path (str, optional): Path to save the plot
    """
    plt.figure(figsize=(15, 6))
    
    if dates is not None:
        plt.plot(dates, delays, color='red', linewidth=2, label='Learned Delay (τ)')
        plt.xlabel('Date', fontsize=12)
        # Format x-axis for dates
        plt.gca().xaxis.set_major_locator(mdates.YearLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    else:
        plt.plot(delays, color='red', linewidth=2, label='Learned Delay (τ)')
        plt.xlabel('Time Steps', fontsize=12)
    
    plt.title(title, fontsize=16)
    plt.ylabel('Delay Value', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()


def plot_water_analysis(precipitation, discharge, delays, dates, save_path=None):
    """
    Create comprehensive water analysis plot with precipitation, discharge, and delays.
    
    Args:
        precipitation (np.array): Precipitation data
        discharge (np.array): Discharge data
        delays (np.array): Learned delays
        dates (pd.DatetimeIndex): Date index
        save_path (str, optional): Path to save the plot
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(18, 15), sharex=True)
    fig.suptitle('Water Analysis: Precipitation, Discharge, and Learned Delays', fontsize=18)
    
    # Plot 1: Precipitation
    ax1.bar(dates, precipitation, color='blue', alpha=0.7, width=2)
    ax1.set_ylabel('Precipitation (inches)')
    ax1.set_title('Daily Rainfall')
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Plot 2: River Discharge
    ax2.plot(dates, discharge, color='black', label='Actual Discharge')
    ax2.set_ylabel('Discharge (cfs)')
    ax2.set_title('River Discharge Response')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()
    
    # Plot 3: Learned Delays with Seasonal Background
    ax3.plot(dates, delays, color='red', label='Learned Delay (τ)')
    ax3.set_ylabel('Delay Value')
    ax3.set_title('Learned Delay (τ) with Seasonal Background')
    ax3.grid(True, linestyle='--', alpha=0.5)
    ax3.legend()
    
    # Add seasonal background shading
    for year in dates.year.unique():
        # Shade Dry Season (May 1 to Sep 30)
        ax3.axvspan(
            pd.Timestamp(f'{year}-05-01'), 
            pd.Timestamp(f'{year}-09-30'), 
            facecolor='orange', 
            alpha=0.2
        )
    
    # Format x-axis
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.xlabel('Year')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Water analysis plot saved to {save_path}")
    
    plt.show()
