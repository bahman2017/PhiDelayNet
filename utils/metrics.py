"""
Evaluation Metrics for PhiDelayNet

This module provides standardized metrics for evaluating model performance
across different experiments and datasets.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(actual, predicted):
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        actual (np.array): Actual/true values
        predicted (np.array): Model predictions
        
    Returns:
        dict: Dictionary containing all metrics
    """
    # Ensure arrays are 1D
    actual = np.squeeze(actual)
    predicted = np.squeeze(predicted)
    
    # Calculate metrics
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)
    
    # Calculate MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
    # Calculate correlation coefficient
    correlation = np.corrcoef(actual, predicted)[0, 1]
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE (%)': mape,
        'Correlation': correlation
    }
    
    return metrics


def print_metrics(metrics, model_name="Model"):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model for display
    """
    print(f"\n📊 {model_name} Performance Metrics:")
    print("=" * 50)
    
    for metric_name, value in metrics.items():
        if metric_name in ['R²', 'Correlation']:
            print(f"{metric_name:12}: {value:.4f}")
        elif metric_name == 'MAPE (%)':
            print(f"{metric_name:12}: {value:.2f}%")
        else:
            print(f"{metric_name:12}: {value:.6f}")
    
    print("=" * 50)


def compare_models(actual, predictions_dict):
    """
    Compare multiple models and print their metrics.
    
    Args:
        actual (np.array): Actual/true values
        predictions_dict (dict): Dictionary of model predictions {model_name: predictions}
        
    Returns:
        dict: Dictionary of metrics for each model
    """
    all_metrics = {}
    
    print("🔍 Model Performance Comparison:")
    print("=" * 60)
    
    for model_name, predictions in predictions_dict.items():
        metrics = calculate_metrics(actual, predictions)
        all_metrics[model_name] = metrics
        print_metrics(metrics, model_name)
    
    return all_metrics


def calculate_delay_statistics(delays, dates=None):
    """
    Calculate statistics about learned delays.
    
    Args:
        delays (np.array): Learned delay values
        dates (pd.DatetimeIndex, optional): Date index for seasonal analysis
        
    Returns:
        dict: Dictionary containing delay statistics
    """
    delays = np.squeeze(delays)
    
    stats = {
        'Mean Delay': np.mean(delays),
        'Std Delay': np.std(delays),
        'Min Delay': np.min(delays),
        'Max Delay': np.max(delays),
        'Median Delay': np.median(delays)
    }
    
    # Seasonal analysis if dates are provided
    if dates is not None:
        try:
            # Define seasons
            def get_season(month):
                if 5 <= month <= 9:
                    return 'Dry'
                else:
                    return 'Wet'
            
            # Create seasonal DataFrame
            seasonal_df = pd.DataFrame({
                'date': dates,
                'delay': delays,
                'season': dates.month.map(get_season)
            })
            
            # Calculate seasonal averages
            seasonal_avg = seasonal_df.groupby('season')['delay'].mean()
            stats['Dry Season Avg'] = seasonal_avg.get('Dry', np.nan)
            stats['Wet Season Avg'] = seasonal_avg.get('Wet', np.nan)
            
        except Exception as e:
            print(f"⚠️ Could not calculate seasonal statistics: {e}")
    
    return stats


def print_delay_statistics(stats):
    """
    Print delay statistics in a formatted way.
    
    Args:
        stats (dict): Dictionary of delay statistics
    """
    print("\n📈 Learned Delay Statistics:")
    print("=" * 40)
    
    for stat_name, value in stats.items():
        if isinstance(value, float):
            print(f"{stat_name:20}: {value:.6f}")
        else:
            print(f"{stat_name:20}: {value}")
    
    print("=" * 40)
