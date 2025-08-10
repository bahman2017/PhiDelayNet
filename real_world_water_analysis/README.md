# 🌊 Real-World Water Analysis

This directory contains scripts for analyzing real-world water data using the PhiDelayNet architecture. The analysis focuses on river discharge prediction based on precipitation data, with particular attention to seasonal patterns in learned delays.

## 📁 Files

### **Core Scripts**
- **`water_data_preprocessor.py`** - Loads, merges, and cleans water data
- **`water_models_training.py`** - Trains PhiDelayNet and LSTM models
- **`water_delay_analysis.py`** - Analyzes learned delays vs seasons

### **Data Files**
- **`river_discharge_data.txt`** - USGS river discharge data (cubic feet per second)
- **`precipitation_data.csv`** - Weather precipitation data (inches)

### **Output Files** (Generated after running scripts)
- **`processed_water_data.csv`** - Cleaned and merged dataset
- **`water_models_comparison.png`** - Model performance comparison
- **`water_seasonal_delay_analysis.png`** - Comprehensive delay analysis
- **`water_models_predictions.csv`** - Model predictions
- **`water_models_metrics.csv`** - Performance metrics
- **`water_delay_analysis_data.csv`** - Delay analysis data
- **`water_seasonal_delay_stats.csv`** - Seasonal statistics
- **`water_monthly_delay_stats.csv`** - Monthly statistics
- **`water_pearson_correlations.csv`** - Pearson correlations
- **`water_spearman_correlations.csv`** - Spearman correlations
- **`water_statistical_tests.csv`** - Statistical test results

## 🚀 Quick Start

### **Step 1: Preprocess Water Data**
```bash
cd real_world_water_analysis
python3 water_data_preprocessor.py
```

This script will:
- Load USGS river discharge data and weather precipitation data
- Merge and clean the datasets
- Add seasonal features (Wet: Oct-Apr, Dry: May-Sep)
- Generate `processed_water_data.csv` and `water_data_overview.png`

### **Step 2: Train Models**
```bash
python3 water_models_training.py
```

This script will:
- Train both PhiDelayNet and baseline LSTM models
- Compare model performance using multiple metrics
- Generate `water_models_comparison.png`
- Save trained models and results

### **Step 3: Analyze Learned Delays**
```bash
python3 water_delay_analysis.py
```

This script will:
- Extract learned delays from the trained PhiDelayNet model
- Analyze seasonal patterns in delays
- Perform statistical tests for seasonal differences
- Generate comprehensive visualizations
- Save detailed analysis results

## 📊 Analysis Features

### **Seasonal Analysis**
- **Wet Season** (October - April): Higher precipitation, complex hydrological relationships
- **Dry Season** (May - September): Lower precipitation, simpler relationships
- Statistical tests to determine significance of seasonal differences

### **Delay Analysis**
- Time series of learned delays with seasonal background
- Seasonal box plots and distributions
- Monthly delay patterns
- Correlation analysis with precipitation and discharge

### **Statistical Tests**
- **T-Test**: Parametric test for seasonal differences
- **Mann-Whitney U Test**: Non-parametric test for seasonal differences
- Correlation analysis (Pearson and Spearman)

## 🔬 Key Insights

### **Expected Results**
Based on previous analysis:
- **Wet Season**: Higher average delay (~0.178) due to complex hydrological processes
- **Dry Season**: Lower average delay (~0.135) due to simpler relationships
- Seasonal differences are statistically significant
- Delays correlate with both precipitation and discharge patterns

### **Hydrological Interpretation**
- **High Delays**: Indicate complex, non-linear relationships between rainfall and river flow
- **Low Delays**: Indicate direct, linear relationships
- Seasonal patterns reflect changes in soil moisture, vegetation, and water table levels

## 🛠️ Technical Details

### **Data Processing**
- **Sequence Length**: 30 days (configurable)
- **Train/Test Split**: 80/20
- **Normalization**: MinMaxScaler for both input and output
- **Missing Values**: Forward-fill for discharge, zero-fill for precipitation

### **Model Architecture**
- **PhiDelayNet**: Physics-inspired delay learning with LSTM integration
- **Baseline LSTM**: Standard LSTM for comparison
- **Hidden Size**: 64 units
- **Layers**: 2 LSTM layers
- **Dropout**: 0.3 for regularization

### **Training Parameters**
- **Optimizer**: Adam with learning rate 0.001
- **Loss Function**: MSE
- **Learning Rate Scheduler**: ReduceLROnPlateau
- **Early Stopping**: Patience of 15 epochs
- **Batch Size**: 64

## 📈 Visualization Outputs

### **Data Overview Plot**
- Daily precipitation and river discharge over time
- Seasonal patterns and data quality assessment

### **Model Comparison Plot**
- Actual vs. predicted discharge for both models
- Performance metrics comparison

### **Seasonal Delay Analysis Plot**
- **Top**: Delays over time with seasonal background
- **Middle Row**: Seasonal box plots, monthly patterns, scatter plots
- **Bottom Row**: Seasonal correlations heatmap, delay distributions

## 🔧 Troubleshooting

### **Common Issues**
1. **Missing Data Files**: Ensure `river_discharge_data.txt` and `precipitation_data.csv` are present
2. **Model Not Found**: Run `water_models_training.py` before `water_delay_analysis.py`
3. **Import Errors**: Check that shared modules are accessible from parent directory

### **Performance Tips**
- Use GPU if available (automatically detected)
- Adjust batch size based on available memory
- Reduce sequence length for faster processing
- Use early stopping to prevent overfitting

## 📚 Next Steps

After completing the water analysis:
1. **Compare with Synthetic Data**: Run synthetic experiments in `../synthetic_data_experiments/`
2. **Extend Analysis**: Add more water variables (temperature, humidity, etc.)
3. **Model Improvements**: Experiment with different delay module configurations
4. **Cross-Validation**: Implement k-fold cross-validation for robust evaluation

## 🤝 Contributing

When modifying these scripts:
1. Maintain the same output format for compatibility
2. Add new analysis features as separate methods
3. Update this README with new functionality
4. Test with both small and large datasets

---

**🌊 Explore the fascinating world of physics-inspired delay learning in hydrology!**
