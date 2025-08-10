# 🌊 PhiDelayNet Project

**Physics-Informed Time Delay Neural Network with Dynamic Delay Operator**

A comprehensive project implementing and evaluating a novel neural network architecture that learns dynamic delays for time series prediction, inspired by 5D scalar field theory.

## 🏗️ Project Structure

```
PhiDelayNet_Project/
├── 📁 real_world_water_analysis/          # Water data experiments
│   ├── water_data_preprocessor.py         # Load and merge water data
│   ├── water_models_training.py           # Train models on water data
│   ├── water_delay_analysis.py            # Analyze learned delays vs seasons
│   ├── river_discharge_data.txt           # USGS river discharge data
│   ├── precipitation_data.csv             # Weather precipitation data
│   ├── water_models_comparison.png        # Model performance comparison
│   └── water_seasonal_delay_analysis.png  # Seasonal delay analysis
│
├── 📁 synthetic_data_experiments/         # Synthetic data validation
│   ├── synthetic_sine_generator.py        # Generate synthetic sine data
│   ├── baseline_lstm_model.py             # Standard LSTM baseline
│   ├── phidelaynet_model.py               # PhiDelayNet implementation
│   ├── lstm_vs_phidelaynet_comparison.py # Model comparison script
│   ├── synthetic_experiments_report.py    # Generate experiment reports
│   ├── synthetic_data_visualization.png   # Synthetic data plots
│   └── model_comparison_dashboard.png     # Model comparison dashboard
│
├── 📁 models/                             # Shared model definitions
│   ├── __init__.py                        # Package initialization
│   ├── dynamic_delay_module.py            # Physics-inspired delay module
│   ├── phidelaynet.py                     # Main PhiDelayNet architecture
│   └── baseline_lstm.py                   # Baseline LSTM model
│
├── 📁 utils/                              # Common utilities
│   ├── __init__.py                        # Package initialization
│   ├── data_loader.py                     # Data loading functions
│   ├── preprocessing.py                    # Data preprocessing utilities
│   ├── visualization.py                    # Plotting functions
│   └── metrics.py                         # Evaluation metrics
│
├── 📁 data/                               # Shared data storage
├── 📁 results/                            # Shared results
├── 📁 docs/                               # Documentation
├── 📁 notebooks/                          # Jupyter notebooks
└── 📁 aemo_energy_demand_data/            # Energy demand analysis (future)
```

## 🚀 Quick Start

### 1. **Water Data Analysis** (Real-world river data)

```bash
cd real_world_water_analysis

# Step 1: Preprocess water data
python3 water_data_preprocessor.py

# Step 2: Train models and compare performance
python3 water_models_training.py

# Step 3: Analyze learned delays vs seasons
python3 water_delay_analysis.py
```

### 2. **Synthetic Data Experiments** (Validation studies)

```bash
cd synthetic_data_experiments

# Step 1: Generate synthetic data
python3 synthetic_sine_generator.py

# Step 2: Train and compare models
python3 lstm_vs_phidelaynet_comparison.py

# Step 3: Generate comprehensive report
python3 synthetic_experiments_report.py
```

## 🔬 Key Features

### **PhiDelayNet Architecture**
- **DynamicDelayModule**: Physics-inspired delay learning using:
  - Variance-based delay terms
  - High-frequency component analysis (FFT)
  - Yukawa potential-inspired mode interactions
- **LSTM Integration**: Combines learned delays with sequence modeling
- **Physics-Informed Loss**: Incorporates delay smoothness regularization

### **Comprehensive Evaluation**
- **Multiple Metrics**: MSE, RMSE, MAE, R², MAPE, Correlation
- **Model Comparison**: PhiDelayNet vs. Baseline LSTM
- **Delay Analysis**: Seasonal patterns and statistical analysis
- **Visualization**: Standardized plotting across experiments

## 📊 Data Types

### **Real-World Water Data**
- **River Discharge**: USGS streamflow data (cubic feet per second)
- **Precipitation**: Daily rainfall data (inches)
- **Temporal Coverage**: Multi-year daily measurements
- **Seasonal Patterns**: Wet (Oct-Apr) vs. Dry (May-Sep) seasons

### **Synthetic Data**
- **Sine Wave Generation**: Controlled amplitude and frequency
- **Delay Simulation**: Known ground truth delays
- **Noise Addition**: Configurable noise levels for robustness testing
- **Validation**: Perfect for model architecture validation

## 🧪 Experiments

### **Water Data Experiments**
1. **Data Preprocessing**: Load, merge, and clean real-world data
2. **Model Training**: Train both models on historical water data
3. **Performance Comparison**: Evaluate prediction accuracy
4. **Delay Analysis**: Study seasonal patterns in learned delays
5. **Hydrological Insights**: Understand river response to rainfall

### **Synthetic Data Experiments**
1. **Controlled Validation**: Test on data with known properties
2. **Architecture Testing**: Validate model design decisions
3. **Hyperparameter Tuning**: Optimize model parameters
4. **Robustness Analysis**: Test with varying noise levels
5. **Theoretical Validation**: Verify delay learning capabilities

## 📈 Key Results

### **Water Data Analysis**
- **Seasonal Delay Patterns**: 
  - Wet Season: Higher average delay (0.178)
  - Dry Season: Lower average delay (0.135)
- **Hydrological Interpretation**: Complex vs. simple relationships
- **Model Performance**: Both models achieve good prediction accuracy

### **Synthetic Data Validation**
- **Delay Learning**: PhiDelayNet successfully learns known delays
- **Performance**: Comparable or better than LSTM baseline
- **Robustness**: Stable performance across noise levels

## 🛠️ Technical Requirements

```bash
# Core dependencies
torch>=1.9.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
scikit-learn>=1.0.0

# Optional dependencies
jupyter>=1.0.0
seaborn>=0.11.0
```

## 🔧 Installation

```bash
# Clone the repository
git clone <repository-url>
cd PhiDelayNet_Project

# Install dependencies
pip install -r requirements.txt

# Or install individually
pip install torch pandas numpy matplotlib scikit-learn
```

## 📚 Usage Examples

### **Using Shared Models**
```python
from models import PhiDelayNet, BaselineLSTM
from utils import load_water_data, prepare_training_data

# Load data
data = load_water_data('river_discharge_data.txt', 'precipitation_data.csv')

# Prepare training data
X_train, X_test, y_train, y_test, scaler_input, scaler_output = \
    prepare_training_data(data['precipitation'], data['discharge'], seq_length=30)

# Initialize models
pdn_model = PhiDelayNet(input_size=1, hidden_size=64)
lstm_model = BaselineLSTM(input_size=1, hidden_size=64)
```

### **Using Utility Functions**
```python
from utils import plot_comparison, calculate_metrics, plot_delays

# Compare model performance
plot_comparison(
    actual=y_test,
    predictions_dict={
        'PhiDelayNet': pdn_predictions,
        'LSTM': lstm_predictions
    },
    title="Water Data Model Comparison"
)

# Calculate metrics
metrics = calculate_metrics(y_test, pdn_predictions)
print_metrics(metrics, "PhiDelayNet")
```

## 🎯 Research Applications

- **Hydrology**: River flow prediction and seasonal analysis
- **Climate Science**: Time series modeling with physical constraints
- **Economics**: Financial time series with delayed effects
- **Engineering**: System identification and control
- **Physics**: 5D scalar field theory applications

## 📖 Documentation

- **Models**: Detailed architecture descriptions in `models/`
- **Utilities**: Function documentation in `utils/`
- **Examples**: Working scripts in experiment directories
- **Results**: Generated plots and analysis outputs

## 🤝 Contributing

1. **Fork** the repository
2. **Create** a feature branch
3. **Implement** your changes
4. **Test** with both water and synthetic data
5. **Submit** a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **USGS**: River discharge data
- **NOAA**: Weather and precipitation data
- **PyTorch**: Deep learning framework
- **Research Community**: Physics-informed neural networks

---

**🌊 Explore the power of physics-inspired delay learning in time series prediction!**
