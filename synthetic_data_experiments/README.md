# 🔬 Synthetic Data Experiments

## Overview

This directory contains comprehensive synthetic data experiments to validate and benchmark PhiDelayNet against various baseline models. These experiments use controlled, synthetic datasets with known delay patterns to systematically evaluate model performance.

## 🎯 Purpose

The synthetic data experiments serve several key purposes:

1. **Model Validation**: Verify that PhiDelayNet can learn known delay patterns
2. **Performance Benchmarking**: Compare against traditional neural networks
3. **Parameter Sensitivity**: Understand how different parameters affect performance
4. **Robustness Testing**: Evaluate performance under various noise conditions
5. **Scalability Analysis**: Test performance with different data sizes

## 📁 File Structure

```
synthetic_data_experiments/
├── README.md                           # This file
├── data_generator.py                   # Synthetic data generation
├── experiment_runner.py                # Main experiment orchestration
├── model_comparison.py                 # Model performance comparison
├── parameter_sensitivity.py            # Parameter sensitivity analysis
├── noise_robustness.py                 # Noise robustness testing
├── scalability_analysis.py             # Scalability testing
├── visualization.py                     # Results visualization
├── test_setup.py                       # Setup verification
├── requirements.txt                     # Dependencies
└── results/                            # Generated results
    ├── synthetic_datasets/             # Generated datasets
    ├── trained_models/                 # Trained model files
    ├── performance_metrics/             # Performance results
    └── visualizations/                 # Generated plots
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
cd PhiDelayNet_Project/synthetic_data_experiments
pip install -r requirements.txt
```

### 2. Run Complete Experiments
```bash
python3 experiment_runner.py
```

### 3. Individual Components
```bash
# Generate synthetic data
python3 data_generator.py

# Run model comparison
python3 model_comparison.py

# Analyze parameter sensitivity
python3 parameter_sensitivity.py

# Test noise robustness
python3 noise_robustness.py

# Analyze scalability
python3 scalability_analysis.py
```

## 🔬 Experiment Types

### 1. **Delay Pattern Learning**
- **Linear Delays**: Constant time delays
- **Nonlinear Delays**: Variable delays based on input magnitude
- **Seasonal Delays**: Periodic delay patterns
- **Chaotic Delays**: Complex, unpredictable delay patterns

### 2. **Model Comparison**
- **PhiDelayNet**: Physics-inspired delay learning
- **LSTM**: Traditional recurrent neural network
- **GRU**: Gated recurrent unit
- **Transformer**: Attention-based architecture
- **Linear Regression**: Simple baseline

### 3. **Parameter Sensitivity**
- **Hidden Size**: 16, 32, 64, 128, 256
- **Number of Layers**: 1, 2, 3, 4
- **Dropout Rate**: 0.0, 0.1, 0.2, 0.3, 0.5
- **Learning Rate**: 0.001, 0.01, 0.1
- **Batch Size**: 16, 32, 64, 128

### 4. **Noise Robustness**
- **Gaussian Noise**: 0%, 5%, 10%, 15%, 20%
- **Outlier Noise**: Random extreme values
- **Missing Data**: 0%, 5%, 10%, 15%, 20%
- **Temporal Noise**: Time series perturbations

### 5. **Scalability Analysis**
- **Data Size**: 1K, 5K, 10K, 50K, 100K samples
- **Sequence Length**: 10, 20, 50, 100, 200
- **Feature Dimension**: 1, 2, 5, 10, 20

## 📊 Expected Results

### **Performance Metrics**
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination
- **Delay Accuracy**: How well delays are learned

### **Key Insights**
1. **Delay Learning**: PhiDelayNet should learn known delays accurately
2. **Performance**: Superior performance compared to baseline models
3. **Robustness**: Consistent performance under various conditions
4. **Scalability**: Reasonable performance scaling with data size
5. **Interpretability**: Clear relationship between learned and true delays

## 🔧 Customization

### **Adding New Experiments**
1. Create new experiment file in the directory
2. Import required modules from parent directory
3. Follow the established pattern for data generation and model training
4. Add results to the main experiment runner

### **Modifying Parameters**
- Edit parameter ranges in individual experiment files
- Adjust data generation parameters in `data_generator.py`
- Modify model architectures in experiment files

### **Adding New Models**
- Implement new model class following the established interface
- Add to model comparison experiments
- Ensure compatibility with training and evaluation functions

## 📈 Results Interpretation

### **Success Criteria**
- **Delay Learning**: Learned delays should correlate with true delays (R² > 0.8)
- **Prediction Accuracy**: PhiDelayNet should outperform baselines
- **Consistency**: Results should be reproducible across multiple runs
- **Robustness**: Performance should degrade gracefully with noise

### **Failure Modes**
- **Overfitting**: Poor generalization to test data
- **Underfitting**: Inability to learn complex patterns
- **Instability**: High variance in results across runs
- **Poor Scaling**: Performance degradation with larger datasets

## 🚨 Troubleshooting

### **Common Issues**
1. **Import Errors**: Ensure parent directory is in Python path
2. **Memory Issues**: Reduce batch size or data size
3. **Training Instability**: Adjust learning rate or use gradient clipping
4. **Poor Performance**: Check data quality and model hyperparameters

### **Debug Mode**
Enable debug output by setting environment variable:
```bash
export PHIDELAYNET_DEBUG=1
python3 experiment_runner.py
```

## 📚 References

- **PhiDelayNet Paper**: [Reference to be added]
- **Synthetic Data Generation**: [Reference to be added]
- **Model Comparison**: [Reference to be added]
- **Performance Evaluation**: [Reference to be added]

## 🤝 Contributing

To contribute to the synthetic data experiments:

1. **Fork** the repository
2. **Create** a feature branch
3. **Implement** your changes
4. **Test** thoroughly
5. **Submit** a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Last Updated**: December 2024  
**Status**: 🟡 In Development  
**Maintainer**: PhiDelayNet Team
