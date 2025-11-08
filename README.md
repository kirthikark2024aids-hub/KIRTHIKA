# Customer Retention Survival Analysis

A machine learning project for customer retention forecasting using survival analysis techniques.

## Features

- **Cox Proportional Hazards Model** for risk factor analysis
- **Kaplan-Meier Estimator** for survival curve visualization
- **Customer Risk Segmentation** based on churn probability
- **Synthetic Data Generation** for testing and development

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the complete analysis:
```bash
python main_analysis.py
```

## Project Structure

- `data_generator.py` - Generates synthetic customer data
- `survival_models.py` - Core survival analysis models
- `main_analysis.py` - Complete analysis pipeline
- `requirements.txt` - Python dependencies

## Key Outputs

- **Feature Importance**: Identifies key churn risk factors
- **Survival Predictions**: Customer-specific retention probabilities
- **Risk Segmentation**: Categorizes customers by churn risk
- **Survival Curves**: Visual analysis of retention patterns

## Model Interpretation

- **Hazard Ratio > 1**: Increases churn risk
- **Hazard Ratio < 1**: Decreases churn risk
- **Survival Probability**: Likelihood of customer retention at time t