# Intelligent Retail Demand Forecasting System

An end-to-end machine learning project for forecasting
retail sales using historical data, temporal features,
gradient boosting models, and explainable AI.

## Project Highlights

- 3,000,888 historical training records
- 31 model input features
- Three-fold time-series cross-validation
- Four evaluated forecasting models
- Leakage-aware lag and rolling features
- SHAP-based model interpretation
- 16-day retail sales forecasting
- Trained model export and verification

## Model Performance

| Model | Mean CV RMSLE |
|---|---:|
| LightGBM | **0.3880** |
| XGBoost | 0.3901 |
| CatBoost | 0.3985 |
| Seasonal Naive | 0.5350 |

LightGBM achieved approximately a 27.5% reduction
in cross-validation RMSLE compared with the
Seasonal Naive baseline.

## Key Results & Visualizations

### Model Performance Benchmark

LightGBM achieved a 27.5% reduction in mean
cross-validation RMSLE compared with Seasonal Naive.

![Model Benchmark](assets/model_benchmark.png)

### Actual vs Predicted Sales

Final historical holdout evaluation comparing
LightGBM forecasts against actual sales and
the seasonal baseline.

![Actual vs Predicted](assets/actual_vs_predicted.png)

### Explainable AI — SHAP Analysis

Historical rolling sales averages and promotional
information were among the most influential features.

![SHAP Feature Importance](assets/shap_feature_importance.png)

### 16-Day Retail Sales Forecast

Final demand forecast generated for the historical
Kaggle competition test period.

![Future Sales Forecast](assets/future_sales_forecast.png)

## Project Workflow

1. Data Understanding and Quality Assessment
2. Exploratory Data Analysis
3. Feature Engineering
4. Model Training and Benchmarking
5. Holdout Evaluation and Error Analysis
6. Future Forecasting and Model Export

## Technical Highlights

- Calendar and holiday feature engineering
- Forecast-horizon-aware lag features
- Historical rolling statistics
- Chronological model validation
- Product-family and store-level error analysis
- SHAP feature importance
- Log-transformed target modeling
- Kaggle-compatible prediction export

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn,
Scikit-learn, LightGBM, XGBoost, CatBoost,
SHAP contributions, PyArrow, and Jupyter Notebook.

## Dataset

Corporación Favorita — Store Sales:
Time Series Forecasting (Kaggle).

https://www.kaggle.com/competitions/store-sales-time-series-forecasting

Download the dataset from Kaggle and extract the
seven CSV files into the local data/ directory.

The original dataset is not included in this
repository.

## Installation

Create a Python virtual environment and install
the project dependencies:

    pip install -r requirements.txt

Run the notebooks sequentially from 01 to 06.

## Limitations

- Forecasts correspond to the historical 2017
  competition period, not current retail demand.
- Model configurations have not undergone extensive
  hyperparameter optimization.
- Promotional associations do not establish causality.
- Exploratory analysis covered the historical dataset;
  the final holdout was excluded from model selection
  but was not completely unseen during exploration.

## Author

Shakhzod Boymatov

AI Researcher | Computer Vision | Machine Learning