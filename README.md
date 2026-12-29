# Intelligent Retail Demand Forecasting System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-27866E?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-2563EB?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-7C3AED?style=for-the-badge)

An end-to-end machine learning system for retail demand forecasting, combining historical sales analysis, leakage-aware feature engineering, gradient boosting models, chronological validation, and explainable AI.

---

## Key Results

| Training Records | Model Features | Best CV RMSLE | RMSLE Reduction |
|:---:|:---:|:---:|:---:|
| **3,000,888** | **31** | **0.3880** | **27.48%** |

| Evaluated Models | Validation Folds | Forecast Horizon | Jupyter Notebooks |
|:---:|:---:|:---:|:---:|
| **4** | **3** | **16 Days** | **6** |

---

## Model Performance Benchmark

![Model Benchmark](assets/model_benchmark.png)

| Model | Mean CV RMSLE | Improvement vs. Baseline |
|---|---:|---:|
| **LightGBM** | **0.3880** | **27.48%** |
| XGBoost | 0.3901 | 27.08% |
| CatBoost | 0.3985 | 25.51% |
| Seasonal Naive | 0.5350 | — |

LightGBM achieved the lowest mean cross-validation RMSLE among the evaluated model configurations, reducing forecasting error by approximately 27.5% compared with the Seasonal Naive baseline.

---

## Business Problem

Retail businesses need reliable demand forecasts to support inventory planning, product availability, promotional decisions, and operational efficiency.

This project addresses the challenge of predicting daily retail sales across multiple stores and product families using historical demand patterns, calendar information, promotional activities, and store characteristics.

## Project Objectives

- Analyze historical retail sales and seasonal demand patterns.
- Develop forecasting features while preventing temporal data leakage.
- Compare statistical baseline and machine learning approaches.
- Evaluate model performance using chronological validation.
- Identify influential forecasting features using explainable AI.
- Generate a 16-day retail sales forecast.

---

## Results & Visualizations

### 1. Actual vs Predicted Sales

![Actual vs Predicted](assets/actual_vs_predicted.png)

Comparison of actual sales, LightGBM predictions, and Seasonal Naive forecasts during the final historical holdout period.

This evaluation examines the selected model's ability to generalize to a later time period.

### 2. Explainable AI — SHAP Analysis

![SHAP Feature Importance](assets/shap_feature_importance.png)

SHAP-based feature importance identifies the most influential predictors of retail demand.

| Feature | Mean Absolute SHAP |
|---|---:|
| 7-Day Historical Rolling Mean | 1.168 |
| Promotion | 0.245 |
| Sales Lag 21 | 0.224 |
| 28-Day Historical Rolling Mean | 0.209 |
| 14-Day Historical Rolling Mean | 0.187 |

Historical sales patterns and promotional information were among the most influential forecasting features.

SHAP contributions are interpreted on the model's log-sales prediction scale.

### 3. Future Retail Demand Forecast

![Future Sales Forecast](assets/future_sales_forecast.png)

The selected LightGBM model generates a 16-day sales forecast for the historical competition test period.

These forecasts can support retail demand analysis and inventory planning decisions when combined with additional operational information.

---

## End-to-End Machine Learning Workflow

```mermaid
flowchart TD
    A[Raw Retail Data] --> B[Data Quality Assessment]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Engineering]
    D --> E[Time-Series Cross-Validation]
    E --> F[Model Training]
    F --> G[Model Benchmarking]
    G --> H[Holdout Evaluation]
    H --> I[SHAP Explainability]
    I --> J[16-Day Demand Forecast]
    J --> K[Model Export]
```

---

## Project Methodology

### Data Understanding & Quality Assessment

- Loading and inspection of seven source datasets.
- Missing-value analysis.
- Duplicate-record detection.
- Data integrity validation.
- Target distribution analysis.
- Zero-sales pattern investigation.

### Exploratory Data Analysis

- Historical retail sales trends.
- Weekly and monthly seasonality.
- Store-level performance.
- Product-family demand patterns.
- Promotional sales associations.
- Holiday and external economic factor analysis.

### Feature Engineering

A total of 31 model input features were prepared, including:

| Feature Group | Examples |
|---|---|
| Calendar | Day of week, month, quarter, weekend |
| Store Metadata | Store type, city, state, cluster |
| Holiday Information | National, regional, local holidays |
| Promotional Features | Number of promoted products |
| Historical Sales | Lag 16, 21, 28, 35 and 56 |
| Rolling Statistics | Historical 7, 14 and 28-day averages and standard deviations |

Lag and rolling features were constructed with respect to the forecast horizon to prevent the use of unavailable future sales observations.

### Model Training

The following forecasting approaches were evaluated:

- Seasonal Naive baseline
- LightGBM
- XGBoost
- CatBoost

The machine learning models were trained using a log-transformed sales target to align model development with RMSLE evaluation.

### Validation Strategy

- Three-fold chronological time-series cross-validation.
- Consistent 730-day historical training windows.
- 16-day validation periods.
- Final historical holdout evaluation.
- Model selection based on mean cross-validation RMSLE.

### Evaluation Metrics

- Root Mean Squared Logarithmic Error (RMSLE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)
- Forecast Bias
- Training Time
- Prediction Time

---

## Jupyter Notebooks

| Notebook | Description |
|---|---|
| [01 — Data Understanding](notebooks/01_data_understanding.ipynb) | Dataset inspection and quality assessment |
| [02 — Exploratory Analysis](notebooks/02_exploratory_analysis.ipynb) | Sales trends, seasonality, and business insights |
| [03 — Feature Engineering](notebooks/03_feature_engineering.ipynb) | Forecast-horizon-aware feature preparation |
| [04 — Model Training](notebooks/04_model_training.ipynb) | Cross-validation, benchmarking, and holdout testing |
| [05 — Model Evaluation](notebooks/05_model_evaluation.ipynb) | Error analysis and SHAP interpretation |
| [06 — Future Forecasting](notebooks/06_future_forecasting.ipynb) | Final forecasting, model export, and verification |

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data Processing | Pandas, NumPy, PyArrow |
| Machine Learning | LightGBM, XGBoost, CatBoost, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Explainable AI | LightGBM SHAP contributions |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## Dataset

**Corporación Favorita — Store Sales: Time Series Forecasting**

The dataset contains historical grocery sales information from Corporación Favorita, an Ecuadorian retail company.

Source: [Kaggle Competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

### Required Data Files

- `train.csv`
- `test.csv`
- `stores.csv`
- `oil.csv`
- `holidays_events.csv`
- `transactions.csv`
- `sample_submission.csv`

The original dataset is not included in this repository.

Download the required files directly from Kaggle, subject to the competition's data usage rules, and place them in the local `data/` directory.

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/shon2515/Intelligent-Retail-Demand-Forecasting.git

cd Intelligent-Retail-Demand-Forecasting
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download and extract the seven Kaggle CSV files into the local `data/` directory.

### 5. Run the Project

```bash
jupyter notebook
```

Execute the six notebooks sequentially from `01` to `06`.

The notebooks generate processed data, evaluation reports, model artifacts, and forecast outputs locally.

---

## Project Outputs

The completed pipeline generates:

- Cross-validation benchmark results
- Holdout evaluation metrics
- Store-level error analysis
- Product-family error analysis
- Forecast horizon error analysis
- SHAP feature importance
- Future sales predictions
- Kaggle-compatible submission file
- Trained LightGBM model
- Preprocessing metadata

---

## Limitations & Future Improvements

- Forecasts correspond to the historical 2017 competition period rather than current retail demand.
- Model configurations have not undergone extensive hyperparameter optimization.
- Promotional associations do not establish causal relationships.
- Historical exploratory analysis covered the full training dataset; the final holdout was excluded from model selection but was not completely unseen during exploration.
- Observed sales are used as a proxy for demand; actual unmet demand and inventory availability are not directly observed.
- Future improvements may include probabilistic forecasting, prediction intervals, automated hyperparameter tuning, deep learning models, and interactive dashboard deployment.

---

## Author

**Shakhzod Boymatov**

AI Researcher | Computer Vision | Machine Learning

Research interests include applied artificial intelligence, computer vision, predictive analytics, and intelligent decision-support systems.

[![GitHub](https://img.shields.io/badge/GitHub-shon2515-181717?style=for-the-badge&logo=github)](https://github.com/shon2515)

---

*An applied machine learning portfolio project demonstrating reproducible forecasting, rigorous model evaluation, and business-oriented AI development.*