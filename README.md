# 📱 Smart Phone Addiction Prediction

A machine learning project for predicting smartphone addiction based on user behavior patterns and device usage metrics.

## 🎯 Project Overview

This project aims to build a predictive model that identifies individuals at risk of smartphone addiction using behavioral and usage data. The model leverages multiple machine learning algorithms (XGBoost, LightGBM) with hyperparameter optimization to achieve optimal classification performance.

**Evaluation Metric**: Area Under the ROC Curve (AUC-ROC)

---

## 📊 Dataset

### Dataset Size

| Split | Rows | Columns | Description |
|-------|------|---------|-------------|
| **Training** | 691,369 | 14 | Labeled data for model training |
| **Test** | 296,302 | 13 | Unlabeled data for predictions |
| **Total** | 987,671 | - | Combined dataset |

### Missing Values Analysis

The dataset contains significant missing values across features:

| Feature | Train Missing % | Test Missing % |
|---------|-----------------|-----------------|
| social_media_hours | 19.38% | 15.99% |
| gaming_hours | 18.34% | 20.05% |
| weekend_screen_time | 16.21% | 17.11% |
| daily_screen_time_hours | 13.86% | 11.07% |
| app_opens_per_day | 11.67% | 8.68% |
| notifications_per_day | 9.78% | 11.55% |
| stress_level | 7.98% | 6.62% |
| work_study_hours | 7.45% | 9.38% |
| sleep_hours | 6.43% | 7.58% |
| academic_work_impact | 6.40% | 8.68% |
| gender | 4.20% | 4.80% |
| age | 4.18% | 5.78% |

**Imputation Strategy**: Distribution-aware imputation based on Shapiro-Wilk normality tests, skewness analysis, and outlier detection.

### Features

The dataset contains 11 numerical features and 1 categorical feature:

| Feature | Type | Description |
|---------|------|-------------|
| `social_media_hours` | Numeric | Average hours spent on social media daily |
| `gaming_hours` | Numeric | Average hours spent on gaming daily |
| `weekend_screen_time` | Numeric | Total screen time on weekends |
| `daily_screen_time_hours` | Numeric | Total daily screen time |
| `app_opens_per_day` | Numeric | Number of app opens per day |
| `notifications_per_day` | Numeric | Number of notifications received daily |
| `stress_level` | Numeric | Self-reported stress level |
| `work_study_hours` | Numeric | Hours spent on work/study |
| `sleep_hours` | Numeric | Average hours slept per day |
| `academic_work_impact` | Numeric | Impact on academic/work performance |
| `age` | Numeric | User age |
| `gender` | Categorical | User gender |

### Target Variable

- `addicted_label`: Binary classification (0 = Not addicted, 1 = Addicted)

### Data Files

- `dataset/train.csv` - Training dataset with labeled examples
- `dataset/test.csv` - Test dataset for predictions

---

## 📁 Project Structure

```
smart-phone-addiction/
├── README.md                           # Project documentation
├── EDA.ipynb                          # Exploratory Data Analysis
├── Screen_Addiction_Pipeline.ipynb    # ML Pipeline & Model Training
└── dataset/
    ├── train.csv                      # Training data
    └── test.csv                       # Test data
```

---

## 📓 Notebooks

### 1. **EDA.ipynb** - Exploratory Data Analysis
Comprehensive analysis of the dataset including:
- Data loading and basic statistics
- Missing value analysis
- Distribution plots (numerical and categorical variables)
- Relationship analysis between features and target variable
- Correlation analysis
- Outlier detection

### 2. **Screen_Addiction_Pipeline.ipynb** - ML Pipeline
Complete machine learning pipeline featuring:
- **Data Preprocessing**
  - Missing value imputation (distribution-aware strategies)
  - Outlier detection and handling
  - Feature scaling and normalization
  
- **Exploratory Statistics**
  - Statistical tests for normality (Shapiro-Wilk, D'Agostino-Pearson)
  - Skewness and kurtosis analysis
  - Distribution-based decision making
  
- **Model Training**
  - XGBoost classifier
  - LightGBM classifier
  - Cross-validation with stratified k-fold
  
- **Hyperparameter Optimization**
  - Optuna framework with Tree-Structured Parzen Estimator (TPE) sampler
  - Objective metrics: AUC-ROC
  
- **Model Evaluation**
  - ROC-AUC scoring
  - Cross-validation metrics
  - Performance comparison

---

## 🛠️ Dependencies

### Core Libraries
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Statistical Analysis**: scipy
- **Machine Learning**: scikit-learn, xgboost, lightgbm
- **Hyperparameter Optimization**: optuna
- **Utilities**: warnings, gc, json, os

### Python Version
- Python 3.7+

### Installation

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost lightgbm optuna
```

---

## 🚀 Quick Start

### 1. Setup
Ensure all dependencies are installed and data files are in the `dataset/` directory.

### 2. Run Exploratory Analysis
Open and run `EDA.ipynb` to:
- Understand data distribution
- Identify patterns and relationships
- Visualize key insights

### 3. Train Models
Open and run `Screen_Addiction_Pipeline.ipynb` to:
- Preprocess data with smart imputation strategies
- Train XGBoost and LightGBM models
- Optimize hyperparameters
- Generate predictions

---

---

## 🔧 Feature Engineering

The pipeline creates **32 features** from the original 12 features:

### A. Context-Aware Composite Features (7 features)
1. **weighted_digital_exposure**: Gaming (squared weight) + Social Media (1.5x) + Weekend Screen (0.5x)
2. **screen_sleep_ratio**: Daily screen time relative to sleep (addiction signal)
3. **notification_compulsion**: Interaction between notifications and app opens
4. **protective_buffer**: Work/study + sleep counteracting screen addiction
5. **stress_gaming_interaction**: Stress × Gaming (escape mechanism)
6. **weekend_binge_ratio**: Weekend screen time relative to daily average
7. **age_adjusted_gaming**: Gaming intensity weighted by age (younger = more vulnerable)

### B. Mathematical Transformations (13 features)
- **Polynomial features**: gaming_sq, gaming_cube, social_media_sq
- **Log transforms**: log_app_opens, log_notifications, log_gaming, log_social_media
- **Ratio features**: total_screen_raw, digital_life_dominance, compulsive_index
- **Binary flags**: sleep_deprived, heavy_gamer, sm_dominant, stress_sleep_risk

### C. Encoded Features (2 features)
- **gender**: One-hot encoded (Male, Female, Other)
- **Original numeric features**: stress_level, academic_work_impact (ordinal encoded)

**Total Feature Set**: 32 features for model training

---

## 🔍 Key Methodology

### Imputation Strategy
The pipeline uses **distribution-aware imputation** with the following decision hierarchy:
1. High skewness (|skew| > 1.0) or >5% outliers → **Median**
2. Normal distribution with low skew → **Mean**
3. Moderate skewness (0.5 < |skew| ≤ 1.0) → **Trimmed Mean (5%)**
4. High kurtosis (>4) or bimodal distribution → **Mode**
5. Categorical features → **Mode**

**Statistical Tests Used**:
- Shapiro-Wilk test (normality, n ≤ 5000)
- D'Agostino-Pearson test (normality, large n)
- Skewness and kurtosis analysis
- IQR-based outlier detection

### Model Training Pipeline

**Data Splits**:
- **Training Set**: 80% of labeled data (691,369 → 553,095 samples)
- **Validation Set**: 20% of labeled data (172,842 samples)
- **Tuning Subset**: 5% of training (stratified sample for Optuna optimization)

**Hyperparameter Optimization**:
- **Framework**: Optuna with Tree-Structured Parzen Estimator (TPE)
- **Trials per Model**: 60 trials
- **Optimization Metric**: AUC-ROC
- **Early Stopping**: Yes (patience=30-50 rounds)
- **Class Stratification**: Maintained across all splits

### Feature Encoding

- **gender** (Categorical): One-hot encoded to create binary columns
- **stress_level** (Ordinal): Encoded as numeric order (Low < Medium < High)
- **academic_work_impact** (Ordinal): Encoded as numeric order (No/Yes)
- **All numerical features**: Cast to float32 for memory efficiency


---

## 🎯 Model Performance Results

### Hyperparameter Optimization (Optuna - 60 Trials per Model)

| Model | Best Trial AUC | Sampling Method | Trials |
|-------|---|---|---|
| **XGBoost** | **0.94479** | TPE Sampler | 60 |
| **LightGBM** | **0.94525** | TPE Sampler | 60 |

### Final Model Training Results (80/20 Train/Val Split)

#### XGBoost Performance
```
Training: 691,369 × 32 features (after engineering)
Validation: 172,842 samples
─────────────────────────────────────
  Train AUC : 0.97476
  Val   AUC : 0.96270
  Gap       : 0.01207 (healthy - no overfitting)
─────────────────────────────────────
```

#### LightGBM Performance
```
Training: 691,369 × 32 features (after engineering)
Validation: 172,842 samples
─────────────────────────────────────
  Train AUC : 0.97495
  Val   AUC : 0.96340
  Gap       : 0.01156 (healthy - no overfitting)
─────────────────────────────────────
```

### Model Comparison Summary

| Metric | XGBoost | LightGBM | Winner |
|--------|---------|----------|--------|
| Validation AUC | 0.96270 | **0.96340** | LightGBM |
| Training AUC | 0.97476 | 0.97495 | LightGBM |
| Generalization Gap | 0.01207 | **0.01156** | LightGBM |
| Best Trial AUC | 0.94479 | 0.94525 | LightGBM |

**Conclusion**: Both models demonstrate **excellent performance** with validation AUC > 0.96, indicating reliable smartphone addiction predictions. LightGBM slightly outperforms XGBoost with better generalization and lower overfitting gap.

### Ensemble Strategy

- **Rank Averaging**: Combined predictions from XGBoost and LightGBM using rank-based averaging
- **Rationale**: Combines complementary model strengths for robust predictions
- **Test Predictions**: Generated via ensemble of both models

---

## 📊 Pipeline Output Artifacts

The pipeline generates the following outputs:

### 1. **submission.csv** (Test Predictions)
- Contains ensemble predictions on 296,302 test samples
- Columns: `id`, `addicted_label` (ensemble probability)
- Format: Ready for competition submission

### 2. **feature_importance.png** (Visualization)
- Top 25 feature importances from XGBoost
- Top 25 feature importances from LightGBM
- Side-by-side comparison showing which features drive predictions

### 3. **Console Outputs** (Training Logs)
- Imputation completion status
- NaN audit reports (before/after)
- Optuna optimization progress (60 trials each model)
- Training progress at 100-round intervals
- Final AUC-ROC scores for all models
- Best hyperparameters for XGBoost and LightGBM

---

## ✨ Key Results Summary

- **Training Samples**: 691,369 users
- **Test Samples**: 296,302 users  
- **Feature Engineering**: 12 → 32 features
- **Missing Data Imputation**: 100% completion
- **Best Model**: LightGBM with 0.96340 validation AUC
- **Ensemble AUC**: Combined model performance on test predictions
- **Generalization Gap**: <1.2% (excellent - no overfitting)

---

## 💡 Tips for Use

1. **Data Quality**: Review the missing value analysis from EDA before training
   - Up to 20% missing values in some features (handled by distribution-aware imputation)
2. **Random Seed**: The pipeline uses `SEED = 42` for reproducibility
3. **Hyperparameter Space**: Modify the Optuna sampler ranges in the pipeline for different optimization strategies
4. **Memory Management**: The pipeline includes garbage collection (`gc`) for large dataset handling (~1M rows)
5. **Model Selection**: LightGBM recommended over XGBoost (slightly higher validation AUC and better generalization)
6. **Feature Importance**: Review `feature_importance.png` to understand which behavioral features matter most

---

## 📝 Notes

- All outputs are configured with `pd.set_option("display.max_columns", 50)` for better visibility
- Matplotlib and Seaborn plots use a "whitegrid" style for consistency
- Warnings are suppressed to reduce notebook clutter; check stderr if issues occur
- XGBoost uses `tree_method="hist"` for memory efficiency on large datasets
- LightGBM uses `boosting_type="gbdt"` with early stopping (patience=50 rounds)

---

