# BMW Sales Data Analysis & Machine Learning Project

A data science project analyzing BMW sales data (2010–2024) using regression, classification, and clustering techniques.

## Overview

This project applies machine learning models to a BMW sales dataset to predict sales performance, classify sales categories, and identify customer/product segments. It covers the full data science pipeline from preprocessing to model evaluation.

## Dataset

**File:** `BMW sales data (2010-2024).csv`

**Key columns:**
- `Year`, `Region`, `Fuel_Type`, `Transmission`
- `Engine_Size_L`, `Mileage_KM`, `Price_USD`, `Sales_Volume`
- `Adjusted_Sales_Index` *(engineered target variable)*

## Project Structure

```
├── Programming_to_data_science.ipynb   # Main notebook (EDA + ML models)
├── BMW sales data (2010-2024).csv      # Dataset
└── README.md
```

## Notebooks

### Deliverable 1 — Exploratory Data Analysis
- Data loading, cleaning, and sampling (random & systematic)
- Descriptive statistics: mean, median, mode, variance, std dev
- Visualizations: scatter plot, box plot, histogram, correlation heatmap, bar chart by region
- Hypothesis testing: Pearson & Spearman correlation, one-sample t-test

### Deliverable 2 — Machine Learning Models
- Feature engineering and one-hot encoding
- Outlier detection using IQR method
- Regression, classification, and cluster analysis (see below)

## Models & Results

### Regression
Five models were trained to predict `Adjusted_Sales_Index`:

| Model | MSE | R² Score |
|---|---|---|
| Linear Regression | 476,912.48 | 0.9971 |
| Polynomial (deg 2) | 481,763.02 | 0.9970 |
| **Ridge** | **476,909.28** | **0.9971** |
| Lasso | 476,919.58 | 0.9971 |
| Elastic Net | 18,338,023.18 | 0.8868 |

**Best model:** Ridge Regression (R² = 0.9971)

### Classification
Target: `Sales_Category` (0 = Low Sales, 1 = High Sales, split at median)

**Best model:** Logistic Regression — Accuracy: **98.68%**, F1: 0.9867

### Clustering
K-Means clustering (k=3) on `Engine_Size_L`, `Mileage_KM`, `Price_USD`, `Sales_Volume`:

| Cluster | Characteristics | Strategy |
|---|---|---|
| 0 | High-price, high-sales | Maintain quality, enhance brand value |
| 1 | Moderate-price, moderate-sales | Optimize pricing, offer discounts |
| 2 | Low-price, low-sales | Improve marketing, consider redesign |

## Setup & Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

Run the notebook in **Google Colab** (recommended) or locally with Jupyter.

## Libraries Used

- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — ML models (LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, KNN, DecisionTree, SVM, RandomForest, KMeans)
- `scipy` — statistical tests

## Course Info

- **Course:** CDS 2413 — Introduction to Data Science
- **Program:** Bachelor of Information Technology / Information Systems
- **Assessment:** Project Deliverable 2 – Machine Learning Model Report
