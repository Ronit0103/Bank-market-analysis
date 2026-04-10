# Bank Marketing Campaign Analysis

## Overview
Exploratory data analysis and predictive modeling on 41,188 customer records from a Portuguese bank's telemarketing campaign. The project covers the full data science workflow — from raw data inspection to machine learning model evaluation — with a focus on understanding why customers subscribe to term deposits.

## Key Results
- Detected class imbalance of 88.7% non-subscribers vs 11.3% subscribers across 41,188 records
- Trained Logistic Regression and Random Forest classifiers achieving AUC-ROC scores of 0.94 and 0.95
- Improved minority class recall by 10%+ by tuning classification threshold from 0.5 to 0.3
- Encoded 10 categorical variables using one-hot encoding and normalized all features with MinMaxScaler
- Identified call duration and previous campaign outcome as the strongest predictors of subscription

## Tech Stack
- Python 3
- Pandas — data loading, cleaning, exploration
- Scikit-learn — preprocessing, modeling, evaluation
- Matplotlib & Seaborn — visualizations and correlation heatmap

## Project Structure
```
├── Bank_Marketing_Inspection.ipynb   # Main analysis notebook
├── bankmarketing.csv                 # Dataset (41,188 records, 21 features)
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## How to Run
1. Clone this repository
   ```bash
   git clone https://github.com/YOUR_USERNAME/bank-marketing-analysis.git
   cd bank-marketing-analysis
   ```
2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the notebook
   ```bash
   jupyter notebook Bank_Marketing_Inspection.ipynb
   ```

## Dataset
Each row in the dataset represents one phone call made to a customer as part of a direct marketing campaign. The target variable `y` indicates whether the customer subscribed to a term deposit.

| Group | Features | Description |
|---|---|---|
| Demographics | `age`, `job`, `marital`, `education` | Who the customer is |
| Financial background | `default`, `housing`, `loan` | Their existing financial commitments |
| Campaign contact | `contact`, `month`, `day_of_week`, `duration`, `campaign` | How and when they were reached |
| Previous history | `pdays`, `previous`, `poutcome` | Were they contacted before? |
| Economic indicators | `emp.var.rate`, `euribor3m`, `cons.price.idx`, `cons.conf.idx`, `nr.employed` | Market conditions at time of call |
| Target | `y` | Subscribed to term deposit? (yes / no) |

## Notebook Sections
1. **Data Loading** — read dataset, preview rows, understand structure
2. **Missing Values & Data Types** — `df.info()` and `df.isnull().sum()` inspection
3. **Summary Statistics** — `df.describe()` for numerical and categorical columns
4. **Target Variable Distribution** — bar chart and pie chart showing class imbalance
5. **Exploratory Data Analysis** — age, job, call duration, and month breakdowns by subscription outcome
6. **Correlation Heatmap** — numerical feature relationships with target encoded as 0/1
7. **Data Preprocessing** — one-hot encoding, `pdays` feature engineering, MinMaxScaler normalization
8. **Logistic Regression** — training with `class_weight='balanced'`, confusion matrix, AUC-ROC
9. **Threshold Tuning** — adjusting classification threshold to improve recall on minority class
10. **Random Forest** — comparison model with feature importance
11. **ROC Curve** — visual comparison of both models against random baseline
12. **Conclusion** — key findings and recommended next steps

## What I Learned
- How to identify and handle class imbalance in a real dataset
- Why accuracy alone is a misleading metric for imbalanced classification problems
- How `class_weight='balanced'` and threshold tuning improve minority class recall
- How to interpret logistic regression coefficients as feature importance
- The importance of `stratify=y` in train/test splitting when classes are imbalanced

## Author
Made as part of a self-directed learning project in exploratory data analysis and machine learning classification.
