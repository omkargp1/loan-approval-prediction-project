# Loan Approval Prediction Project

A machine learning project that predicts loan approval decisions using classification algorithms, achieving up to **86% accuracy** with Random Forest.

## Overview

This project builds a binary classification model to predict whether a loan application will be approved (`1`) or denied (`0`). It includes exploratory data analysis, feature engineering, model training, and evaluation.

## Dataset

The dataset (`loan_approval.csv`) contains **30,000 records** and **13 features**:

| Feature | Description |
|---|---|
| `income` | Annual income of the applicant |
| `credit_score` | Credit score |
| `loan_amount` | Requested loan amount |
| `loan_term` | Loan term in months |
| `employment_length` | Years of employment |
| `existing_debt` | Existing debt amount |
| `num_credit_lines` | Number of credit lines |
| `home_ownership` | Home ownership type (Rent / Mortgage / Other) |
| `purpose` | Loan purpose |
| `birth_year` | Applicant's birth year |
| `monthly_rent_or_mortgage` | Monthly housing payment |
| `has_default_last_7yrs` | Whether the applicant has a default in last 7 years |
| `loan_approved` | Target variable (0 = Denied, 1 = Approved) |

## Project Structure

```
├── loan_approval_project.ipynb   # Main notebook
├── loan_approval.csv             # Dataset
└── README.md
```

## Methodology

### 1. Data Loading & Exploration
- Loaded the dataset and confirmed no null values across all 30,000 rows
- Reviewed distributions and summary statistics

### 2. Feature Engineering
Created the following derived features:
- `age` — Derived from birth year
- `income_to_debt_ratio` — Existing debt relative to income
- `loan_to_income_ratio` — Loan amount relative to income
- `income_to_rent_ratio` — Monthly rent/mortgage relative to income
- `loan_to_debt_ratio` — Loan amount relative to existing debt
- `credit_score_category` — Binned credit score ranges
- `age_group` — Binned age ranges
- One-hot encoding for categorical features (`home_ownership`, `purpose`)

### 3. Exploratory Data Analysis
- Visualized feature correlations using heatmaps
- Key findings: income and credit score are strongly positively correlated with approval; income-to-rent ratio, loan-to-income ratio, and prior defaults show negative correlation
- Analyzed feature importances via bar chart

### 4. Modeling

Trained and compared three classifiers using an 80/20 train-test split (random state = 42):

| Model | Test Accuracy |
|---|---|
| Logistic Regression | ~84% |
| Decision Tree | ~85% |
| **Random Forest** | **~86%** |

Hyperparameter tuning was performed using `GridSearchCV`.

**Final model: Random Forest**

#### Classification Report (Random Forest)
```
              precision    recall  f1-score   support

           0       0.75      0.53      0.62      1444
           1       0.86      0.94      0.90      4556

    accuracy                           0.84      6000
   macro avg       0.81      0.74      0.76      6000
weighted avg       0.84      0.84      0.84      6000

Accuracy: 0.845
```

#### Confusion Matrix
```
[[ 768  676]
 [ 254 4302]]
```

### 5. Evaluation
- ROC curves plotted for both train and test sets to assess model fit
- Random Forest achieved the best balance of precision and recall across both classes

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

1. Clone the repository and place `loan_approval.csv` in the project root
2. Open `loan_approval_project.ipynb` in Jupyter Notebook or JupyterLab
3. Run all cells in order

## Key Takeaways

- **Logistic Regression** had the highest cross-validation score but struggled to correctly identify denied loans
- **Random Forest** achieved the highest test accuracy and is the best-balanced model for both approved and denied classes
- **Decision Tree** performed similarly to Random Forest but was slightly less effective
